//! glTF 2.0 models, the format that three.js loads with `GLTFLoader`.
//!
//! The loader reads `.glb` files and `.gltf` files with embedded buffers. It reads meshes,
//! PBR materials and textures, node hierarchies, skins, morph targets, animations, cameras
//! and punctual lights.
//!
//! All textures of a material take the texture coordinates and the rotation of the first one.
//!
//! Not supported: sampler wrap modes (textures repeat), and the textures for the colors of
//! the specular and the sheen extension, for the thickness of a volume and for the direction of
//! brushed metal. Path tracing shows the materials of the extensions clearcoat, sheen,
//! transmission, volume, specular, anisotropy, iridescence and dispersion.
//!
//! It also reads what VRM characters add, versions 0.x and 1.0. See [`Model::bone`],
//! [`Model::express`] and [`Swing`](crate::Swing).

use std::collections::HashMap;
use std::sync::Arc;

use base64::Engine;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use gltf::animation::util::ReadOutputs;
use gltf::json::Value;

use crate::animation::{AnimationClip, Channel, Interpolation, Keyframes};
use crate::geometry::{MorphTarget, SkinWeights};
use crate::math::Aabb;
use crate::scene::Skin;
use crate::{
    Camera, Geometry, Light, Material, MaterialValue, Node, NodeId, Outline, Rgb, Scene, Shading,
    Side, Texture, TextureChannel, Toon, ValueMap,
};

/// The reason why a model does not load.
#[derive(Debug)]
pub enum ModelError {
    /// The file is not valid glTF.
    Gltf(gltf::Error),
    /// A buffer or an image refers to a file that is not available, or its data URI does
    /// not decode.
    MissingFile(String),
    /// A texture image does not decode.
    Image(image::ImageError),
    /// A `.vrma` file has no motion of a character.
    NoMotion,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Gltf(e) => write!(f, "invalid glTF: {e}"),
            ModelError::MissingFile(uri) => {
                write!(f, "glTF refers to a file that was not provided: {uri}")
            }
            ModelError::NoMotion => write!(f, "the file has no motion of a VRM character"),
            ModelError::Image(e) => write!(f, "cannot decode a glTF texture: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<gltf::Error> for ModelError {
    fn from(e: gltf::Error) -> Self {
        ModelError::Gltf(e)
    }
}

impl From<image::ImageError> for ModelError {
    fn from(e: image::ImageError) -> Self {
        ModelError::Image(e)
    }
}

/// A glTF model: its nodes as a [`Scene`] and its animations.
///
/// Load the model once, and add it to the scene of each frame with [`Model::add_to`].
///
/// ```rust,ignore
/// let robot = Model::from_gltf(include_bytes!("RobotExpressive.glb"))?;
/// let dance = robot.animation("Dance").unwrap();
///
/// // in render_frame
/// let mut scene = self.stage.clone();
/// let instance = self.robot.add_to(&mut scene, None);
/// scene[instance.root].scale = Vec3::splat(0.5);
/// instance.play(&mut scene, dance, frame.seconds());
/// ```
#[derive(Debug, Clone)]
pub struct Model {
    pub scene: Scene,
    pub animations: Vec<AnimationClip>,
    pub cameras: Vec<ModelCamera>,
    /// The name of the material of each mesh node.
    pub(crate) materials: HashMap<NodeId, String>,
    /// The bones, the expressions and the hair of a VRM character.
    pub(crate) character: Option<Arc<crate::vrm::Character>>,
}

/// A camera of a model. [`ModelInstance::camera`] puts it where its node is, so it moves with the
/// animations of the model.
#[derive(Debug, Clone)]
pub struct ModelCamera {
    pub name: String,
    /// The node in the model. The camera looks along its -Z.
    pub node: NodeId,
    /// The lens: field of view or height, and the clip planes. The position has no meaning.
    pub lens: Camera,
}

/// A model in a scene. Model node `NodeId(i)` is `NodeId(i + offset)` in the scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInstance {
    /// The group that holds the model. Move, turn and scale the whole model with it.
    pub root: NodeId,
    /// The difference between the scene ids and the model ids.
    pub offset: u32,
    /// The number of model nodes.
    pub len: u32,
}

impl ModelInstance {
    /// The scene id of a model node.
    pub fn node(&self, model_node: NodeId) -> NodeId {
        NodeId(model_node.0 + self.offset)
    }

    /// The scene id of the first node of this instance with this name.
    pub fn find(&self, scene: &Scene, name: &str) -> Option<NodeId> {
        (self.offset..self.offset + self.len)
            .map(NodeId)
            .find(|id| scene.get(*id).and_then(|n| n.name.as_deref()) == Some(name))
    }

    /// A camera of the model where it is in the scene now. Play the animation first.
    ///
    /// ```rust,ignore
    /// let film = model.add_to(&mut scene, None);
    /// film.play(&mut scene, &model.animations[0], time);
    /// let camera = film.camera(&scene, &model.cameras[0]);
    /// ```
    pub fn camera(&self, scene: &Scene, camera: &ModelCamera) -> Camera {
        let place = scene.world_matrix(self.node(camera.node));
        let position = place.transform_point3(Vec3::ZERO);
        let ahead = place
            .transform_vector3(Vec3::NEG_Z)
            .normalize_or(Vec3::NEG_Z);
        Camera {
            position,
            target: position + ahead,
            up: place.transform_vector3(Vec3::Y).normalize_or(Vec3::Y),
            ..camera.lens
        }
    }

    /// Plays `clip` at `time` seconds, looped.
    pub fn play(&self, scene: &mut Scene, clip: &AnimationClip, time: f32) {
        self.blend(scene, clip, time, 1.0);
    }

    /// Blends `clip` at `time` seconds, looped, over the current pose. `weight` is `0..1`.
    pub fn blend(&self, scene: &mut Scene, clip: &AnimationClip, time: f32, weight: f32) {
        clip.apply_looped(scene, self.offset, time, weight);
    }
}

impl Model {
    /// Loads a `.glb` file, or a `.gltf` file with its buffers and images embedded as data
    /// URIs. A `.vrm` character has its toon materials, bones with common names for
    /// [`Model::turn`], expressions for [`Model::express`] and hair for [`Swing`](crate::Swing).
    /// Characters of VRM 0.x look to -Z, see [`Model::front`].
    pub fn from_gltf(bytes: &[u8]) -> Result<Self, ModelError> {
        Self::from_gltf_with(bytes, |_| None)
    }

    /// Loads a glTF file and reads external buffers and images with `resolve`. `resolve`
    /// gets each `uri` relative to the `.gltf` file.
    pub fn from_gltf_with(
        bytes: &[u8],
        resolve: impl Fn(&str) -> Option<Vec<u8>>,
    ) -> Result<Self, ModelError> {
        let mut gltf = gltf::Gltf::from_slice(bytes)?;
        crate::vrm::modernize(&mut gltf);
        let gltf = gltf;
        let load_uri = |uri: &str| {
            let missing = || ModelError::MissingFile(uri.to_owned());
            match uri.strip_prefix("data:") {
                Some(data) => {
                    let base64 = data.split_once(";base64,").map_or("", |(_, d)| d);
                    base64::engine::general_purpose::STANDARD
                        .decode(base64)
                        .map_err(|_| missing())
                }
                None => resolve(uri).ok_or_else(missing),
            }
        };

        let buffers = gltf
            .buffers()
            .map(|buffer| match buffer.source() {
                gltf::buffer::Source::Bin => Ok(gltf.blob.clone().unwrap_or_default()),
                gltf::buffer::Source::Uri(uri) => load_uri(uri),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let decode = |bytes: &[u8]| -> Result<_, ModelError> {
            Ok(Arc::new(image::load_from_memory(bytes)?.to_rgba8()))
        };
        let images = gltf
            .images()
            .map(|image| match image.source() {
                gltf::image::Source::View { view, .. } => buffers[view.buffer().index()]
                    .get(view.offset()..view.offset() + view.length())
                    .map(decode)
                    .transpose(),
                // An image file that is not available leaves its textures out.
                gltf::image::Source::Uri { uri, .. } => {
                    load_uri(uri).ok().map(|bytes| decode(&bytes)).transpose()
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut loader = Loader {
            buffers: &buffers,
            images: &images,
            turned: false,
            sources: gltf.textures().map(|t| t.source().index()).collect(),
            textures: HashMap::new(),
            scene: Scene::new(),
            node_ids: HashMap::new(),
            mesh_nodes: Vec::new(),
            cameras: Vec::new(),
            materials: HashMap::new(),
            looks: HashMap::new(),
        };
        let roots: Vec<gltf::Node> =
            if let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) {
                scene.nodes().collect()
            } else {
                // without scenes, the nodes that are nobody's child
                let children: std::collections::HashSet<usize> = gltf
                    .nodes()
                    .flat_map(|n| n.children().map(|c| c.index()))
                    .collect();
                gltf.nodes()
                    .filter(|n| !children.contains(&n.index()))
                    .collect()
            };
        for root in roots {
            loader.add_node(&root, None);
        }
        loader.add_skins();
        let animations = gltf.animations().map(|a| loader.animation(&a)).collect();
        let character =
            crate::vrm::Character::load(&gltf, &loader.node_ids, &loader.looks, &mut loader.scene);
        Ok(Model {
            character: character.map(Arc::new),
            scene: loader.scene,
            animations,
            cameras: loader.cameras,
            materials: loader.materials,
        })
    }

    /// A model from parts that were made in code.
    #[cfg(test)]
    pub(crate) fn from_scene(scene: Scene, animations: Vec<AnimationClip>) -> Self {
        Self {
            scene,
            animations,
            cameras: Vec::new(),
            materials: HashMap::new(),
            character: None,
        }
    }

    /// The animation clip with this name.
    pub fn animation(&self, name: &str) -> Option<&AnimationClip> {
        self.animations.iter().find(|a| a.name == name)
    }

    /// Adds the model below `parent`, or at the root for `None`. A new group node holds the
    /// model and is the root of the instance.
    pub fn add_to(&self, scene: &mut Scene, parent: Option<NodeId>) -> ModelInstance {
        let root = scene.insert(parent, Node::group());
        let offset = scene.append(Some(root), &self.scene);
        ModelInstance {
            root,
            offset,
            len: self.scene.len() as u32,
        }
    }

    /// The bounds of the model in its rest pose.
    pub fn bounds(&self) -> Aabb {
        self.scene
            .nodes()
            .filter(|(_, node)| node.parent().is_none())
            .fold(Aabb::EMPTY, |aabb, (id, _)| {
                aabb.union(self.scene.bounds(id))
            })
    }
}

/// Builds the [`Scene`] of a model from the glTF nodes.
struct Loader<'a, 'g> {
    buffers: &'a [Vec<u8>],
    images: &'a [Option<Arc<image::RgbaImage>>],
    /// The texture coordinates of the material already have the place of its textures.
    turned: bool,
    /// The image of each texture.
    sources: Vec<usize>,
    /// The textures by image index and color space (`true` for sRGB).
    textures: HashMap<(usize, bool), Arc<Texture>>,
    scene: Scene,
    /// The scene ids of the glTF nodes, by glTF node index.
    node_ids: HashMap<usize, NodeId>,
    /// The glTF nodes with meshes, for [`Loader::add_skins`].
    mesh_nodes: Vec<(NodeId, gltf::Node<'g>)>,
    cameras: Vec<ModelCamera>,
    materials: HashMap<NodeId, String>,
    /// The glTF material of each mesh node.
    looks: HashMap<NodeId, usize>,
}

impl<'g> Loader<'_, 'g> {
    /// Adds a glTF node and its subtree below `parent`. As in three.js, a node with one
    /// mesh primitive is the mesh. A node with several primitives is a group with one mesh
    /// child for each. A light is a child node.
    fn add_node(&mut self, gltf_node: &gltf::Node<'g>, parent: Option<NodeId>) {
        // A node is in the tree once. A broken file whose node is its own descendant would
        // recurse forever.
        if self.node_ids.contains_key(&gltf_node.index()) {
            return;
        }
        let (t, r, s) = gltf_node.transform().decomposed();
        let meshes: Vec<(Node, (String, Option<usize>))> =
            gltf_node.mesh().map_or_else(Vec::new, |mesh| {
                // the node overrides the default weights of the mesh
                let weights = gltf_node.weights().or(mesh.weights()).unwrap_or_default();
                let names = shape_names(&mesh);
                mesh.primitives()
                    .filter(|p| p.mode() == gltf::mesh::Mode::Triangles)
                    .map(|primitive| {
                        let mut node = self.mesh_node(&primitive);
                        if let Some(mesh) = node.mesh_mut() {
                            mesh.morph_weights = weights.to_vec();
                            let shapes = Arc::get_mut(&mut mesh.geometry).into_iter();
                            for (shape, name) in
                                shapes.flat_map(|g| &mut g.morph_targets).zip(&names)
                            {
                                shape.name = Some(name.clone());
                            }
                        }
                        let material = primitive.material();
                        let name = material.name().unwrap_or_default().to_owned();
                        (node, (name, material.index()))
                    })
                    .collect()
            });
        let (base, look, meshes) = match <[_; 1]>::try_from(meshes) {
            Ok([(mesh, look)]) => (mesh, Some(look), Vec::new()),
            Err(meshes) => (Node::group(), None, meshes),
        };
        let node = Node {
            name: gltf_node.name().map(Into::into),
            position: Vec3::from(t),
            rotation: Quat::from_array(r).normalize(),
            scale: Vec3::from(s),
            ..base
        };
        let id = self.scene.insert(parent, node);
        self.node_ids.insert(gltf_node.index(), id);
        if let Some(look) = look {
            self.wears(id, look);
        }
        if let Some(camera) = gltf_node.camera() {
            self.cameras.push(ModelCamera {
                name: (gltf_node.name().or(camera.name()))
                    .unwrap_or_default()
                    .to_owned(),
                node: id,
                lens: lens(&camera),
            });
        }

        if let Some(light) = gltf_node.light() {
            self.scene.add_to(id, Node::light(convert_light(&light)));
        }
        for (mesh, look) in meshes {
            let id = self.scene.add_to(id, mesh);
            self.wears(id, look);
        }
        if gltf_node.mesh().is_some() {
            self.mesh_nodes.push((id, gltf_node.clone()));
        }

        for child in gltf_node.children() {
            self.add_node(&child, Some(id));
        }
    }

    fn wears(&mut self, id: NodeId, (name, index): (String, Option<usize>)) {
        self.materials.insert(id, name);
        self.looks.extend(index.map(|index| (id, index)));
    }

    /// Gives the skinned meshes their skins. It runs after all nodes have ids, because a
    /// skin refers to its joints by id.
    fn add_skins(&mut self) {
        let buffers = self.buffers;
        for (id, gltf_node) in std::mem::take(&mut self.mesh_nodes) {
            let Some(skin) = gltf_node.skin() else {
                continue;
            };
            let reader = skin.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let inverse_bind_matrices = reader
                .read_inverse_bind_matrices()
                .map_or_default(|m| m.map(|m| Mat4::from_cols_array_2d(&m)).collect());
            let joints = skin
                .joints()
                .map(|j| self.node_ids.get(&j.index()).copied().unwrap_or(NodeId(0)))
                .collect();
            let skin = Skin {
                joints,
                inverse_bind_matrices: Arc::new(inverse_bind_matrices),
            };
            for target in self.scene.descendants(id) {
                if let Some(mesh) = self.scene[target].mesh_mut()
                    && mesh.geometry.skin.is_some()
                {
                    mesh.skin = Some(skin.clone());
                }
            }
        }
    }

    /// Reads an animation. It leaves out the channels of nodes outside the scene.
    fn animation(&self, animation: &gltf::Animation) -> AnimationClip {
        let buffers = self.buffers;
        let mut channels = Vec::new();
        let mut duration: f32 = 0.0;
        for channel in animation.channels() {
            let Some(&node) = self.node_ids.get(&channel.target().node().index()) else {
                continue;
            };
            let reader = channel.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let Some(times) = reader.read_inputs().map(Iterator::collect::<Vec<f32>>) else {
                continue;
            };
            duration = duration.max(times.last().copied().unwrap_or(0.0));
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let interpolation = match channel.sampler().interpolation() {
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };
            let keyframes = match outputs {
                ReadOutputs::Translations(t) => Keyframes::Translation(t.map(Vec3::from).collect()),
                ReadOutputs::Scales(s) => Keyframes::Scale(s.map(Vec3::from).collect()),
                ReadOutputs::Rotations(r) => {
                    Keyframes::Rotation(r.into_f32().map(Quat::from_array).collect())
                }
                ReadOutputs::MorphTargetWeights(w) => {
                    let values: Vec<f32> = w.into_f32().collect();
                    let per_keyframe = values.len().checked_div(times.len()).unwrap_or(0);
                    // A cubic spline stores an in tangent, a value and an out tangent.
                    let targets = match interpolation {
                        Interpolation::CubicSpline => per_keyframe / 3,
                        _ => per_keyframe,
                    };
                    Keyframes::Weights { targets, values }
                }
            };
            channels.push(Channel {
                node,
                interpolation,
                times,
                keyframes,
            });
        }
        AnimationClip {
            name: animation.name().unwrap_or_default().to_owned(),
            duration,
            channels,
        }
    }

    /// A mesh node of a primitive. A primitive without normals is flat shaded, as the
    /// glTF specification asks.
    fn mesh_node(&mut self, primitive: &gltf::Primitive) -> Node {
        let source = primitive.material();
        let place = Place::of(&source);
        let mut geometry = self.geometry(primitive, &place);
        self.turned = place.rotation != 0.0;
        let mut material = self.material(&source);
        material.flat_shading |= primitive.get(&gltf::Semantic::Normals).is_none();
        if material.toon.is_some() {
            // MToon has no vertex colors, and old files have some without meaning.
            geometry.colors.clear();
        }
        Node::mesh(geometry, material)
    }

    fn geometry(&self, primitive: &gltf::Primitive, place: &Place) -> Geometry {
        let reader = primitive.reader(|b| self.buffers.get(b.index()).map(Vec::as_slice));
        let positions = vec3s(reader.read_positions());
        let indices: Vec<u32> = reader.read_indices().map_or_else(
            || (0..positions.len() as u32).collect(),
            |i| i.into_u32().collect(),
        );
        let normals = vec3s(reader.read_normals());
        let uvs: Vec<Vec2> = reader
            .read_tex_coords(place.set)
            .or_else(|| reader.read_tex_coords(0))
            .map_or_default(|uv| uv.into_f32().map(|uv| place.apply(uv.into())).collect());
        let mut geometry = Geometry::new(positions, normals, uvs, indices);
        if let Some(colors) = reader.read_colors(0) {
            geometry.colors = colors.into_rgba_f32().map(Vec4::from).collect();
        }
        if let (Some(joints), Some(weights)) = (reader.read_joints(0), reader.read_weights(0)) {
            // The weights of each vertex add up to 1.
            let normalize = |w: [f32; 4]| {
                let sum: f32 = w.iter().sum();
                if sum > 0.0 {
                    w.map(|x| x / sum)
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                }
            };
            geometry.skin = Some(SkinWeights {
                joints: joints.into_u16().collect(),
                weights: weights.into_f32().map(normalize).collect(),
            });
        }
        geometry
            .morph_targets
            .extend(
                reader
                    .read_morph_targets()
                    .map(|(positions, normals, _)| MorphTarget {
                        name: None,
                        positions: vec3s(positions),
                        normals: vec3s(normals),
                    }),
            );
        geometry
    }

    /// A texture with its place, from the information in a material.
    fn placed(&mut self, info: &gltf::texture::Info, srgb: bool) -> Option<Arc<Texture>> {
        let texture = self.texture(info.texture().source().index(), srgb)?;
        let place = info.texture_transform().filter(|_| !self.turned);
        Some(place.map_or_else(
            || Arc::clone(&texture),
            |place| moved(&texture, place.scale(), place.offset()),
        ))
    }

    /// The texture of a material extension that the `gltf` crate does not know.
    fn extra(&mut self, info: Option<&Value>, srgb: bool) -> Option<Arc<Texture>> {
        let info = info?;
        let index = info.get("index")?.as_u64()? as usize;
        let texture = self.texture(*self.sources.get(index)?, srgb)?;
        let place = info
            .get("extensions")
            .and_then(|e| e.get("KHR_texture_transform"))
            .filter(|_| !self.turned);
        Some(place.map_or_else(
            || Arc::clone(&texture),
            |place| {
                let [u, v, _] = numbers(place.get("scale"), 1.0);
                let [x, y, _] = numbers(place.get("offset"), 0.0);
                moved(&texture, [u, v], [x, y])
            },
        ))
    }

    /// A linear texture with its place from the JSON of `KHR_texture_transform`.
    fn plain(&mut self, image: usize, place: Option<&Value>) -> Option<Arc<Texture>> {
        let texture = self.texture(image, false)?;
        let Some(place) = place.filter(|_| !self.turned) else {
            return Some(texture);
        };
        let [u, v, _] = numbers(place.get("scale"), 1.0);
        let [x, y, _] = numbers(place.get("offset"), 0.0);
        Some(moved(&texture, [u, v], [x, y]))
    }

    /// Adds what the material extensions say that the `gltf` crate does not know.
    fn extend(&mut self, material: &gltf::Material, m: &mut Material) {
        use MaterialValue as Of;
        use TextureChannel::{Alpha, Blue, Green, Red};

        let mut maps = Vec::new();
        let mut add = |loader: &mut Self, value, channel, info: Option<&Value>, low: f32| {
            if let Some(texture) = loader.extra(info, false) {
                maps.push(ValueMap {
                    value,
                    texture,
                    channel,
                    low,
                });
            }
        };
        let number = |e: &Value, name: &str, or: f32| {
            e.get(name).and_then(Value::as_f64).map_or(or, |v| v as f32)
        };
        if let Some(e) = material.extension_value("KHR_materials_clearcoat") {
            m.clearcoat = number(e, "clearcoatFactor", 0.0);
            m.clearcoat_roughness = number(e, "clearcoatRoughnessFactor", 0.0);
            add(self, Of::Clearcoat, Red, e.get("clearcoatTexture"), 0.0);
            let rough = e.get("clearcoatRoughnessTexture");
            add(self, Of::ClearcoatRoughness, Green, rough, 0.0);
        }
        if let Some(e) = material.extension_value("KHR_materials_sheen") {
            let color = Vec3::from(numbers(e.get("sheenColorFactor"), 0.0));
            // The brightest channel is the amount.
            m.sheen = color.max_element();
            m.sheen_color = Rgb(color / m.sheen.max(1e-6));
            m.sheen_roughness = number(e, "sheenRoughnessFactor", 0.0);
            let rough = e.get("sheenRoughnessTexture");
            add(self, Of::SheenRoughness, Alpha, rough, 0.0);
        }
        if let Some(e) = material.extension_value("KHR_materials_anisotropy") {
            m.anisotropy = number(e, "anisotropyStrength", 0.0);
            // V goes down in glTF, so counterclockwise is clockwise here.
            m.anisotropy_rotation = -number(e, "anisotropyRotation", 0.0);
            add(self, Of::Anisotropy, Blue, e.get("anisotropyTexture"), 0.0);
        }
        if let Some(e) = material.extension_value("KHR_materials_iridescence")
            && number(e, "iridescenceFactor", 0.0) > 0.0
        {
            let (low, high) = (
                number(e, "iridescenceThicknessMinimum", 100.0),
                number(e, "iridescenceThicknessMaximum", 400.0),
            );
            m.film_thickness = high;
            m.film_ior = number(e, "iridescenceIor", 1.3);
            let thickness = e.get("iridescenceThicknessTexture");
            add(
                self,
                Of::FilmThickness,
                Green,
                thickness,
                low / high.max(1e-6),
            );
        }
        if let Some(e) = material.extension_value("KHR_materials_dispersion") {
            m.dispersion = number(e, "dispersion", 0.0);
        }
        if let Some(info) = material
            .transmission()
            .and_then(|t| t.transmission_texture())
            && let Some(texture) = self.placed(&info, false)
        {
            maps.push(ValueMap {
                value: Of::Transmission,
                texture,
                channel: Red,
                low: 0.0,
            });
        }
        if let Some(info) = material.specular().and_then(|s| s.specular_texture())
            && let Some(texture) = self.placed(&info, false)
        {
            maps.push(ValueMap {
                value: Of::Specular,
                texture,
                channel: Alpha,
                low: 0.0,
            });
        }
        m.value_maps = maps;
    }

    /// The texture of a glTF image in a color space. Each pair decodes once.
    fn texture(&mut self, index: usize, srgb: bool) -> Option<Arc<Texture>> {
        if let Some(texture) = self.textures.get(&(index, srgb)) {
            return Some(Arc::clone(texture));
        }
        let image = self.images.get(index)?.as_ref()?;
        let texture = Arc::new(Texture::from_rgba8(
            image.width(),
            image.height(),
            image.as_raw(),
            srgb,
        ));
        self.textures.insert((index, srgb), Arc::clone(&texture));
        Some(texture)
    }

    fn material(&mut self, material: &gltf::Material) -> Material {
        use gltf::material::AlphaMode;

        let pbr = material.pbr_metallic_roughness();
        let [r, g, b, a] = pbr.base_color_factor();
        let [er, eg, eb] = material.emissive_factor();
        let alpha_mode = material.alpha_mode();
        let normal = material.normal_texture();
        let mut m = Material {
            shading: if material.unlit() {
                Shading::Unlit
            } else {
                Shading::Standard
            },
            color: Rgb::linear(r, g, b),
            // an OPAQUE material ignores alpha
            opacity: if alpha_mode == AlphaMode::Opaque {
                1.0
            } else {
                a
            },
            metalness: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: Rgb::linear(er, eg, eb),
            emissive_intensity: material.emissive_strength().unwrap_or(1.0),
            side: if material.double_sided() {
                Side::Double
            } else {
                Side::Front
            },
            transparent: alpha_mode != AlphaMode::Opaque,
            // the cut out parts of a MASK material hide what is behind them
            depth_write: alpha_mode == AlphaMode::Mask,
            map: pbr
                .base_color_texture()
                .and_then(|info| self.placed(&info, true)),
            metal_rough_map: pbr
                .metallic_roughness_texture()
                .and_then(|info| self.placed(&info, false)),
            emissive_map: material
                .emissive_texture()
                .and_then(|info| self.placed(&info, true)),
            normal_scale: normal
                .as_ref()
                .map_or(1.0, gltf::material::NormalTexture::scale),
            normal_map: normal.and_then(|info| {
                let place = info.extension_value("KHR_texture_transform");
                self.plain(info.texture().source().index(), place)
            }),
            ao_map: material.occlusion_texture().and_then(|info| {
                let place = info.extension_value("KHR_texture_transform");
                self.plain(info.texture().source().index(), place)
            }),
            specular: material.specular().map_or(1.0, |s| s.specular_factor()),
            transmission: material
                .transmission()
                .map_or(0.0, |t| t.transmission_factor()),
            ior: material.ior().unwrap_or(1.5),
            attenuation_color: material.volume().map_or(Rgb::WHITE, |v| {
                let [r, g, b] = v.attenuation_color();
                Rgb::linear(r, g, b)
            }),
            attenuation_distance: material
                .volume()
                .map_or(f32::INFINITY, |v| v.attenuation_distance()),
            // Without a volume, glTF glass is a pane.
            thin: material.transmission().is_some()
                && material
                    .volume()
                    .is_none_or(|v| v.thickness_factor() <= 0.0),
            ..Default::default()
        };
        self.extend(material, &mut m);
        if alpha_mode == AlphaMode::Mask {
            cut(&mut m, material.alpha_cutoff().unwrap_or(0.5));
        }
        if let Some(toon) = material.extension_value("VRMC_materials_mtoon") {
            self.draw(toon, &mut m);
        }
        if let Some(more) = material.extension_value("VRMC_materials_hdr_emissiveMultiplier") {
            let times = more.get("emissiveMultiplier").and_then(Value::as_f64);
            m.emissive_intensity *= times.unwrap_or(1.0) as f32;
        }
        m
    }

    /// Makes a drawing of a material, from the JSON of `VRMC_materials_mtoon`.
    fn draw(&mut self, v: &Value, m: &mut Material) {
        let number = |name: &str, or: f32| {
            let number = v.get(name).and_then(Value::as_f64);
            number.map_or(or, |v| v as f32)
        };
        let color = |name: &str, or: f32| Rgb(Vec3::from(numbers(v.get(name), or)));
        let is_blended = m.transparent && m.order == 0;
        if is_blended {
            m.depth_write = v.get("transparentWithZWrite") == Some(&Value::Bool(true));
            // Those that hide what is behind them come first.
            m.order = number("renderQueueOffsetNumber", 0.0) as i32;
            m.order -= if m.depth_write { 20 } else { 0 };
        }
        (m.shading, m.metalness, m.roughness) = (Shading::Standard, 0.0, 1.0);
        let shift = v.get("shadingShiftTexture");
        let width = number("outlineWidthFactor", 0.0);
        let mode = v.get("outlineWidthMode").and_then(Value::as_str);
        let has_outline = !matches!(mode, None | Some("none")) && width > 0.0;
        m.toon = Some(Toon {
            shade: color("shadeColorFactor", 0.0),
            shade_map: self.extra(v.get("shadeMultiplyTexture"), true),
            shift: number("shadingShiftFactor", 0.0),
            shift_map: self.extra(shift, false),
            shift_scale: (shift.and_then(|v| v.get("scale")?.as_f64())).map_or(1.0, |v| v as f32),
            hardness: number("shadingToonyFactor", 0.9),
            evenness: number("giEqualizationFactor", 0.9),
            matcap: self.extra(v.get("matcapTexture"), true),
            matcap_color: color("matcapFactor", 1.0),
            rim: color("parametricRimColorFactor", 0.0),
            rim_power: number("parametricRimFresnelPowerFactor", 5.0),
            rim_lift: number("parametricRimLiftFactor", 0.0),
            rim_map: self.extra(v.get("rimMultiplyTexture"), true),
            rim_lighting: number("rimLightingMixFactor", 1.0),
            outline: has_outline.then(|| Outline {
                width,
                on_screen: mode == Some("screenCoordinates"),
                width_map: self.extra(v.get("outlineWidthMultiplyTexture"), false),
                color: color("outlineColorFactor", 0.0),
                lighting: number("outlineLightingMixFactor", 1.0),
            }),
            scroll: Vec2::new(
                number("uvAnimationScrollXSpeedFactor", 0.0),
                number("uvAnimationScrollYSpeedFactor", 0.0),
            ),
            spin: number("uvAnimationRotationSpeedFactor", 0.0),
            motion_map: self.extra(v.get("uvAnimationMaskTexture"), false),
            ..Toon::default()
        });
    }
}

/// The texture coordinates of a material: their set and how `KHR_texture_transform` turns them.
struct Place {
    set: u32,
    offset: Vec2,
    rotation: f32,
    scale: Vec2,
}

impl Place {
    /// That of the first texture. A rotation goes into the coordinates of the mesh, because
    /// textures only have a scale and an offset.
    fn of(material: &gltf::Material) -> Self {
        let pbr = material.pbr_metallic_roughness();
        let first = (pbr.base_color_texture())
            .or_else(|| pbr.metallic_roughness_texture())
            .or_else(|| material.emissive_texture())
            .or_else(|| material.transmission()?.transmission_texture())
            .or_else(|| material.specular()?.specular_texture());
        if let Some(info) = first {
            let place = info.texture_transform();
            return Self {
                set: (place
                    .as_ref()
                    .and_then(gltf::texture::TextureTransform::tex_coord))
                .unwrap_or(info.tex_coord()),
                offset: place.as_ref().map_or(Vec2::ZERO, |p| p.offset().into()),
                rotation: place
                    .as_ref()
                    .map_or(0.0, gltf::texture::TextureTransform::rotation),
                scale: place.as_ref().map_or(Vec2::ONE, |p| p.scale().into()),
            };
        }
        if let Some(normal) = material.normal_texture() {
            let place = normal.extension_value("KHR_texture_transform");
            return Self::read(normal.tex_coord(), place);
        }
        if let Some(shade) = material.occlusion_texture() {
            let place = shade.extension_value("KHR_texture_transform");
            return Self::read(shade.tex_coord(), place);
        }
        // The textures of the extensions that `Loader::extend` reads.
        let all = material.extensions().into_iter().flat_map(|e| e.values());
        let info = (all.filter_map(Value::as_object))
            .flat_map(|e| e.values())
            .find(|v| v.get("index").is_some());
        let set = info.and_then(|v| v.get("texCoord")?.as_u64());
        let place = info.and_then(|v| v.get("extensions")?.get("KHR_texture_transform"));
        Self::read(set.unwrap_or(0) as u32, place)
    }

    /// From the JSON of `KHR_texture_transform`.
    fn read(set: u32, place: Option<&Value>) -> Self {
        let get = |name: &str| place.and_then(|p| p.get(name));
        let pair = |name: &str, or: f32| {
            let [x, y, _] = numbers(get(name), or);
            Vec2::new(x, y)
        };
        Self {
            set: get("texCoord")
                .and_then(Value::as_u64)
                .map_or(set, |s| s as u32),
            offset: pair("offset", 0.0),
            rotation: get("rotation")
                .and_then(Value::as_f64)
                .map_or(0.0, |r| r as f32),
            scale: pair("scale", 1.0),
        }
    }

    fn apply(&self, uv: Vec2) -> Vec2 {
        if self.rotation == 0.0 {
            return uv;
        }
        let (sin, cos) = self.rotation.sin_cos();
        let uv = uv * self.scale;
        // Counterclockwise in an image whose V goes down.
        Vec2::new(cos * uv.x + sin * uv.y, cos * uv.y - sin * uv.x) + self.offset
    }
}

fn lens(camera: &gltf::Camera) -> Camera {
    match camera.projection() {
        gltf::camera::Projection::Perspective(p) => {
            Camera::perspective(p.yfov().to_degrees()).clip(p.znear(), p.zfar().unwrap_or(1e5))
        }
        gltf::camera::Projection::Orthographic(o) => {
            Camera::orthographic(o.ymag() * 2.0).clip(o.znear(), o.zfar())
        }
    }
}

/// Leaves out the parts of a `MASK` material with less alpha than `least`, and shows the others in
/// full. A material without such parts becomes a solid one.
fn cut(m: &mut Material, least: f32) {
    let shown = |alpha: f32| alpha >= least;
    let mut is_solid = true;
    if let Some(map) = &mut m.map {
        let opacity = m.opacity;
        let texture = Texture::clone(map);
        *map = Arc::new(texture.with_alpha(|alpha| {
            let shown = shown(alpha * opacity);
            is_solid &= shown;
            f32::from(shown)
        }));
        m.opacity = 1.0;
    } else {
        is_solid = shown(m.opacity);
        m.opacity = f32::from(is_solid);
    }
    m.transparent = !is_solid;
    m.depth_write = true;
    // They hide what is behind them, so they come before all that blends.
    m.order = if is_solid { 0 } else { -30 };
}

/// The same image with another scale and place.
fn moved(texture: &Arc<Texture>, scale: [f32; 2], offset: [f32; 2]) -> Arc<Texture> {
    let mut texture = Texture::clone(texture);
    (texture.repeat, texture.offset) = (Vec2::from(scale), Vec2::from(offset));
    Arc::new(texture)
}

/// Up to three numbers of a list, `or` for missing ones.
fn numbers(list: Option<&Value>, or: f32) -> [f32; 3] {
    std::array::from_fn(|i| {
        let number = list.and_then(|l| l.get(i)).and_then(Value::as_f64);
        number.map_or(or, |v| v as f32)
    })
}

/// The names of the morph targets, which exporters write into the extras of a mesh or, as
/// `UniVRM`, of its primitives.
fn shape_names(mesh: &gltf::Mesh) -> Vec<String> {
    let names = |extras: &gltf::json::Extras| -> Option<Vec<String>> {
        let extras: Value = gltf::json::deserialize::from_str(extras.as_ref()?.get()).ok()?;
        let names = extras.get("targetNames")?.as_array()?.iter();
        Some(
            names
                .map(|n| n.as_str().unwrap_or_default().to_owned())
                .collect(),
        )
    };
    names(mesh.extras())
        .or_else(|| mesh.primitives().find_map(|p| names(p.extras())))
        .unwrap_or_default()
}

/// Reads a glTF vector attribute. A missing attribute gives no values.
fn vec3s(values: Option<impl Iterator<Item = [f32; 3]>>) -> Vec<Vec3> {
    values.map_or_default(|v| v.map(Vec3::from).collect())
}

/// Converts a `KHR_lights_punctual` light. glTF lights shine down -Z of their node.
fn convert_light(light: &gltf::khr_lights_punctual::Light) -> Light {
    let color = Rgb::from(light.color());
    let intensity = light.intensity();
    let light_range = light.range();
    match light.kind() {
        gltf::khr_lights_punctual::Kind::Directional => {
            Light::directional(color, intensity, Vec3::Z)
        }
        gltf::khr_lights_punctual::Kind::Point => {
            Light::point(color, intensity, light.range().unwrap_or(0.0))
        }
        gltf::khr_lights_punctual::Kind::Spot {
            outer_cone_angle,
            inner_cone_angle,
        } => {
            let penumbra = if outer_cone_angle > 0.0 {
                1.0 - inner_cone_angle / outer_cone_angle
            } else {
                0.0
            };
            let mut spot = Light::spot(color, intensity, outer_cone_angle, penumbra);
            if let Light::Spot(light) = &mut spot {
                light.distance = light_range.unwrap_or(0.0);
            }
            spot.pointing(Vec3::NEG_Z)
        }
    }
}
