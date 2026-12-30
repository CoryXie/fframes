//! Shots from Blender, written by `blender/export.py`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use glam::{Mat4, Vec2, Vec3};
use gltf::json::Value;

use crate::Strand;
use crate::smoke::Grid;
use crate::{
    Background, Camera, Environment, EnvironmentMap, Focus, Geometry, Instances, Light, Material,
    Model, ModelError, Node, NodeId, PathTracing, Renderer, Rgb, Scene, Side, Smoke, ToneMapping,
};

/// The reason why a shot does not load.
#[derive(Debug)]
pub enum BlenderError {
    /// A file is missing or cannot be read.
    File(PathBuf, std::io::Error),
    /// `scene.glb` does not load.
    Model(ModelError),
    /// `scene.json` or a binary file is not what `export.py` writes.
    Format(String),
}

impl std::fmt::Display for BlenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File(path, e) => write!(f, "{}: {e}", path.display()),
            Self::Model(e) => write!(f, "scene.glb: {e}"),
            Self::Format(what) => write!(f, "not a shot of export.py: {what}"),
        }
    }
}

impl std::error::Error for BlenderError {}

/// A shot from Blender with everything that moves in it: models, skeletons, rigid bodies, cloth,
/// liquids, hair, smoke, scattered copies, lights, the camera and the world.
///
/// `blender -b shot.blend -P blender/export.py -- shot/` writes the folder.
///
/// ```rust,ignore
/// // In the constructor:
/// let film = BlenderShot::open("shot")?;
/// let shot = TracedShot::new(film.renderer(), 0..film.frames());
///
/// // In render_frame:
/// let image = shot.render(frame.index, |index| film.at(index as f32));
/// ```
///
/// The scene is an ordinary [`Scene`], so text, particles and other nodes can be added to it.
/// Only path tracing shows it like Cycles. [`BlenderShot::notes`] tells what is different.
#[derive(Debug)]
pub struct BlenderShot {
    model: Model,
    /// Everything that does not move, with the model.
    stage: Scene,
    offset: u32,
    rate: f32,
    count: usize,
    size: (u32, u32),
    tone: ToneMapping,
    exposure: Vec<f32>,
    cameras: Vec<Camera>,
    lamps: Vec<Lamp>,
    meshes: Vec<Moving>,
    smokes: Vec<Plume>,
    copies: Vec<Copies>,
    furs: Vec<Hairs>,
    /// Nodes that are not there in some frames.
    hidden: Vec<(NodeId, Vec<bool>)>,
    notes: Vec<String>,
    /// The last frames of the meshes.
    recent: Mutex<Vec<(usize, usize, Parts)>>,
}

/// A lamp in each frame, `None` while it is hidden.
#[derive(Debug)]
struct Lamp {
    kind: Kind,
    frames: Vec<Option<LampFrame>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Sun,
    Point,
    Spot,
    Area,
}

#[derive(Debug, Clone, Copy)]
struct LampFrame {
    color: Vec3,
    power: f32,
    at: Vec3,
    down: Vec3,
    across: Vec3,
    size: f32,
    sides: Vec2,
    round: bool,
    cone: f32,
    blend: f32,
}

/// The part of a mesh with one material.
#[derive(Debug)]
struct Part {
    material: usize,
    geometry: Arc<Geometry>,
    /// How far each vertex goes in a frame, empty when it is not known.
    speed: Vec<Vec3>,
}

/// The geometry of a mesh for each of its materials.
type List = Vec<Part>;
type Parts = Arc<List>;

/// A mesh with other vertices in each frame.
#[derive(Debug)]
struct Moving {
    file: Blob,
    materials: Vec<Material>,
    frames: Vec<Option<MeshFrame>>,
}

#[derive(Debug, Clone)]
struct MeshFrame {
    at: u64,
    /// The frame that has the texture coordinates and the triangles.
    shape: usize,
    /// The material, the number of vertices and the number of indices of each part.
    parts: Vec<(usize, usize, usize)>,
    /// The way of each vertex in a frame is in the file too.
    speed: bool,
}

/// Hair with other points in each frame.
#[derive(Debug)]
struct Hairs {
    file: Blob,
    frames: Vec<Option<HairFrame>>,
    material: Material,
    /// How much each hair differs in brightness.
    vary: f32,
    /// The hairs of the last frame that was read.
    recent: Mutex<Option<(usize, Arc<Vec<Strand>>)>>,
}

#[derive(Debug)]
struct HairFrame {
    at: u64,
    /// The frame that has the number of points and the radii of the hairs.
    shape: usize,
    is_first: bool,
    hairs: usize,
    points: usize,
}

#[derive(Debug)]
struct Plume {
    file: Blob,
    frames: Vec<Option<Cloud>>,
    look: Smoke,
    /// The temperature of the heat 1 and how much of its light there is, 0 without fire.
    kelvin: f32,
    fire: f32,
}

/// The grid of a frame.
#[derive(Debug)]
struct Cloud {
    at: u64,
    size: [usize; 3],
    place: Mat4,
    /// The hottest place. The cells are parts of it.
    hot: f32,
}

#[derive(Debug)]
struct Copies {
    parts: Vec<(Material, Arc<Geometry>)>,
    file: Blob,
    /// Where the matrices of a frame are, and how many.
    frames: Vec<(u64, usize)>,
}

/// A binary file that stays open. Frames read their part when they need it.
#[derive(Debug)]
struct Blob {
    path: PathBuf,
    file: Mutex<File>,
    size: u64,
}

impl Blob {
    fn open(folder: &Path, name: &str) -> Result<Self, BlenderError> {
        // Only files of the folder.
        let plain = Path::new(name).file_name().is_some_and(|n| n == name);
        if !plain {
            return Err(BlenderError::Format(format!("the file name {name:?}")));
        }
        let path = folder.join(name);
        let open = || {
            let file = File::open(&path)?;
            let size = file.metadata()?.len();
            Ok((file, size))
        };
        match open() {
            Ok((file, size)) => Ok(Self {
                file: Mutex::new(file),
                size,
                path,
            }),
            Err(e) => Err(BlenderError::File(path, e)),
        }
    }

    /// Whether the file has `count` bytes from `at` on.
    fn has(&self, at: u64, count: usize) -> bool {
        at.checked_add(count as u64)
            .is_some_and(|end| end <= self.size)
    }

    fn read(&self, at: u64, count: usize) -> Result<Vec<u8>, BlenderError> {
        if !self.has(at, count) {
            let what = format!("{} is too short", self.path.display());
            return Err(BlenderError::Format(what));
        }
        let mut bytes = vec![0; count];
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(at))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| BlenderError::File(self.path.clone(), e))?;
        Ok(bytes)
    }

    fn floats(&self, at: u64, count: usize) -> Result<Vec<f32>, BlenderError> {
        let bytes = self.read(at, count * 4)?;
        Ok((bytes.as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
}

// ---- reading JSON

fn missing(name: &str) -> BlenderError {
    BlenderError::Format(format!("{name} in scene.json"))
}

fn number(v: &Value, name: &str) -> Result<f32, BlenderError> {
    let found = v.get(name).and_then(Value::as_f64);
    found.map(|x| x as f32).ok_or_else(|| missing(name))
}

fn number_or(v: &Value, name: &str, or: f32) -> f32 {
    number(v, name).unwrap_or(or)
}

fn whole(v: &Value, name: &str) -> Result<usize, BlenderError> {
    let found = v.get(name).and_then(Value::as_u64);
    found.map(|x| x as usize).ok_or_else(|| missing(name))
}

fn list<'v>(v: &'v Value, name: &str) -> Result<&'v Vec<Value>, BlenderError> {
    v.get(name)
        .and_then(Value::as_array)
        .ok_or_else(|| missing(name))
}

fn text<'v>(v: &'v Value, name: &str) -> Result<&'v str, BlenderError> {
    v.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| missing(name))
}

fn numbers<const N: usize>(v: &Value, name: &str) -> Result<[f32; N], BlenderError> {
    let list = list(v, name)?;
    if list.len() < N {
        return Err(missing(name));
    }
    Ok(std::array::from_fn(|i| {
        list[i].as_f64().unwrap_or_default() as f32
    }))
}

fn vector(v: &Value, name: &str) -> Result<Vec3, BlenderError> {
    numbers(v, name).map(Vec3::from_array)
}

fn flag(v: &Value, name: &str) -> bool {
    v.get(name).and_then(Value::as_bool).unwrap_or(false)
}

/// A list with an entry for each frame.
fn each<'v>(v: &'v Value, name: &str, count: usize) -> Result<&'v Vec<Value>, BlenderError> {
    let found = list(v, name)?;
    if found.len() < count {
        return Err(missing(name));
    }
    Ok(found)
}

/// `None` for `null`.
fn some<T>(
    v: &Value,
    read: impl FnOnce(&Value) -> Result<T, BlenderError>,
) -> Result<Option<T>, BlenderError> {
    if v.is_null() {
        Ok(None)
    } else {
        read(v).map(Some)
    }
}

impl BlenderShot {
    /// Opens the folder that `export.py` wrote. Frames of simulations stay on the disk until they
    /// are needed.
    pub fn open(folder: impl AsRef<Path>) -> Result<Self, BlenderError> {
        let folder = folder.as_ref();
        let read = |name: &str| {
            let path = folder.join(name);
            std::fs::read(&path).map_err(|e| BlenderError::File(path, e))
        };
        let data: Value = gltf::json::deserialize::from_slice(&read("scene.json")?)
            .map_err(|e| BlenderError::Format(format!("scene.json: {e}")))?;
        let mut model = Model::from_gltf(&read("scene.glb")?).map_err(BlenderError::Model)?;
        let count = whole(&data, "count")?.max(1);
        let looks = looks(&mut model, data.get("materials"));

        let mut stage = Scene::new();
        let instance = model.add_to(&mut stage, None);
        if let Some(holder) = instance.find(&stage, "fframes materials") {
            stage[holder].visible = false;
        }
        light_world(&mut stage, &data, folder)?;

        let size: [f32; 2] = numbers(&data, "size")?;
        let hidden = (data
            .get("hidden")
            .and_then(Value::as_object)
            .into_iter()
            .flatten())
        .filter_map(|(name, frames)| {
            let node = instance.find(&stage, name)?;
            let frames = frames.as_array()?.iter();
            Some((node, frames.map(|f| f.as_bool() == Some(true)).collect()))
        })
        .collect();
        let exposure = each(&data, "exposure", count)?.iter();
        Ok(Self {
            offset: instance.offset,
            rate: number(&data, "rate")?.max(1e-3),
            count,
            size: (size[0].max(1.0) as u32, size[1].max(1.0) as u32),
            tone: match text(&data, "view")? {
                "Standard" | "Raw" => ToneMapping::Linear,
                "Khronos PBR Neutral" => ToneMapping::Neutral,
                _ => ToneMapping::AgX,
            },
            exposure: exposure.map(|v| v.as_f64().unwrap_or(1.0) as f32).collect(),
            cameras: (each(&data, "camera", count)?.iter().map(camera))
                .collect::<Result<_, _>>()?,
            lamps: (list(&data, "lights")?.iter())
                .map(|v| lamp(v, count))
                .collect::<Result<_, _>>()?,
            meshes: (list(&data, "meshes")?.iter())
                .map(|v| moving(v, folder, count, &looks))
                .collect::<Result<_, _>>()?,
            smokes: (list(&data, "smoke")?.iter())
                .map(|v| plume(v, folder, count))
                .collect::<Result<_, _>>()?,
            copies: (list(&data, "copies")?.iter())
                .map(|v| copies(v, folder, count, &looks))
                .collect::<Result<_, _>>()?,
            furs: (data
                .get("hair")
                .and_then(Value::as_array)
                .into_iter()
                .flatten())
            .map(|v| hairs(v, folder, count))
            .collect::<Result<_, _>>()?,
            hidden,
            notes: (list(&data, "notes")?.iter())
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            recent: Mutex::default(),
            stage,
            model,
        })
    }

    /// The number of frames.
    pub fn frames(&self) -> usize {
        self.count
    }

    /// The frames per second of the scene in Blender. Use the same for `Video::FPS`.
    pub fn frame_rate(&self) -> f32 {
        self.rate
    }

    /// What does not look like in Blender, for example materials that have to be baked.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// The size, the exposure and the colors of the scene in Blender, with path tracing.
    pub fn renderer(&self) -> Renderer {
        Renderer::new(self.size.0, self.size.1)
            .tone_mapping(self.tone)
            .exposure(self.exposure[0])
            .path_traced(PathTracing::default())
    }

    /// The scene and the camera of a frame, counted from 0. Between two whole frames everything is
    /// in between, for [`Renderer::render_motion_blur`].
    pub fn at(&self, frame: f32) -> (Scene, Camera) {
        let last = (self.count - 1) as f32;
        let frame = if frame.is_finite() {
            frame.clamp(0.0, last)
        } else {
            0.0
        };
        let (index, part) = (frame as usize, frame.fract());
        let next = (index + 1).min(self.count - 1);
        let mut scene = self.stage.clone();
        for clip in &self.model.animations {
            clip.apply(&mut scene, self.offset, frame / self.rate, 1.0);
        }
        for (node, frames) in &self.hidden {
            let is_hidden = frames.get(index).copied().unwrap_or(false);
            scene[*node].visible = !is_hidden;
        }
        for lamp in &self.lamps {
            if let Some(now) = lamp.frames[index] {
                let later = lamp.frames[next].unwrap_or(now);
                scene.add(lamp_node(lamp.kind, &now.between(&later, part)));
            }
        }
        for (k, mesh) in self.meshes.iter().enumerate() {
            let Some(now) = self.parts(k, index) else {
                continue;
            };
            let later = (part > 0.0).then(|| self.parts(k, next)).flatten();
            if let Some(later) = later.as_ref().filter(|_| mesh.same_shape(index, next)) {
                for (now, later) in now.iter().zip(later.iter()) {
                    let geometry = between(&now.geometry, &later.geometry, part);
                    scene.add(Node::mesh(geometry, mesh.materials[now.material].clone()));
                }
                continue;
            }
            // A liquid has other vertices in each frame, but they know their way.
            let (list, way) = match later {
                Some(later) if part > 0.5 => (later, part - 1.0),
                _ => (now, part),
            };
            for now in list.iter() {
                let geometry = if way == 0.0 || now.speed.is_empty() {
                    now.geometry.clone()
                } else {
                    Arc::new(moved(&now.geometry, &now.speed, way))
                };
                scene.add(Node::mesh(geometry, mesh.materials[now.material].clone()));
            }
        }
        for fur in &self.furs {
            let Some(now) = told(fur.at(index)).flatten() else {
                continue;
            };
            let later = (part > 0.0).then(|| told(fur.at(next)).flatten()).flatten();
            let same = |later: &Arc<Vec<Strand>>| {
                later.len() == now.len()
                    && (now.iter().zip(later.iter())).all(|(a, b)| a.points.len() == b.points.len())
            };
            let hairs = match later.filter(same) {
                Some(later) => fur.mesh(&strands_between(&now, &later, part)),
                None => fur.mesh(&now),
            };
            scene.add(Node::mesh(hairs, fur.material.clone()));
        }
        for smoke in self
            .smokes
            .iter()
            .filter_map(|s| told(s.at(index)).flatten())
        {
            scene.smoke.push(smoke);
        }
        for copies in &self.copies {
            let (at, count) = copies.frames[index];
            if count == 0 {
                continue;
            }
            let Some(rows) = told(copies.file.floats(at, count * 12)) else {
                continue;
            };
            let places = rows.as_chunks::<12>().0.iter().map(|m| {
                Mat4::from_cols_array(&[
                    m[0], m[4], m[8], 0.0, m[1], m[5], m[9], 0.0, m[2], m[6], m[10], 0.0, m[3],
                    m[7], m[11], 1.0,
                ])
            });
            let places = Arc::new(Instances::new(places));
            for (material, geometry) in &copies.parts {
                let node = Node::instanced(geometry.clone(), material.clone(), places.clone());
                scene.add(node);
            }
        }
        let (now, later) = (self.cameras[index], self.cameras[next]);
        (scene, camera_between(now, later, part))
    }

    /// A mesh in a frame, from the memory when it was used just now.
    fn parts(&self, mesh: usize, frame: usize) -> Option<Parts> {
        let lock = || self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        let known = lock()
            .iter()
            .find(|(m, f, _)| (*m, *f) == (mesh, frame))
            .map(|e| e.2.clone());
        if known.is_some() {
            return known;
        }
        let parts = Arc::new(told(self.meshes[mesh].read(frame)).flatten()?);
        let mut recent = lock();
        recent.push((mesh, frame, parts.clone()));
        if recent.len() > self.meshes.len() * 6 {
            recent.remove(0);
        }
        Some(parts)
    }
}

/// The value, or a message and nothing: a frame without its smoke is better than no film.
fn told<T>(result: Result<T, BlenderError>) -> Option<T> {
    result
        .map_err(|e| eprintln!("a part of the Blender shot is missing: {e}"))
        .ok()
}

/// Gives the materials of the model the numbers that glTF has not. Returns all of them by name.
fn looks(model: &mut Model, values: Option<&Value>) -> HashMap<String, Material> {
    let mut looks = HashMap::new();
    let Model {
        scene, materials, ..
    } = model;
    for (node, name) in materials.iter() {
        let Some(material) = scene[*node].material_mut() else {
            continue;
        };
        if let Some(v) = values.and_then(|v| v.get(name)) {
            adjust(material, v);
        }
        looks
            .entry(name.clone())
            .or_insert_with(|| material.clone());
    }
    looks
}

fn adjust(m: &mut Material, v: &Value) {
    let set = |to: &mut f32, name: &str| *to = number_or(v, name, *to);
    set(&mut m.metalness, "metalness");
    set(&mut m.roughness, "roughness");
    set(&mut m.ior, "ior");
    set(&mut m.transmission, "transmission");
    set(&mut m.specular, "specular");
    set(&mut m.subsurface, "subsurface");
    set(&mut m.clearcoat, "clearcoat");
    set(&mut m.clearcoat_roughness, "clearcoat_roughness");
    set(&mut m.sheen, "sheen");
    set(&mut m.sheen_roughness, "sheen_roughness");
    set(&mut m.anisotropy, "anisotropy");
    set(&mut m.anisotropy_rotation, "turn");
    set(&mut m.film_thickness, "film");
    set(&mut m.film_ior, "film_ior");
    set(&mut m.dispersion, "dispersion");
    if let Ok(radius) = vector(v, "radius") {
        m.subsurface_radius = radius;
    }
    if let Ok(color) = vector(v, "sheen_color") {
        m.sheen_color = Rgb(color);
    }
    // glTF takes glass without a thickness for a pane.
    m.thin = flag(v, "thin");
}

fn light_world(stage: &mut Scene, data: &Value, folder: &Path) -> Result<(), BlenderError> {
    let world = data.get("world").filter(|w| !w.is_null());
    let map = match world {
        None => None,
        Some(world) if world.get("file").is_some() => {
            let [width, height] = numbers(world, "size")?.map(|n| n.clamp(1.0, 32768.0) as usize);
            let file = Blob::open(folder, text(world, "file")?)?;
            let light = file.floats(0, width * height * 3)?;
            let light = light
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| Vec3::from_array(*c))
                .collect();
            Some(EnvironmentMap::from_linear(width, height, light))
        }
        Some(world) => {
            let color = vector(world, "color")?;
            (color != Vec3::ZERO).then(|| EnvironmentMap::from_linear(4, 2, vec![color; 8]))
        }
    };
    let is_lit = map.is_some();
    if let Some(map) = map {
        stage.environment = Environment::map(Arc::new(map), 1.0);
    }
    stage.background = if flag(data, "transparent") {
        Background::Transparent
    } else if is_lit {
        Background::Environment { blur: 0.0 }
    } else {
        Background::Color(Rgb::BLACK)
    };
    Ok(())
}

fn camera(v: &Value) -> Result<Camera, BlenderError> {
    let height = number(v, "height")?;
    let lens = if height > 0.0 {
        Camera::orthographic(height)
    } else {
        Camera::perspective(number(v, "fov")?)
    };
    let position = vector(v, "at")?;
    let blur = number(v, "blur")?;
    Ok(Camera {
        position,
        target: position + vector(v, "ahead")?,
        up: vector(v, "up")?,
        shift: Vec2::from_array(numbers(v, "shift")?),
        focus: (blur > 0.0).then_some(Focus {
            distance: number(v, "focus")?,
            blur,
        }),
        ..lens.clip(number(v, "near")?, number(v, "far")?)
    })
}

fn camera_between(a: Camera, b: Camera, t: f32) -> Camera {
    // A cut to another place is not a movement.
    let is_cut =
        a.forward().dot(b.forward()) < 0.9 || a.ortho_height.is_some() != b.ortho_height.is_some();
    if t <= 0.0 || is_cut {
        return a;
    }
    let mix = |a: f32, b: f32| a + (b - a) * t;
    let position = a.position.lerp(b.position, t);
    Camera {
        position,
        target: position + a.forward().lerp(b.forward(), t),
        up: a.up.lerp(b.up, t),
        fov: mix(a.fov, b.fov),
        ortho_height: a.ortho_height.zip(b.ortho_height).map(|(a, b)| mix(a, b)),
        shift: a.shift.lerp(b.shift, t),
        focus: a.focus.zip(b.focus).map(|(a, b)| Focus {
            distance: mix(a.distance, b.distance),
            blur: mix(a.blur, b.blur),
        }),
        ..a
    }
}

fn lamp(v: &Value, count: usize) -> Result<Lamp, BlenderError> {
    let kind = match text(v, "kind")? {
        "SUN" => Kind::Sun,
        "SPOT" => Kind::Spot,
        "AREA" => Kind::Area,
        _ => Kind::Point,
    };
    let frame = |v: &Value| {
        Ok(LampFrame {
            color: vector(v, "color")?,
            power: number(v, "power")?,
            at: vector(v, "at")?,
            down: vector(v, "down")?,
            across: vector(v, "across").unwrap_or(Vec3::X),
            size: number(v, "size")?,
            sides: numbers(v, "sides").map_or(Vec2::ONE, Vec2::from_array),
            round: flag(v, "round"),
            cone: number_or(v, "cone", 0.5),
            blend: number_or(v, "blend", 0.0),
        })
    };
    let frames = each(v, "frames", count)?.iter();
    Ok(Lamp {
        kind,
        frames: frames.map(|v| some(v, frame)).collect::<Result<_, _>>()?,
    })
}

impl LampFrame {
    fn between(&self, b: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            color: self.color.lerp(b.color, t),
            power: mix(self.power, b.power),
            at: self.at.lerp(b.at, t),
            down: self.down.lerp(b.down, t).normalize_or(self.down),
            across: self.across.lerp(b.across, t).normalize_or(self.across),
            size: mix(self.size, b.size),
            sides: self.sides.lerp(b.sides, t),
            cone: mix(self.cone, b.cone),
            blend: mix(self.blend, b.blend),
            round: self.round,
        }
    }
}

fn lamp_node(kind: Kind, l: &LampFrame) -> Node {
    use std::f32::consts::PI;
    // Lamps have watts in Blender. A bulb sends them to all sides.
    let candela = l.power / (4.0 * PI);
    match kind {
        Kind::Sun => Node::light(Light::sun(Rgb(l.color), l.power, -l.down).softness(l.size)),
        Kind::Point => {
            let bulb = Light::point(Rgb(l.color), candela, 0.0).softness(l.size);
            Node::light(bulb).with_position(l.at)
        }
        Kind::Spot => {
            // Blender fades by the cosine and this crate by the angle.
            let inner = l.cone.cos() + (1.0 - l.cone.cos()) * l.blend;
            let penumbra = 1.0 - inner.min(1.0).acos() / l.cone.max(1e-3);
            let spot = Light::spot(Rgb(l.color), candela, l.cone, penumbra);
            Node::light(spot.softness(l.size).pointing(l.down)).with_position(l.at)
        }
        Kind::Area => {
            let half = l.sides * 0.5;
            let (geometry, area) = if l.round {
                let disk = Geometry::circle(1.0, 64).scale(half.x, half.y, 1.0);
                (disk, PI * half.x * half.y)
            } else {
                (Geometry::plane(l.sides.x, l.sides.y), l.sides.x * l.sides.y)
            };
            let light = l.power / (PI * area.max(1e-9));
            let shine = Material::standard(Rgb::BLACK)
                .specular(0.0)
                .emissive(Rgb(l.color), light)
                .side(Side::Front);
            // The plane faces +Z.
            let across = (l.across - l.down * l.across.dot(l.down)).normalize_or(Vec3::X);
            let turn = glam::Mat3::from_cols(across, l.down.cross(across), l.down);
            let mut node = Node::mesh(geometry, shine)
                .with_position(l.at)
                .shadows(false, false);
            node.rotation = glam::Quat::from_mat3(&turn);
            node
        }
    }
}

fn materials_of(
    v: &Value,
    looks: &HashMap<String, Material>,
) -> Result<Vec<Material>, BlenderError> {
    let names = list(v, "materials")?.iter();
    // The gray that Blender gives to a mesh without material.
    let plain = || Material::standard(Rgb::linear(0.8, 0.8, 0.8));
    Ok(names
        .map(|n| {
            looks
                .get(n.as_str().unwrap_or_default())
                .cloned()
                .unwrap_or_else(plain)
        })
        .collect())
}

fn moving(
    v: &Value,
    folder: &Path,
    count: usize,
    looks: &HashMap<String, Material>,
) -> Result<Moving, BlenderError> {
    let file = Blob::open(folder, text(v, "file")?)?;
    let materials = materials_of(v, looks)?;
    let mut shape = None;
    let mut frames = Vec::new();
    for (i, frame) in each(v, "frames", count)?.iter().enumerate() {
        let frame = some(frame, |f| {
            let mut parts = Vec::new();
            let mut bytes = 0;
            if flag(f, "new") {
                shape = Some(i);
            }
            let speed = flag(f, "speed");
            for part in list(f, "parts")? {
                let number = |k: usize| part.get(k).and_then(Value::as_u64).map(|n| n as usize);
                let (Some(material), Some(vertices), Some(indices)) =
                    (number(0), number(1), number(2))
                else {
                    return Err(missing("parts"));
                };
                if material >= materials.len() || vertices.max(indices) > 1 << 30 {
                    return Err(missing("parts"));
                }
                bytes += vertices * if speed { 36 } else { 24 };
                if flag(f, "new") {
                    bytes += vertices * 8 + indices * 4;
                }
                parts.push((material, vertices, indices));
            }
            let at = whole(f, "at")? as u64;
            let shape = shape.ok_or_else(|| missing("new"))?;
            if !file.has(at, bytes) {
                return Err(BlenderError::Format(format!(
                    "{} is too short",
                    file.path.display()
                )));
            }
            Ok(MeshFrame {
                at,
                shape,
                parts,
                speed,
            })
        })?;
        frames.push(frame);
    }
    Ok(Moving {
        file,
        materials,
        frames,
    })
}

impl Moving {
    fn same_shape(&self, a: usize, b: usize) -> bool {
        let shape = |i: usize| self.frames[i].as_ref().map(|f| f.shape);
        shape(a) == shape(b)
    }

    fn read(&self, frame: usize) -> Result<Option<List>, BlenderError> {
        let Some(now) = &self.frames[frame] else {
            return Ok(None);
        };
        let Some(first) = &self.frames[now.shape] else {
            return Ok(None);
        };
        let (mut at, mut from) = (now.at, first.at);
        let mut found = Vec::new();
        for &(material, vertices, indices) in &now.parts {
            let numbers = self.file.floats(at, vertices * 6)?;
            let vectors = |n: &[f32]| -> Vec<Vec3> {
                (n.as_chunks::<3>().0.iter())
                    .map(|p| Vec3::from_array(*p))
                    .collect()
            };
            let (places, normals) = numbers.split_at(vertices * 3);
            let (row, shape) = (
                vertices as u64 * 12,
                vertices as u64 * 8 + indices as u64 * 4,
            );
            let uvs = self.file.floats(from + row * 2, vertices * 2)?;
            let bytes = self
                .file
                .read(from + row * 2 + vertices as u64 * 8, indices * 4)?;
            at += row * 2 + if frame == now.shape { shape } else { 0 };
            let speed = if now.speed {
                at += row;
                vectors(&self.file.floats(at - row, vertices * 3)?)
            } else {
                Vec::new()
            };
            from += row * if first.speed { 3 } else { 2 } + shape;
            let geometry = Geometry::new(
                vectors(places),
                vectors(normals),
                (uvs.as_chunks::<2>().0.iter())
                    .map(|p| Vec2::from_array(*p))
                    .collect(),
                (bytes.as_chunks::<4>().0.iter())
                    .map(|b| u32::from_le_bytes(*b))
                    .collect(),
            );
            found.push(Part {
                material,
                geometry: Arc::new(geometry),
                speed,
            });
        }
        Ok(Some(found))
    }
}

/// The same triangles between two moments.
fn between(a: &Geometry, b: &Geometry, t: f32) -> Geometry {
    let mix = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| a.lerp(*b, t)).collect();
    Geometry::new(
        mix(&a.positions, &b.positions),
        mix(&a.normals, &b.normals),
        a.uvs.clone(),
        a.indices.clone(),
    )
}

/// A mesh a part of a frame later or earlier.
fn moved(a: &Geometry, speed: &[Vec3], t: f32) -> Geometry {
    let places = a.positions.iter().zip(speed).map(|(p, v)| *p + *v * t);
    Geometry::new(
        places.collect(),
        a.normals.clone(),
        a.uvs.clone(),
        a.indices.clone(),
    )
}

fn strands_between(a: &[Strand], b: &[Strand], t: f32) -> Vec<Strand> {
    let mix = |(a, b): (&Strand, &Strand)| Strand {
        points: a
            .points
            .iter()
            .zip(&b.points)
            .map(|(a, b)| a.lerp(*b, t))
            .collect(),
        ..*a
    };
    a.iter().zip(b).map(mix).collect()
}

fn hairs(v: &Value, folder: &Path, count: usize) -> Result<Hairs, BlenderError> {
    let file = Blob::open(folder, text(v, "file")?)?;
    let mut shape = None;
    let mut frames = Vec::new();
    for (i, frame) in each(v, "frames", count)?.iter().enumerate() {
        frames.push(some(frame, |f| {
            let is_first = flag(f, "new");
            if is_first {
                shape = Some(i);
            }
            let (hairs, points) = (whole(f, "hairs")?, whole(f, "points")?);
            let at = whole(f, "at")? as u64;
            // A still frame points to the place of an earlier one, which may have the shape too.
            let bytes =
                hairs.min(1 << 30) * if is_first { 12 } else { 0 } + points.min(1 << 32) * 12;
            if !file.has(at, bytes) {
                return Err(BlenderError::Format(format!(
                    "{} is too short",
                    file.path.display()
                )));
            }
            Ok(HairFrame {
                at,
                shape: shape.ok_or_else(|| missing("new"))?,
                is_first,
                hairs,
                points,
            })
        })?);
    }
    // Frames that stand still have the place of the frame that was written.
    for i in 1..frames.len() {
        let (before, after) = frames.split_at_mut(i);
        if let (Some(Some(a)), Some(b)) = (before.last(), &mut after[0])
            && a.at == b.at
        {
            b.is_first = a.is_first;
        }
    }
    Ok(Hairs {
        file,
        frames,
        material: Material::hair(Rgb(vector(v, "color")?), number(v, "roughness")?),
        vary: number_or(v, "vary", 0.0),
        recent: Mutex::default(),
    })
}

impl Hairs {
    fn at(&self, frame: usize) -> Result<Option<Arc<Vec<Strand>>>, BlenderError> {
        let Some(now) = &self.frames[frame] else {
            return Ok(None);
        };
        let lock = || self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, hairs)) = &*lock()
            && self.frames[*at].as_ref().is_some_and(|f| f.at == now.at)
        {
            return Ok(Some(hairs.clone()));
        }
        let Some(first) = &self.frames[now.shape] else {
            return Ok(None);
        };
        let shape = self.file.read(first.at, now.hairs * 12)?;
        let (counts, radii) = shape.split_at(now.hairs * 4);
        let head = if now.is_first {
            now.hairs as u64 * 12
        } else {
            0
        };
        let points = self.file.floats(now.at + head, now.points * 3)?;
        let mut points = points
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Vec3::from_array(*p));
        let hairs = (counts.as_chunks::<4>().0.iter())
            .zip(radii.as_chunks::<8>().0)
            .map(|(n, r)| {
                let radius = |k: usize| f32::from_le_bytes([r[k], r[k + 1], r[k + 2], r[k + 3]]);
                Strand {
                    points: points
                        .by_ref()
                        .take(u32::from_le_bytes(*n) as usize)
                        .collect(),
                    root: radius(0),
                    tip: radius(4),
                }
            })
            .collect();
        let hairs = Arc::new(hairs);
        *lock() = Some((frame, Arc::clone(&hairs)));
        Ok(Some(hairs))
    }

    fn mesh(&self, hairs: &[Strand]) -> Geometry {
        if self.vary <= 0.0 {
            return Geometry::strands(hairs);
        }
        let colors = (0..hairs.len() as u32).map(|i| {
            let random = (crate::trace::hash(i ^ 0x51ed_270b) >> 8) as f32 / 16_777_216.0;
            [Vec3::splat(1.0 + self.vary * (2.0 * random - 1.0)); 2]
        });
        Geometry::strands_with(hairs, colors)
    }
}

fn plume(v: &Value, folder: &Path, count: usize) -> Result<Plume, BlenderError> {
    let file = Blob::open(folder, text(v, "file")?)?;
    let frame = |f: &Value| {
        let size = numbers::<3>(f, "size")?.map(|n| n.clamp(1.0, 4096.0) as usize);
        let at = whole(f, "at")? as u64;
        if !file.has(at, size.iter().product::<usize>() * 4) {
            return Err(BlenderError::Format(format!(
                "{} is too short",
                file.path.display()
            )));
        }
        Ok(Cloud {
            at,
            size,
            place: Mat4::from_cols_array(&numbers(f, "place")?),
            hot: number_or(f, "hot", 1.0),
        })
    };
    let frames = (each(v, "frames", count)?.iter())
        .map(|f| some(f, frame))
        .collect::<Result<_, _>>()?;
    let look = Smoke::new([1; 3], Vec3::ZERO, Vec3::ONE, |_| 0.0)
        .density(number(v, "density")?)
        .color(Rgb(vector(v, "color")?))
        .forward(number(v, "forward")?);
    Ok(Plume {
        file,
        frames,
        look,
        kelvin: number(v, "kelvin")?,
        fire: number(v, "heat")?,
    })
}

impl Plume {
    fn at(&self, frame: usize) -> Result<Option<Smoke>, BlenderError> {
        let Some(&Cloud {
            at,
            size,
            place,
            hot,
        }) = self.frames[frame].as_ref()
        else {
            return Ok(None);
        };
        let bytes = self.file.read(at, size.iter().product::<usize>() * 4)?;
        let half = |b: &[u8]| {
            let x = half::f16::from_le_bytes([b[0], b[1]]);
            if x.is_finite() {
                x.max(half::f16::ZERO)
            } else {
                half::f16::ZERO
            }
        };
        let cells = (bytes.as_chunks::<4>().0.iter())
            .map(|b| [half(&b[..2]), half(&b[2..]).min(half::f16::ONE)])
            .collect();
        let smoke = Smoke {
            grid: Arc::new(Grid::new(size, cells)),
            transform: place,
            ..self.look.clone()
        };
        if self.fire <= 0.0 || hot <= 0.0 {
            return Ok(Some(smoke));
        }
        // The light of a black body, with the units of the Principled Volume.
        let kelvin = self.kelvin * hot;
        let light = 5.670_374e-14 / std::f32::consts::PI * kelvin.powi(4) * self.fire;
        Ok(Some(smoke.burning(kelvin, light)))
    }
}

fn copies(
    v: &Value,
    folder: &Path,
    count: usize,
    looks: &HashMap<String, Material>,
) -> Result<Copies, BlenderError> {
    let mesh = moving(v, folder, 1, looks)?;
    let file = Blob::open(folder, text(v, "places")?)?;
    let frame = |f: &Value| {
        let number = |k: usize| f.get(k).and_then(Value::as_u64);
        match (number(0), number(1)) {
            (Some(at), Some(n)) if n < 1 << 26 && file.has(at, n as usize * 48) => {
                Ok((at, n as usize))
            }
            _ => Err(missing("count")),
        }
    };
    let frames = (each(v, "count", count)?.iter().map(frame)).collect::<Result<_, _>>()?;
    let parts = (mesh.read(0)?.unwrap_or_default().into_iter())
        .map(|part| (mesh.materials[part.material].clone(), part.geometry))
        .collect();
    Ok(Copies {
        parts,
        file,
        frames,
    })
}
