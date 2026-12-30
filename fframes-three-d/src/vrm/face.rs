//! The expressions of VRM characters and where they look.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Quat, Vec2, Vec3};
use gltf::json::Value;

use super::{Shared, index, list, meshes, number, rotation, vector};
use crate::geometry::{Geometry, MorphTarget};
use crate::{Material, Model, ModelInstance, Mouth, NodeId, Rgb, Scene, Texture};

/// A part of an expression: the index of a morph target and how much of it.
type Part = (usize, f32);

/// The look of a face in one frame, for [`Model::express`]: moods, the mouth, the eyelids and where
/// the eyes look.
///
/// ```rust,ignore
/// let look = Expression::new()
///     .with("happy", 0.4)
///     .with("blink", blink(time, 1))
///     .mouth(&lips.at(time))
///     .look_at(camera.position);
/// self.girl.express(&mut scene, &girl, &look);
/// ```
#[derive(Debug, Clone, Default)]
pub struct Expression {
    weights: Vec<(String, f32)>,
    target: Option<Vec3>,
    /// Where the eyes look without a target: degrees to the left of the character, and down.
    pub(super) angles: Option<Vec2>,
}

impl Expression {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an expression of the character, `0..1`. The names of VRM 1.0 work for all characters:
    /// `happy`, `angry`, `sad`, `relaxed`, `surprised`, `blink`, `blinkLeft`, `blinkRight`, `aa`,
    /// `ih`, `ou`, `ee`, `oh`. A character can have others.
    pub fn with(mut self, name: &str, weight: f32) -> Self {
        self.weights.push((name.to_owned(), weight));
        self
    }

    /// Adds a speaking mouth, see [`LipSync`](crate::LipSync).
    pub fn mouth(mut self, mouth: &Mouth) -> Self {
        let Mouth { open, .. } = *mouth;
        let vowels = [mouth.a, mouth.i, mouth.u, mouth.e, mouth.o];
        for (name, weight) in MOUTH.into_iter().zip(vowels) {
            self = self.with(name, weight * open);
        }
        self
    }

    /// Lets the eyes look at a place in the scene, as far as the character can turn them.
    pub fn look_at(mut self, target: Vec3) -> Self {
        self.target = Some(target);
        self
    }
}

const MOUTH: [&str; 5] = ["aa", "ih", "ou", "ee", "oh"];
const BLINK: [&str; 3] = ["blink", "blinkLeft", "blinkRight"];
const GAZE: [&str; 4] = ["lookUp", "lookDown", "lookLeft", "lookRight"];

/// What an expression does to the mouth, the eyelids and the eyes when it is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Override {
    #[default]
    None,
    Block,
    Blend,
}

/// A color of a material.
#[derive(Debug, Clone, Copy)]
enum Tint {
    Color,
    Emission,
    Shade,
    Matcap,
    Rim,
    Outline,
}

/// An expression of a character.
#[derive(Debug, Clone)]
pub(super) struct Look {
    name: String,
    /// It is there or not, with nothing between.
    is_binary: bool,
    /// Of the mouth, the eyelids and the eyes.
    overrides: [Override; 3],
    /// The meshes that have a shape with its name.
    shaped: Vec<NodeId>,
    tints: Vec<(NodeId, Tint, Vec3, f32)>,
    /// The scale and the offset of the textures of a mesh.
    places: Vec<(NodeId, Vec2, Vec2)>,
}

impl Look {
    /// Its place in `overrides`, for the expressions that others can hold back.
    fn kind(&self) -> Option<usize> {
        [&MOUTH[..], &BLINK[..], &GAZE[..]]
            .iter()
            .position(|names| names.contains(&self.name.as_str()))
    }
}

/// The expressions of a file. Each one that moves a mesh becomes a morph target with the name of
/// VRM 1.0, `aa`, `blink` or `happy`, whatever the names of the morph targets are.
pub(super) fn expressions(
    gltf: &gltf::Document,
    node_ids: &HashMap<usize, NodeId>,
    materials: &HashMap<NodeId, usize>,
    scene: &mut Scene,
) -> Vec<Look> {
    let mut looks = Vec::new();
    for (name, value) in new_expressions(gltf) {
        let mut nodes: HashMap<usize, Vec<Part>> = HashMap::new();
        for (node, part) in value.parts {
            nodes.entry(node).or_default().push(part);
        }
        let mut shaped = Vec::new();
        for (node, parts) in nodes {
            let Some(&id) = node_ids.get(&node) else {
                continue;
            };
            for mesh in meshes(scene, id) {
                let geometry = scene[mesh].mesh_mut().map(|m| &mut m.geometry);
                if let Some(geometry) = geometry.and_then(Arc::get_mut)
                    && add_shape(geometry, &name, &parts)
                {
                    shaped.push(mesh);
                }
            }
        }
        shaped.sort_by_key(|id| id.index());
        let having = |material: usize| {
            let mut nodes: Vec<NodeId> = (materials.iter())
                .filter(|(_, m)| **m == material)
                .map(|(id, _)| *id)
                .collect();
            nodes.sort_by_key(|id| id.index());
            nodes
        };
        let each = |material, tint, color, alpha| {
            (having(material).into_iter()).map(move |id| (id, tint, color, alpha))
        };
        looks.push(Look {
            name,
            is_binary: value.is_binary,
            overrides: value.overrides,
            shaped,
            tints: (value.tints.into_iter())
                .flat_map(|(material, tint, color, alpha)| each(material, tint, color, alpha))
                .collect(),
            places: (value.places.into_iter())
                .flat_map(|(material, scale, offset)| {
                    (having(material).into_iter()).map(move |id| (id, scale, offset))
                })
                .collect(),
        });
    }
    looks
}

/// Adds the sum of morph targets as a new one. A shape with this name stays as it is. Returns
/// whether there is such a shape now.
fn add_shape(geometry: &mut Geometry, name: &str, parts: &[Part]) -> bool {
    let shapes = &geometry.morph_targets;
    let taken = |s: &MorphTarget| {
        let own = s.name.as_deref();
        own.is_some_and(|n| n.eq_ignore_ascii_case(name))
    };
    if shapes.iter().any(taken) {
        return true;
    }
    let parts: Vec<(&MorphTarget, f32)> = (parts.iter())
        .filter_map(|&(index, weight)| Some((shapes.get(index)?, weight)))
        .collect();
    if parts.is_empty() {
        return false;
    }
    let sum = |values: fn(&MorphTarget) -> &Vec<Vec3>| {
        let mut sum = Vec::new();
        for (shape, weight) in &parts {
            let values = values(shape);
            sum.resize(values.len().max(sum.len()), Vec3::ZERO);
            for (sum, value) in sum.iter_mut().zip(values) {
                *sum += *value * *weight;
            }
        }
        sum
    };
    let shape = MorphTarget {
        name: Some(name.to_owned()),
        positions: sum(|s| &s.positions),
        normals: sum(|s| &s.normals),
    };
    geometry.morph_targets.push(shape);
    true
}

/// An expression with the indices of the file.
#[derive(Default)]
struct Raw {
    is_binary: bool,
    overrides: [Override; 3],
    /// By glTF node.
    parts: Vec<(usize, Part)>,
    /// By glTF material.
    tints: Vec<(usize, Tint, Vec3, f32)>,
    places: Vec<(usize, Vec2, Vec2)>,
}

fn new_expressions(gltf: &gltf::Document) -> Vec<(String, Raw)> {
    let flag = |v: &Value, key: &str| v.get(key).and_then(Value::as_bool).unwrap_or(false);
    let pair = |v: Option<&Value>, or: f32| vector(v, Vec3::splat(or)).truncate();
    if let Some(new) = gltf.extension_value("VRMC_vrm") {
        let all = new.get("expressions");
        let groups = ["preset", "custom"].map(|k| all.and_then(|a| a.get(k)?.as_object()));
        return (groups.into_iter().flatten().flatten())
            .map(|(name, e)| {
                let over = |key| match e.get(key).and_then(Value::as_str) {
                    Some("block") => Override::Block,
                    Some("blend") => Override::Blend,
                    _ => Override::None,
                };
                let raw = Raw {
                    is_binary: flag(e, "isBinary"),
                    overrides: ["overrideMouth", "overrideBlink", "overrideLookAt"].map(over),
                    parts: list(e.get("morphTargetBinds"))
                        .filter_map(|b| {
                            let part = (index(b, "index")?, number(b, "weight", 1.0));
                            Some((index(b, "node")?, part))
                        })
                        .collect(),
                    tints: list(e.get("materialColorBinds"))
                        .filter_map(|b| {
                            let tint = match b.get("type")?.as_str()? {
                                "color" => Tint::Color,
                                "emissionColor" => Tint::Emission,
                                "shadeColor" => Tint::Shade,
                                "matcapColor" => Tint::Matcap,
                                "rimColor" => Tint::Rim,
                                "outlineColor" => Tint::Outline,
                                _ => return None,
                            };
                            let target = b.get("targetValue")?;
                            let alpha = target.get(3).and_then(Value::as_f64).unwrap_or(1.0);
                            let color = vector(Some(target), Vec3::ONE);
                            Some((index(b, "material")?, tint, color, alpha as f32))
                        })
                        .collect(),
                    places: list(e.get("textureTransformBinds"))
                        .filter_map(|b| {
                            let scale = pair(b.get("scale"), 1.0);
                            Some((index(b, "material")?, scale, pair(b.get("offset"), 0.0)))
                        })
                        .collect(),
                };
                (name.clone(), raw)
            })
            .collect();
    }
    let old = gltf.extension_value("VRM");
    let groups = old.and_then(|v| v.get("blendShapeMaster")?.get("blendShapeGroups"));
    list(groups)
        .map(|group| {
            let text = |key| group.get(key).and_then(Value::as_str).unwrap_or_default();
            let mut raw = Raw {
                is_binary: flag(group, "isBinary"),
                ..Raw::default()
            };
            for bind in list(group.get("binds")) {
                // VRM 0.x counts meshes, and the weights go up to 100.
                if let (Some(mesh), Some(shape)) = (index(bind, "mesh"), index(bind, "index")) {
                    let part = (shape, number(bind, "weight", 100.0) * 0.01);
                    let nodes = gltf.nodes();
                    let with = nodes.filter(|n| n.mesh().is_some_and(|m| m.index() == mesh));
                    raw.parts.extend(with.map(|n| (n.index(), part)));
                }
            }
            for bind in list(group.get("materialValues")) {
                old_material_bind(gltf, bind, &mut raw);
            }
            let name = new_name(text("presetName")).unwrap_or_else(|| text("name"));
            (name.to_owned(), raw)
        })
        .collect()
}

/// VRM 0.x finds materials by name and names their values as the shader does. Colors are sRGB.
fn old_material_bind(gltf: &gltf::Document, bind: &Value, raw: &mut Raw) -> Option<()> {
    let name = bind.get("materialName")?.as_str()?;
    let property = bind.get("propertyName")?.as_str()?;
    let target = bind.get("targetValue")?;
    let at = |i: usize, or: f32| {
        target
            .get(i)
            .and_then(Value::as_f64)
            .map_or(or, |v| v as f32)
    };
    let named = (gltf.materials()).filter(|m| m.name() == Some(name));
    let materials: Vec<usize> = named.filter_map(|m| m.index()).collect();
    let tint = match property {
        "_MainTex_ST" => {
            let scale = Vec2::new(at(0, 1.0), at(1, 1.0));
            // V goes up there.
            let offset = Vec2::new(at(2, 0.0), 1.0 - at(3, 0.0) - scale.y);
            raw.places
                .extend(materials.into_iter().map(|m| (m, scale, offset)));
            return Some(());
        }
        "_Color" => Tint::Color,
        "_EmissionColor" => Tint::Emission,
        "_ShadeColor" => Tint::Shade,
        "_RimColor" => Tint::Rim,
        "_OutlineColor" => Tint::Outline,
        _ => return None,
    };
    let color = Vec3::new(at(0, 1.0), at(1, 1.0), at(2, 1.0)).map(crate::color::srgb_to_linear);
    (raw.tints).extend(materials.into_iter().map(|m| (m, tint, color, at(3, 1.0))));
    Some(())
}

/// The name of VRM 1.0 for a preset of VRM 0.x.
fn new_name(preset: &str) -> Option<&'static str> {
    const NAMES: [(&str, &str); 17] = [
        ("neutral", "neutral"),
        ("a", "aa"),
        ("i", "ih"),
        ("u", "ou"),
        ("e", "ee"),
        ("o", "oh"),
        ("blink", "blink"),
        ("blink_l", "blinkLeft"),
        ("blink_r", "blinkRight"),
        ("joy", "happy"),
        ("angry", "angry"),
        ("sorrow", "sad"),
        ("fun", "relaxed"),
        ("lookup", "lookUp"),
        ("lookdown", "lookDown"),
        ("lookleft", "lookLeft"),
        ("lookright", "lookRight"),
    ];
    let found = (NAMES.iter()).find(|(old, _)| old.eq_ignore_ascii_case(preset));
    found.map(|(_, new)| *new)
}

/// How far a part of the view turns the eyes: up to `most` degrees, which gives `scale`.
#[derive(Debug, Clone, Copy)]
struct Reach {
    most: f32,
    scale: f32,
}

impl Reach {
    fn of(self, degrees: f32) -> f32 {
        let most = self.most.max(0.001);
        degrees.abs().min(most) / most * self.scale
    }
}

/// How the eyes of a character look at something.
#[derive(Debug, Clone)]
pub(super) struct Gaze {
    /// With expressions instead of bones.
    by_expression: bool,
    /// The place between the eyes, from the head bone.
    offset: Vec3,
    inner: Reach,
    outer: Reach,
    down: Reach,
    up: Reach,
}

impl Gaze {
    pub fn load(new: Option<&Value>, old: Option<&Value>) -> Option<Self> {
        let (value, by_expression, old) = match (new, old) {
            (Some(new), _) => {
                let v = new.get("lookAt")?;
                let kind = v.get("type").and_then(Value::as_str);
                (v, kind == Some("expression"), false)
            }
            (_, Some(old)) => {
                let v = old.get("firstPerson")?;
                let kind = v.get("lookAtTypeName").and_then(Value::as_str);
                (v, kind == Some("BlendShape"), true)
            }
            _ => return None,
        };
        let most = if by_expression { 1.0 } else { 10.0 };
        let reach = |new: &str, before: &str| {
            let keys = if old {
                (before, "xRange", "yRange")
            } else {
                (new, "inputMaxValue", "outputScale")
            };
            let v = value.get(keys.0).unwrap_or(&Value::Null);
            Reach {
                most: number(v, keys.1, 90.0),
                scale: number(v, keys.2, most),
            }
        };
        let usual = Vec3::new(0.0, 0.06, 0.0);
        let mut offset = vector(
            value.get(if old {
                "firstPersonBoneOffset"
            } else {
                "offsetFromHeadBone"
            }),
            usual,
        );
        if old {
            offset.z = -offset.z;
        }
        Some(Self {
            by_expression,
            offset,
            inner: reach("rangeMapHorizontalInner", "lookAtHorizontalInner"),
            outer: reach("rangeMapHorizontalOuter", "lookAtHorizontalOuter"),
            down: reach("rangeMapVerticalDown", "lookAtVerticalDown"),
            up: reach("rangeMapVerticalUp", "lookAtVerticalUp"),
        })
    }
}

impl Model {
    /// Shows a face, see [`Expression`]. Call it after the pose of the head. A mood can hold back
    /// the mouth and the eyelids as its character asks, so that they do not close twice. In a
    /// model that is not a VRM character it moves the shapes with these names, and the mouth.
    pub fn express(&self, scene: &mut Scene, instance: &ModelInstance, look: &Expression) {
        let Some(character) = self.character.as_deref() else {
            return self.express_plainly(scene, instance, look);
        };
        let find = |name: &str| {
            let mut all = character.expressions.iter();
            all.position(|e| e.name.eq_ignore_ascii_case(name))
        };
        let mut weights = vec![0.0f32; character.expressions.len()];
        for (name, weight) in &look.weights {
            if let Some(i) = find(name) {
                weights[i] += weight;
            }
        }
        let output = |weights: &[f32], i: usize| {
            let weight = weights[i].clamp(0.0, 1.0);
            if character.expressions[i].is_binary {
                f32::from(weight > 0.5)
            } else {
                weight
            }
        };
        // How much of the mouth, the eyelids and the eyes the moods leave.
        let mut left = [1.0f32; 3];
        for (i, e) in character.expressions.iter().enumerate() {
            let weight = output(&weights, i);
            for (kind, left) in left.iter_mut().enumerate() {
                if weight > 0.0 && e.kind() != Some(kind) {
                    *left -= match e.overrides[kind] {
                        Override::None => 0.0,
                        Override::Block => 1.0,
                        Override::Blend => weight,
                    };
                }
            }
        }
        let left = left.map(|x| x.max(0.0));

        if let Some(gaze) = &character.gaze
            && let Some(turn) = (look.target)
                .and_then(|target| self.gaze(scene, instance, gaze, target))
                .or(look.angles)
        {
            let [yaw, pitch] = turn.to_array();
            if gaze.by_expression {
                let sides = [
                    ("lookLeft", gaze.outer.of(yaw), yaw > 0.0),
                    ("lookRight", gaze.outer.of(yaw), yaw < 0.0),
                    ("lookDown", gaze.down.of(pitch), pitch > 0.0),
                    ("lookUp", gaze.up.of(pitch), pitch < 0.0),
                ];
                for (name, weight, on) in sides {
                    if let Some(i) = find(name).filter(|_| on) {
                        weights[i] += weight;
                    }
                }
            } else {
                let tilt = if pitch > 0.0 {
                    gaze.down.of(pitch)
                } else {
                    -gaze.up.of(pitch)
                };
                for (eye, left_eye) in [("leftEye", true), ("rightEye", false)] {
                    let reach = if (yaw > 0.0) == left_eye {
                        gaze.outer
                    } else {
                        gaze.inner
                    };
                    let turn = Vec2::new(reach.of(yaw) * yaw.signum(), tilt) * left[2];
                    let turn = Quat::from_rotation_y(turn.x.to_radians())
                        * Quat::from_rotation_x(turn.y.to_radians());
                    self.turn(scene, instance, eye, turn);
                }
            }
        }

        let mut bases: HashMap<NodeId, Material> = HashMap::new();
        for (i, e) in character.expressions.iter().enumerate() {
            let mut weight = output(&weights, i);
            if let Some(left) = e.kind().map(|kind| left[kind]).filter(|l| *l < 1.0) {
                // Something between is no value of a binary expression.
                weight *= if e.is_binary { 0.0 } else { left };
            }
            let named = look
                .weights
                .iter()
                .any(|(n, _)| e.name.eq_ignore_ascii_case(n));
            if weight == 0.0 && !named {
                continue;
            }
            for id in &e.shaped {
                scene.set_shape(instance.node(*id), &e.name, weight);
            }
            if weight == 0.0 {
                continue;
            }
            for (id, tint, color, alpha) in &e.tints {
                let id = instance.node(*id);
                let Some(material) = scene[id].material_mut() else {
                    continue;
                };
                let base = bases.entry(id).or_insert_with(|| material.clone());
                tint.add(material, base, *color, *alpha, weight);
            }
            for (id, scale, offset) in &e.places {
                let id = instance.node(*id);
                let Some(material) = scene[id].material_mut() else {
                    continue;
                };
                let base = bases.entry(id).or_insert_with(|| material.clone());
                for (map, base) in textures(material).into_iter().zip(textures(base)) {
                    if let (Some(map), Some(base)) = (map, base) {
                        let mut moved = Texture::clone(map);
                        moved.repeat += (*scale - base.repeat) * weight;
                        moved.offset += (*offset - base.offset) * weight;
                        *map = Arc::new(moved);
                    }
                }
            }
        }
    }

    /// The direction to `target` from between the eyes in degrees: to the left of the character,
    /// and down.
    fn gaze(
        &self,
        scene: &Scene,
        instance: &ModelInstance,
        gaze: &Gaze,
        target: Vec3,
    ) -> Option<Vec2> {
        let character = self.character.as_deref()?;
        let head = *character.bones.get("head")?;
        let world = scene.world_matrix(instance.node(head));
        let turned = rotation(&world) * character.rest(head).inverse() * character.axes();
        let to = turned.inverse() * (target - world.transform_point3(gaze.offset));
        let yaw = to.x.atan2(to.z);
        let pitch = (-to.y).atan2(to.x.hypot(to.z));
        Some(Vec2::new(yaw.to_degrees(), pitch.to_degrees()))
    }

    fn express_plainly(&self, scene: &mut Scene, instance: &ModelInstance, look: &Expression) {
        let mut vowels = [0.0f32; 5];
        let shaped: Vec<NodeId> = (self.scene.nodes())
            .filter(|(_, n)| (n.as_mesh()).is_some_and(|m| !m.geometry.morph_targets.is_empty()))
            .map(|(id, _)| instance.node(id))
            .collect();
        for (name, weight) in &look.weights {
            if let Some(i) = MOUTH.iter().position(|m| m == name) {
                vowels[i] += weight;
            } else {
                for id in &shaped {
                    scene.set_shape(*id, name, *weight);
                }
            }
        }
        let open = vowels.iter().sum::<f32>();
        if look
            .weights
            .iter()
            .any(|(n, _)| MOUTH.contains(&n.as_str()))
        {
            let [a, i, u, e, o] = vowels.map(|v| v / open.max(1e-6));
            let mouth = Mouth {
                open,
                a,
                i,
                u,
                e,
                o,
            };
            for id in shaped {
                mouth.apply(scene, id);
            }
        }
    }
}

impl Tint {
    /// Moves a color of `material` by a part of the way from `base` to `target`.
    fn add(self, material: &mut Material, base: &Material, target: Vec3, alpha: f32, part: f32) {
        let mix = |to: Option<&mut Rgb>, from: Option<Rgb>| {
            if let (Some(to), Some(from)) = (to, from) {
                to.0 += (target - from.0) * part;
            }
        };
        let (toon, before) = (material.toon.as_mut(), base.toon.as_ref());
        match self {
            Self::Color => {
                material.color.0 += (target - base.color.0) * part;
                if base.is_blended() {
                    material.opacity += (alpha - base.opacity) * part;
                }
            }
            Self::Emission => {
                let scale = base.emissive_intensity.max(1e-6);
                material.emissive.0 += (target / scale - base.emissive.0) * part;
            }
            Self::Shade => mix(toon.map(|t| &mut t.shade), before.map(|t| t.shade)),
            Self::Matcap => mix(
                toon.map(|t| &mut t.matcap_color),
                before.map(|t| t.matcap_color),
            ),
            Self::Rim => mix(toon.map(|t| &mut t.rim), before.map(|t| t.rim)),
            Self::Outline => mix(
                toon.and_then(|t| Some(&mut t.outline.as_mut()?.color)),
                before.and_then(|t| Some(t.outline.as_ref()?.color)),
            ),
        }
    }
}

/// The textures of a material that lie on its surface.
fn textures(material: &mut Material) -> Vec<&mut Shared<Texture>> {
    let mut all = vec![
        &mut material.map,
        &mut material.emissive_map,
        &mut material.metal_rough_map,
        &mut material.normal_map,
        &mut material.ao_map,
    ];
    if let Some(toon) = &mut material.toon {
        all.extend([
            &mut toon.shade_map,
            &mut toon.shift_map,
            &mut toon.rim_map,
            &mut toon.motion_map,
        ]);
        if let Some(outline) = &mut toon.outline {
            all.push(&mut outline.width_map);
        }
    }
    all
}
