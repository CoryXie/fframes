//! What VRM characters (`VRoid` Studio and others) add to glTF, versions 0.x and 1.0: bones and
//! expressions with common names, eyes that look at something, bones that follow others, hair that
//! swings, motions that fit all of them, and the light of drawings.

mod constraints;
mod face;
mod motion;
mod swing;
mod toon;

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use gltf::json::Value;

use crate::{Model, ModelInstance, NodeId, Scene};
pub(crate) use constraints::Constraint;
pub use face::Expression;
pub use motion::Motion;
pub use swing::Swing;
pub(crate) use toon::modernize;

/// The VRM part of a model.
#[derive(Debug, Clone)]
pub(crate) struct Character {
    /// The direction that it looks to at rest: +Z, and -Z in VRM 0.x.
    front: Vec3,
    /// The bones by their names in VRM 1.0.
    bones: HashMap<String, NodeId>,
    constraints: Vec<Constraint>,
    expressions: Vec<face::Look>,
    gaze: Option<face::Gaze>,
    joints: Vec<swing::Joint>,
    /// What a `.vrma` file moves besides the bones.
    script: Option<motion::Script>,
    about: Value,
    /// The world matrices of the nodes at rest.
    rest: Vec<Mat4>,
}

impl Character {
    /// The character of a file, `None` for other models. `materials` holds the glTF material of
    /// each mesh node.
    pub fn load(
        gltf: &gltf::Document,
        node_ids: &HashMap<usize, NodeId>,
        materials: &HashMap<NodeId, usize>,
        scene: &mut Scene,
    ) -> Option<Self> {
        let new = gltf.extension_value("VRMC_vrm");
        let old = gltf.extension_value("VRM").filter(|_| new.is_none());
        let constraints = constraints::constraints(gltf, node_ids, scene);
        let springs = gltf.extension_value("VRMC_springBone");
        let motion = gltf.extension_value("VRMC_vrm_animation");
        if new.or(old).or(springs).or(motion).is_none() && constraints.is_empty() {
            return None;
        }
        let expressions = face::expressions(gltf, node_ids, materials, scene);
        let bones = match (new.or(motion), old) {
            (Some(new), _) => (new.get("humanoid"))
                .and_then(|h| h.get("humanBones")?.as_object())
                .into_iter()
                .flatten()
                .filter_map(|(name, bone)| {
                    let node = index(bone, "node")?;
                    Some((name.clone(), *node_ids.get(&node)?))
                })
                .collect(),
            (_, Some(old)) => list(old.get("humanoid").and_then(|h| h.get("humanBones")))
                .filter_map(|bone| {
                    let name = bone.get("bone")?.as_str()?;
                    Some((new_bone(name), *node_ids.get(&index(bone, "node")?)?))
                })
                .collect(),
            _ => HashMap::new(),
        };
        let meta = new.or(old).and_then(|v| v.get("meta"));
        Some(Self {
            front: if old.is_some() { Vec3::NEG_Z } else { Vec3::Z },
            bones,
            constraints,
            expressions,
            gaze: face::Gaze::load(new, old),
            joints: swing::joints(gltf, node_ids, scene),
            script: motion.map(|m| motion::Script::load(m, node_ids)),
            about: meta.cloned().unwrap_or(Value::Null),
            rest: scene.world_matrices(),
        })
    }

    /// The rotation of a node at rest, in the space of the model.
    fn rest(&self, node: NodeId) -> Quat {
        rotation(&self.rest[node.index()])
    }

    /// From the axes in which a character looks to +Z to those of the file.
    fn axes(&self) -> Quat {
        if self.front.z < 0.0 {
            Quat::from_rotation_y(std::f32::consts::PI)
        } else {
            Quat::IDENTITY
        }
    }
}

impl Model {
    /// A bone of a VRM character by its name in VRM 1.0, which is the same for all characters:
    /// `hips`, `spine`, `chest`, `neck`, `head`, `leftUpperArm`, `leftLowerArm`, `leftHand`,
    /// `leftUpperLeg`, `leftLowerLeg`, `leftFoot`, `leftIndexProximal`, `leftEye` ...
    pub fn bone(&self, instance: &ModelInstance, name: &str) -> Option<NodeId> {
        let character = self.character.as_deref()?;
        character.bones.get(name).map(|id| instance.node(*id))
    }

    /// Turns a bone of a VRM character from its rest, see [`Model::bone`]. All characters stand
    /// with their arms out to the sides at rest, and `turn` has the same axes for all of them and
    /// for all bones: X is to the left of the character, Y is up, and Z is to the front. So
    /// `Quat::from_rotation_z(-1.2)` puts a left arm down. Returns whether there is such a bone.
    pub fn turn(
        &self,
        scene: &mut Scene,
        instance: &ModelInstance,
        bone: &str,
        turn: Quat,
    ) -> bool {
        let Some(character) = self.character.as_deref() else {
            return false;
        };
        let Some(&id) = character.bones.get(bone) else {
            return false;
        };
        let axes = character.axes();
        let turn = axes * turn * axes.inverse();
        let parent = (self.scene[id].parent()).map_or(Quat::IDENTITY, |p| character.rest(p));
        let node = instance.node(id);
        scene[node].rotation = (parent.inverse() * turn * character.rest(id)).normalize();
        true
    }

    /// Turns a bone from its rest in the axes of [`Model::turn`], but whatever the bones above it do.
    /// Those have to have their pose already.
    pub(crate) fn aim(
        &self,
        scene: &mut Scene,
        instance: &ModelInstance,
        bone: &str,
        turn: Quat,
    ) -> bool {
        let Some(character) = self.character.as_deref() else {
            return false;
        };
        let Some(&id) = character.bones.get(bone) else {
            return false;
        };
        let axes = character.axes();
        let turn = axes * turn * axes.inverse() * character.rest(id);
        let node = instance.node(id);
        let root = rotation(&scene.world_matrix(instance.root));
        let above = scene[node].parent();
        let above = above.map_or(Quat::IDENTITY, |p| rotation(&scene.world_matrix(p)));
        scene[node].rotation = (above.inverse() * root * turn).normalize();
        true
    }

    /// Whether a node swings by itself, as hair does.
    pub(crate) fn swings(&self, node: crate::NodeId) -> bool {
        let character = self.character.as_deref();
        character.is_some_and(|c| c.joints.iter().any(|j| j.is_at(node)))
    }

    /// Whether a node is one of the named bones.
    pub(crate) fn is_named(&self, node: crate::NodeId) -> bool {
        let character = self.character.as_deref();
        character.is_some_and(|c| c.bones.values().any(|b| *b == node))
    }

    /// The rotation of a bone at rest, in the space of the model.
    pub(crate) fn rest_of(&self, bone: &str) -> Option<Quat> {
        let character = self.character.as_deref()?;
        Some(character.rest(*character.bones.get(bone)?))
    }

    /// The direction that a character looks to at rest: +Z, and -Z for those of VRM 0.x.
    pub fn front(&self) -> Vec3 {
        self.character.as_deref().map_or(Vec3::Z, |c| c.front)
    }

    /// What a VRM file says about the character and its license, as text: `name`, `authors`,
    /// `licenseUrl`, `commercialUsage`, `creditNotation`, `modification` ... In VRM 0.x the names
    /// are others: `title`, `author`, `licenseName`, `commercialUssageName` ...
    pub fn about(&self, key: &str) -> Option<String> {
        match self.character.as_deref()?.about.get(key)? {
            Value::String(text) => Some(text.clone()),
            Value::Array(all) => {
                let texts: Vec<_> = all.iter().filter_map(Value::as_str).collect();
                Some(texts.join(", "))
            }
            Value::Null => None,
            value => Some(value.to_string()),
        }
    }

    /// Turns the bones that follow others, such as sleeves that point to the elbow and the twist
    /// of a forearm in characters of VRM 1.0. Call it after the pose of a frame. It changes
    /// nothing in other models. [`Swing::apply`] does it too.
    pub fn follow(&self, scene: &mut Scene, instance: &ModelInstance) {
        if let Some(character) = &self.character {
            constraints::follow(&character.constraints, scene, instance);
        }
    }

    /// Sets the time in seconds for textures that move, see [`Toon::scroll`](crate::Toon::scroll).
    pub fn set_time(&self, scene: &mut Scene, instance: &ModelInstance, time: f32) {
        for (id, _) in self.scene.nodes() {
            let node = scene.get_mut(instance.node(id));
            if let Some(toon) = node.and_then(|n| n.material_mut()?.toon.as_mut()) {
                toon.time = time;
            }
        }
    }
}

fn rotation(m: &Mat4) -> Quat {
    m.to_scale_rotation_translation().1
}

/// The name of a bone in VRM 1.0. The thumb has other names there.
fn new_bone(name: &str) -> String {
    if name.contains("Thumb") {
        name.replace("Proximal", "Metacarpal")
            .replace("Intermediate", "Proximal")
    } else {
        name.to_owned()
    }
}

fn list(value: Option<&Value>) -> impl Iterator<Item = &Value> {
    value.and_then(Value::as_array).into_iter().flatten()
}

/// An index of glTF. Some files write -1 for none.
fn index(value: &Value, key: &str) -> Option<usize> {
    Some(value.get(key)?.as_u64()? as usize)
}

fn number(value: &Value, key: &str, or: f32) -> f32 {
    let number = value.get(key).and_then(Value::as_f64);
    number.map_or(or, |v| v as f32)
}

/// Three numbers of a list, or of an object with `x`, `y` and `z` as VRM 0.x writes them.
fn vector(value: Option<&Value>, or: Vec3) -> Vec3 {
    let Some(value) = value else {
        return or;
    };
    let part = |i: usize, key: &str| {
        let number = value.get(i).or_else(|| value.get(key));
        number.and_then(Value::as_f64).map(|v| v as f32)
    };
    Vec3::new(
        part(0, "x").unwrap_or(or.x),
        part(1, "y").unwrap_or(or.y),
        part(2, "z").unwrap_or(or.z),
    )
}

/// The mesh nodes of a glTF node: itself, or one child for each primitive.
fn meshes(scene: &Scene, id: NodeId) -> Vec<NodeId> {
    if scene[id].as_mesh().is_some() {
        return vec![id];
    }
    let children = scene[id].children().iter().copied();
    children.filter(|c| scene[*c].as_mesh().is_some()).collect()
}

type Shared<T> = Option<Arc<T>>;
