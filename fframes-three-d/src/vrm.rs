//! What VRM characters (`VRoid` Studio and others) add to glTF: expressions, as shapes with common
//! names, and bones that follow others.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Quat, Vec3};
use gltf::json::Value;

use crate::geometry::{Geometry, MorphTarget};
use crate::{Model, ModelInstance, NodeId, Scene};

/// A part of an expression: the index of a morph target and how much of it.
type Part = (usize, f32);

/// Adds a morph target for each expression of a VRM file to the meshes that it moves. It has the
/// name of VRM 1.0, `aa`, `blink` or `happy`, whatever the names of the morph targets are.
pub(crate) fn add_expressions(
    gltf: &gltf::Document,
    node_ids: &HashMap<usize, NodeId>,
    scene: &mut Scene,
) {
    for (name, parts) in expressions(gltf) {
        let mut nodes: HashMap<usize, Vec<Part>> = HashMap::new();
        for (node, part) in parts {
            nodes.entry(node).or_default().push(part);
        }
        for (node, parts) in nodes {
            let Some(&id) = node_ids.get(&node) else {
                continue;
            };
            // A node with several primitives is a group with one mesh child for each.
            let mut meshes = vec![id];
            if scene[id].as_mesh().is_none() {
                meshes.extend(scene[id].children());
            }
            for mesh in meshes {
                let geometry = scene[mesh].mesh_mut().map(|m| &mut m.geometry);
                if let Some(geometry) = geometry.and_then(Arc::get_mut) {
                    add_shape(geometry, &name, &parts);
                }
            }
        }
    }
}

/// Adds the sum of morph targets as a new one. A shape with this name stays as it is.
fn add_shape(geometry: &mut Geometry, name: &str, parts: &[Part]) {
    let shapes = &geometry.morph_targets;
    let taken = |s: &MorphTarget| {
        s.name
            .as_deref()
            .is_some_and(|n| n.eq_ignore_ascii_case(name))
    };
    let parts: Vec<(&MorphTarget, f32)> = (parts.iter())
        .filter_map(|&(index, weight)| Some((shapes.get(index)?, weight)))
        .collect();
    if parts.is_empty() || shapes.iter().any(taken) {
        return;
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
}

/// The expressions of the file with their parts by glTF node.
fn expressions(gltf: &gltf::Document) -> Vec<(String, Vec<(usize, Part)>)> {
    let part = |bind: &Value, weight: f32| {
        let index = bind.get("index")?.as_u64()? as usize;
        let full = bind.get("weight").and_then(Value::as_f64).unwrap_or(1.0);
        Some((index, full as f32 * weight))
    };
    let number = |bind: &Value, key: &str| Some(bind.get(key)?.as_u64()? as usize);
    if let Some(all) = (gltf.extension_value("VRMC_vrm")).and_then(|v| v.get("expressions")) {
        let groups = ["preset", "custom"].map(|k| all.get(k).and_then(Value::as_object));
        return (groups.into_iter().flatten().flatten())
            .map(|(name, expression)| {
                let parts = list(expression.get("morphTargetBinds"))
                    .filter_map(|b| Some((number(b, "node")?, part(b, 1.0)?)));
                (name.clone(), parts.collect())
            })
            .collect();
    }
    let old = gltf.extension_value("VRM");
    let groups = old.and_then(|v| v.get("blendShapeMaster")?.get("blendShapeGroups"));
    list(groups)
        .map(|group| {
            let text = |key| group.get(key).and_then(Value::as_str).unwrap_or_default();
            let mut parts = Vec::new();
            for bind in list(group.get("binds")) {
                // VRM 0.x counts meshes, and the weights go up to 100.
                if let (Some(mesh), Some(part)) = (number(bind, "mesh"), part(bind, 0.01)) {
                    let nodes = gltf.nodes();
                    let with = nodes.filter(|n| n.mesh().is_some_and(|m| m.index() == mesh));
                    parts.extend(with.map(|n| (n.index(), part)));
                }
            }
            let name = new_name(text("presetName")).unwrap_or_else(|| text("name"));
            (name.to_owned(), parts)
        })
        .collect()
}

fn list(value: Option<&Value>) -> impl Iterator<Item = &Value> {
    value.and_then(Value::as_array).into_iter().flatten()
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
    let found = NAMES
        .iter()
        .find(|(old, _)| old.eq_ignore_ascii_case(preset));
    found.map(|(_, new)| *new)
}

/// How a bone follows another one.
#[derive(Debug, Clone, Copy)]
enum Follow {
    /// It turns as the source does.
    Rotation,
    /// Only the part of the turn around this axis.
    Roll(Vec3),
    /// This axis points to the source.
    Aim(Vec3),
}

/// A bone that follows another one, from `VRMC_node_constraint`.
#[derive(Debug, Clone)]
pub(crate) struct Constraint {
    node: NodeId,
    source: NodeId,
    follow: Follow,
    weight: f32,
    /// The rotations of both in the file.
    rest: Quat,
    source_rest: Quat,
}

/// The constraints of a file, each one after those that it depends on.
pub(crate) fn constraints(
    gltf: &gltf::Document,
    node_ids: &HashMap<usize, NodeId>,
    scene: &Scene,
) -> Vec<Constraint> {
    let mut left: Vec<Constraint> = (gltf.nodes())
        .filter_map(|node| {
            let all = node
                .extension_value("VRMC_node_constraint")?
                .get("constraint")?;
            let axis = |v: &Value, key: &str| match v.get(key)?.as_str()? {
                "X" | "PositiveX" => Some(Vec3::X),
                "Y" | "PositiveY" => Some(Vec3::Y),
                "Z" | "PositiveZ" => Some(Vec3::Z),
                "NegativeX" => Some(Vec3::NEG_X),
                "NegativeY" => Some(Vec3::NEG_Y),
                "NegativeZ" => Some(Vec3::NEG_Z),
                _ => None,
            };
            let (value, follow) = if let Some(roll) = all.get("roll") {
                (roll, Follow::Roll(axis(roll, "rollAxis")?))
            } else if let Some(aim) = all.get("aim") {
                (aim, Follow::Aim(axis(aim, "aimAxis")?))
            } else {
                (all.get("rotation")?, Follow::Rotation)
            };
            let id = *node_ids.get(&node.index())?;
            let source = *node_ids.get(&(value.get("source")?.as_u64()? as usize))?;
            Some(Constraint {
                node: id,
                source,
                follow,
                weight: value.get("weight").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                rest: scene[id].rotation,
                source_rest: scene[source].rotation,
            })
        })
        .collect();
    let below = |mut node: NodeId, top: NodeId| {
        while node != top {
            match scene[node].parent() {
                Some(parent) => node = parent,
                None => return false,
            }
        }
        true
    };
    let mut sorted = Vec::new();
    while !left.is_empty() {
        let waits = |c: &Constraint| {
            let first = |d: &Constraint| {
                d.node != c.node && (below(c.source, d.node) || below(c.node, d.node))
            };
            left.iter().any(first)
        };
        // Bones that follow each other in a circle, which VRM forbids, keep their order.
        let next = left.iter().position(|c| !waits(c)).unwrap_or(0);
        sorted.push(left.remove(next));
    }
    sorted
}

impl Model {
    /// Turns the bones that follow others, such as sleeves that point to the elbow and the twist
    /// of a forearm in characters of VRM 1.0. Call it after the pose of a frame. It changes
    /// nothing in other models.
    pub fn follow(&self, scene: &mut Scene, instance: &ModelInstance) {
        for c in &self.constraints {
            let (node, source) = (instance.node(c.node), instance.node(c.source));
            // The turn of the source from its rest, in its own axes.
            let turn = c.source_rest.inverse() * scene[source].rotation;
            let target = match c.follow {
                Follow::Rotation => c.rest * turn,
                Follow::Roll(axis) => {
                    let to_here = c.rest.inverse() * c.source_rest;
                    let turn = to_here * turn * to_here.inverse();
                    let swing = Quat::from_rotation_arc(axis, (turn * axis).normalize());
                    c.rest * swing.inverse() * turn
                }
                Follow::Aim(axis) => {
                    let parent = scene[node].parent().map_or(Quat::IDENTITY, |parent| {
                        scene.world_matrix(parent).to_scale_rotation_translation().1
                    });
                    let to = scene.world_position(source) - scene.world_position(node);
                    let Some(to) = (parent.inverse() * to).try_normalize() else {
                        continue;
                    };
                    Quat::from_rotation_arc((c.rest * axis).normalize(), to) * c.rest
                }
            };
            scene[node].rotation = c.rest.slerp(target, c.weight).normalize();
        }
    }
}
