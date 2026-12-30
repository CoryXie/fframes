//! Bones that follow others, `VRMC_node_constraint`.

use std::collections::HashMap;

use glam::{Quat, Vec3};
use gltf::json::Value;

use crate::{ModelInstance, NodeId, Scene};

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

/// Turns the bones of an instance that follow others.
pub(super) fn follow(constraints: &[Constraint], scene: &mut Scene, instance: &ModelInstance) {
    for c in constraints {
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
