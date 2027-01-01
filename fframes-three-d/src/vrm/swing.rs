//! Hair, skirts and ribbons that swing, from `VRMC_springBone` with its extended colliders, and
//! from the secondary animation of VRM 0.x.

use std::collections::{HashMap, HashSet};

use glam::{Mat4, Quat, Vec3};
use gltf::json::Value;

use super::{index, list, number, rotation, vector};
use crate::{Model, ModelInstance, NodeId, Scene};

/// A bone that swings around its start.
#[derive(Debug, Clone)]
pub(super) struct Joint {
    node: NodeId,
    /// Its other end, from its start and in its own axes.
    tail: Vec3,
    /// Its rotation at rest.
    rest: Quat,
    /// The node whose movement does not swing it.
    center: Option<NodeId>,
    stiffness: f32,
    gravity: Vec3,
    drag: f32,
    radius: f32,
    colliders: Vec<Collider>,
}

impl Joint {
    pub(super) fn is_at(&self, node: NodeId) -> bool {
        self.node == node
    }
}

/// A shape that bones do not go into, or that they do not leave.
#[derive(Debug, Clone, Copy)]
struct Collider {
    node: NodeId,
    /// It is below a bone that swings.
    swings: bool,
    shape: Shape,
}

#[derive(Debug, Clone, Copy)]
enum Shape {
    /// A ball around `from`, or around all places from there to `to`.
    Capsule {
        from: Vec3,
        to: Vec3,
        radius: f32,
        inside: bool,
    },
    Plane {
        at: Vec3,
        normal: Vec3,
    },
}

impl Shape {
    /// Moves a place that is closer than `radius` out. `None` where nothing is in the way.
    fn push(&self, world: &Mat4, place: Vec3, radius: f32) -> Option<Vec3> {
        let (off, away) = match *self {
            Self::Capsule {
                from,
                to,
                radius: size,
                inside,
            } => {
                let (from, to) = (world.transform_point3(from), world.transform_point3(to));
                let along = to - from;
                let part = (place - from).dot(along) / along.length_squared().max(1e-12);
                let from_middle = place - (from + along * part.clamp(0.0, 1.0));
                let size = size * size_of(world);
                let (far, away) = (from_middle.length(), from_middle.normalize_or_zero());
                if inside {
                    (size - radius - far, -away)
                } else {
                    (far - size - radius, away)
                }
            }
            Self::Plane { at, normal } => {
                let normal = (rotation(world) * normal).normalize_or_zero();
                let off = (place - world.transform_point3(at)).dot(normal);
                (off - radius, normal)
            }
        };
        (off < 0.0).then(|| place - away * off)
    }
}

/// The largest scale of a matrix.
fn size_of(m: &Mat4) -> f32 {
    let axes = [m.x_axis, m.y_axis, m.z_axis];
    axes.map(|a| a.truncate().length())
        .into_iter()
        .fold(0.0, f32::max)
}

/// The bones of a file that swing, each after those above it.
pub(super) fn joints(
    gltf: &gltf::Document,
    node_ids: &HashMap<usize, NodeId>,
    scene: &Scene,
) -> Vec<Joint> {
    let mut joints = if let Some(new) = gltf.extension_value("VRMC_springBone") {
        new_joints(new, node_ids, scene)
    } else {
        let old = gltf.extension_value("VRM");
        let old = old.and_then(|v| v.get("secondaryAnimation"));
        old.map_or_else(Vec::new, |old| old_joints(old, node_ids, scene))
    };
    // A bone swings once.
    let mut seen = HashSet::new();
    joints.retain(|j| j.tail.length_squared() > 1e-12 && seen.insert(j.node));
    let above = |node: NodeId| {
        std::iter::successors(scene[node].parent(), |n| scene[*n].parent()).collect::<Vec<_>>()
    };
    joints.sort_by_key(|j| above(j.node).len());
    for joint in &mut joints {
        for collider in &mut joint.colliders {
            let node = collider.node;
            collider.swings = seen.contains(&node) || above(node).iter().any(|n| seen.contains(n));
        }
    }
    joints
}

fn new_joints(new: &Value, ids: &HashMap<usize, NodeId>, scene: &Scene) -> Vec<Joint> {
    let node = |v: &Value, key: &str| ids.get(&index(v, key)?).copied();
    let colliders: Vec<Option<Collider>> = list(new.get("colliders"))
        .map(|c| {
            let more = c.get("extensions");
            let more = more.and_then(|e| e.get("VRMC_springBone_extended_collider")?.get("shape"));
            let shape = more.and_then(shape).or_else(|| shape(c.get("shape")?))?;
            Some(Collider {
                node: node(c, "node")?,
                swings: false,
                shape,
            })
        })
        .collect();
    let groups: Vec<Vec<Collider>> = list(new.get("colliderGroups"))
        .map(|g| {
            (list(g.get("colliders")).filter_map(Value::as_u64))
                .filter_map(|i| *colliders.get(i as usize)?)
                .collect()
        })
        .collect();
    let mut joints = Vec::new();
    for spring in list(new.get("springs")) {
        let chain: Vec<&Value> = list(spring.get("joints")).collect();
        let colliders = of_groups(spring, &groups);
        for pair in chain.windows(2) {
            let (Some(start), Some(end)) = (node(pair[0], "node"), node(pair[1], "node")) else {
                continue;
            };
            let v = pair[0];
            let to_start = scene.world_matrix(start).inverse();
            joints.push(Joint {
                node: start,
                tail: to_start.transform_point3(scene.world_position(end)),
                rest: scene[start].rotation,
                center: node(spring, "center"),
                stiffness: number(v, "stiffness", 1.0),
                gravity: vector(v.get("gravityDir"), Vec3::NEG_Y) * number(v, "gravityPower", 0.0),
                drag: number(v, "dragForce", 0.5),
                radius: number(v, "hitRadius", 0.0),
                colliders: colliders.clone(),
            });
        }
    }
    joints
}

fn shape(v: &Value) -> Option<Shape> {
    if let Some(plane) = v.get("plane") {
        return Some(Shape::Plane {
            at: vector(plane.get("offset"), Vec3::ZERO),
            normal: vector(plane.get("normal"), Vec3::Z),
        });
    }
    let round = v.get("sphere").or_else(|| v.get("capsule"))?;
    let from = vector(round.get("offset"), Vec3::ZERO);
    Some(Shape::Capsule {
        from,
        to: if v.get("sphere").is_some() {
            from
        } else {
            vector(round.get("tail"), Vec3::ZERO)
        },
        radius: number(round, "radius", 0.0),
        inside: round.get("inside").and_then(Value::as_bool) == Some(true),
    })
}

fn old_joints(old: &Value, ids: &HashMap<usize, NodeId>, scene: &Scene) -> Vec<Joint> {
    let groups: Vec<Vec<Collider>> = list(old.get("colliderGroups"))
        .map(|g| {
            let node = index(g, "node").and_then(|i| ids.get(&i).copied());
            (list(g.get("colliders")))
                .filter_map(|c| {
                    let mut at = vector(c.get("offset"), Vec3::ZERO);
                    // Z is the other way there.
                    at.z = -at.z;
                    Some(Collider {
                        node: node?,
                        swings: false,
                        shape: Shape::Capsule {
                            from: at,
                            to: at,
                            radius: number(c, "radius", 0.0),
                            inside: false,
                        },
                    })
                })
                .collect()
        })
        .collect();
    let mut joints = Vec::new();
    for group in list(old.get("boneGroups")) {
        let roots = list(group.get("bones")).filter_map(|b| ids.get(&(b.as_u64()? as usize)));
        let colliders = of_groups(group, &groups);
        let gravity = vector(group.get("gravityDir"), Vec3::NEG_Y);
        for node in roots.flat_map(|root| scene.descendants(*root)) {
            // The first child is the end of a bone. The last bone of a chain is 7 cm long.
            let child = scene[node].children().first();
            let tail = child.map_or_else(
                || scene[node].position.normalize_or_zero() * 0.07,
                |child| scene[*child].position,
            );
            joints.push(Joint {
                node,
                tail,
                rest: scene[node].rotation,
                center: index(group, "center").and_then(|i| ids.get(&i).copied()),
                // The files write it so.
                stiffness: number(group, "stiffiness", 1.0),
                gravity: gravity * number(group, "gravityPower", 0.0),
                drag: number(group, "dragForce", 0.4),
                radius: number(group, "hitRadius", 0.0),
                colliders: colliders.clone(),
            });
        }
    }
    joints
}

/// The colliders of all groups that a spring names.
fn of_groups(spring: &Value, groups: &[Vec<Collider>]) -> Vec<Collider> {
    (list(spring.get("colliderGroups")).filter_map(Value::as_u64))
        .filter_map(|i| groups.get(i as usize))
        .flatten()
        .copied()
        .collect()
}

/// The steps in a second. More would make the hair stiffer, as VRM defines it.
const RATE: f32 = 60.0;

/// The hair, the skirts and the ribbons of a character in a film, which swing when it moves.
///
/// Swinging depends on all that was before. This plays the film once when it loads, so that each
/// frame can show its moment, in any order.
///
/// ```rust,ignore
/// // The pose of the character at a time, for the film and for the hair.
/// fn pose(girl: &Model, scene: &mut Scene, at: &ModelInstance, time: f32) {
///     scene[at.root].position.x = time * 0.8;
///     girl.turn(scene, at, "head", Quat::from_rotation_y((time * 2.0).sin() * 0.4));
/// }
///
/// // once
/// let swing = Swing::new(&girl, 12.0, |scene, at, time| pose(&girl, scene, at, time));
/// // in render_frame
/// let at = self.girl.add_to(&mut scene, None);
/// pose(&self.girl, &mut scene, &at, frame.seconds());
/// self.swing.apply(&mut scene, &at, frame.seconds());
/// ```
#[derive(Debug, Clone)]
pub struct Swing {
    nodes: Vec<NodeId>,
    /// The rotations of all nodes at each step.
    turns: Vec<Quat>,
    constraints: Vec<super::Constraint>,
}

impl Swing {
    /// The swinging of `model` for `seconds`. `pose` puts it where it is at a time, from its rest
    /// and without parent. At the start it has been in its first pose for a while.
    pub fn new(
        model: &Model,
        seconds: f32,
        pose: impl Fn(&mut Scene, &ModelInstance, f32),
    ) -> Self {
        Self::with_wind(model, seconds, |_, _| Vec3::ZERO, pose)
    }

    /// [`Swing::new`] with wind. `wind` gives its direction and strength at a place and a time.
    /// Hair with a stiffness of 1 hangs halfway into a wind of 1. Let it change over time, because
    /// hair stands still in an even wind.
    pub fn with_wind(
        model: &Model,
        seconds: f32,
        wind: impl Fn(Vec3, f32) -> Vec3,
        pose: impl Fn(&mut Scene, &ModelInstance, f32),
    ) -> Self {
        Self::on_ground(model, seconds, wind, |_, _| None, |_, _, _| None, pose)
    }

    /// [`Swing::with_wind`], where nothing goes below `ground`: its height at a place and a time. `others`
    /// moves a place out of other bodies, if it is nearer than a radius.
    pub(crate) fn on_ground(
        model: &Model,
        seconds: f32,
        wind: impl Fn(Vec3, f32) -> Vec3,
        ground: impl Fn(Vec3, f32) -> Option<f32>,
        others: impl Fn(Vec3, f32, f32) -> Option<Vec3>,
        pose: impl Fn(&mut Scene, &ModelInstance, f32),
    ) -> Self {
        let character = model.character.as_deref();
        let joints = character.map_or(&[][..], |c| &c.joints);
        let mut swing = Self {
            nodes: joints.iter().map(|j| j.node).collect(),
            turns: Vec::new(),
            constraints: character.map_or_else(Vec::new, |c| c.constraints.clone()),
        };
        if joints.is_empty() {
            return swing;
        }
        let mut stage = Scene::new();
        let instance = model.add_to(&mut stage, None);
        let posed = |time: f32| {
            let mut scene = stage.clone();
            pose(&mut scene, &instance, time);
            super::constraints::follow(&swing.constraints, &mut scene, &instance);
            scene
        };
        let mut tails = vec![None; joints.len()];
        let mut scene = posed(0.0);
        for i in 0..(2.0 * RATE) as i32 {
            let time = i as f32 / RATE - 2.0;
            let air = (
                |at| wind(at, time),
                |at| ground(at, time),
                |at, near| others(at, near, time.max(0.0)),
            );
            step(joints, &mut tails, &mut scene, &instance, air);
        }
        let steps = (seconds.max(0.0) * RATE).ceil() as usize;
        for i in 0..=steps {
            let time = i as f32 / RATE;
            if i > 0 {
                scene = posed(time);
                let air = (
                    |at| wind(at, time),
                    |at| ground(at, time),
                    |at, near| others(at, near, time),
                );
                step(joints, &mut tails, &mut scene, &instance, air);
            }
            let turns = joints.iter().map(|j| scene[instance.node(j.node)].rotation);
            swing.turns.extend(turns);
        }
        swing
    }

    /// Swings the hair as at `time`. Call it last, after the pose and the face of the frame. It
    /// also turns the bones that follow others, see [`Model::follow`].
    pub fn apply(&self, scene: &mut Scene, instance: &ModelInstance, time: f32) {
        super::constraints::follow(&self.constraints, scene, instance);
        let count = self.nodes.len();
        if count == 0 {
            return;
        }
        let last = self.turns.len() / count - 1;
        let at = (time * RATE).clamp(0.0, last as f32);
        let (before, part) = (at as usize, at.fract());
        let after = (before + 1).min(last);
        for (i, node) in self.nodes.iter().enumerate() {
            let [a, b] = [before, after].map(|step| self.turns[step * count + i]);
            scene[instance.node(*node)].rotation = a.slerp(b, part);
        }
    }
}

/// Where the end of a bone was before the last step and after it, in the space of its center.
type Tail = Option<(Vec3, Vec3)>;

/// Moves all bones by one step.
fn step(
    joints: &[Joint],
    tails: &mut [Tail],
    scene: &mut Scene,
    instance: &ModelInstance,
    (wind, ground, others): (
        impl Fn(Vec3) -> Vec3,
        impl Fn(Vec3) -> Option<f32>,
        impl Fn(Vec3, f32) -> Option<Vec3>,
    ),
) {
    const TIME: f32 = 1.0 / RATE;
    // A small character swings as a large one does.
    let size = size_of(&scene.world_matrix(instance.root));
    let mut places: HashMap<NodeId, Mat4> = HashMap::new();
    for (joint, tail) in joints.iter().zip(tails) {
        let node = instance.node(joint.node);
        let parent = (scene[node].parent()).map_or(Mat4::IDENTITY, |p| scene.world_matrix(p));
        let rest = {
            let node = &scene[node];
            parent * Mat4::from_scale_rotation_translation(node.scale, joint.rest, node.position)
        };
        let center = joint.center.map(|c| scene.world_matrix(instance.node(c)));
        let center = center.unwrap_or(Mat4::IDENTITY);
        let start = rest.w_axis.truncate();
        let still = rest.transform_point3(joint.tail);
        let (length, axis) = (
            (still - start).length(),
            (still - start).normalize_or_zero(),
        );
        if axis == Vec3::ZERO {
            continue;
        }
        let keep = |to: Vec3| start + (to - start).try_normalize().unwrap_or(axis) * length;

        let to_center = center.inverse();
        let (before, now) = tail.unwrap_or_else(|| {
            let still = to_center.transform_point3(still);
            (still, still)
        });
        let next = center.transform_point3(now + (now - before) * (1.0 - joint.drag));
        let force = axis * joint.stiffness + joint.gravity + wind(center.transform_point3(now));
        let mut next = keep(next + force * TIME * size);
        for collider in &joint.colliders {
            let id = instance.node(collider.node);
            let place = if collider.swings {
                scene.world_matrix(id)
            } else {
                *(places.entry(id)).or_insert_with(|| scene.world_matrix(id))
            };
            if let Some(out) = collider.shape.push(&place, next, joint.radius * size) {
                next = keep(out);
            }
        }
        if let Some(out) = others(next, joint.radius * size) {
            next = keep(out);
        }
        if let Some(top) = ground(next) {
            let low = top + joint.radius * size;
            if next.y < low {
                next = keep(next.with_y(low));
            }
        }
        *tail = Some((now, to_center.transform_point3(next)));
        let to = rest.inverse().transform_point3(next).normalize_or(axis);
        let turn = Quat::from_rotation_arc(joint.tail.normalize(), to);
        scene[node].rotation = (joint.rest * turn).normalize();
    }
}
