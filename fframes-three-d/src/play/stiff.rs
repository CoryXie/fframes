//! Long things without bones on a body: a sword, wings, a tail of metal. They get a joint where they
//! are fixed, so that they turn out of the way when someone lies down.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec3};

use super::actor::Actor;
use super::ground::Ground;
use crate::{Model, ModelInstance, Node, NodeId, Object, Scene};

/// A thing that turns around one place, in the space of its node.
#[derive(Debug, Clone)]
pub(super) struct Stiff {
    node: NodeId,
    pivot: Vec3,
    /// 1 when it is on the left side or in the middle, and -1 on the right
    side: f32,
    /// Its outermost points
    tips: Vec<Vec3>,
}

/// The things of a model, and for each mesh the vertices that belong to them.
pub(super) type Found = (Vec<Stiff>, HashMap<NodeId, HashSet<usize>>);

/// Points of one or more meshes that hang together.
#[derive(Default)]
struct Piece {
    points: Vec<Vec3>,
    /// The mesh and the vertex of each point, and the joint that moves it
    from: Vec<(NodeId, usize, usize)>,
}

/// The line from the hips to the neck, which is upright at rest.
struct Axis {
    middle: Vec3,
    left: Vec3,
    scale: f32,
}

impl Axis {
    fn side(&self, points: &[Vec3]) -> f32 {
        let sum: f32 = points
            .iter()
            .map(|p| (*p - self.middle).dot(self.left))
            .sum();
        if sum < -0.03 * points.len() as f32 {
            -1.0
        } else {
            1.0
        }
    }

    fn off(&self, p: Vec3) -> f32 {
        (p - self.middle).with_y(0.0).length() / self.scale
    }

    fn mean(&self, points: &[Vec3]) -> f32 {
        points.iter().map(|p| self.off(*p)).sum::<f32>() / points.len().max(1) as f32
    }

    /// Whether a thing goes far out from the body and is thin: a bag is not.
    fn is_long(&self, points: &[Vec3]) -> bool {
        if points.len() < 3 || self.mean(points) < 0.15 {
            return false;
        }
        let far = points.iter().map(|p| self.off(*p)).fold(0.0, f32::max);
        if far < 0.42 {
            return false;
        }
        let count = points.len() as f32;
        let middle = points.iter().sum::<Vec3>() / count;
        let mut spread = Mat3::ZERO;
        for p in points {
            let d = *p - middle;
            spread += Mat3::from_cols(d * d.x, d * d.y, d * d.z) * (1.0 / count);
        }
        let mean = (spread.x_axis.x + spread.y_axis.y + spread.z_axis.z) / 3.0;
        spread.determinant() < 0.35 * mean.powi(3)
    }

    /// Where a thing is fixed: the middle of what is next to the body.
    fn pivot(&self, points: &[Vec3]) -> Vec3 {
        let mut all: Vec<(f32, Vec3)> = points.iter().map(|p| (self.off(*p), *p)).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let near = all[0].0 + 0.04;
        let (count, sum) = (all.iter().take_while(|p| p.0 <= near))
            .fold((0.0, Vec3::ZERO), |(n, sum), p| (n + 1.0, sum + p.1));
        sum / count
    }
}

fn tips(points: &[Vec3]) -> Vec<Vec3> {
    let mut all = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                let way = Vec3::new(x as f32, y as f32, z as f32);
                let far = |p: &&Vec3| p.dot(way);
                let best = points.iter().max_by(|a, b| far(a).total_cmp(&far(b)));
                all.extend(best.filter(|p| way != Vec3::ZERO && !all.contains(*p)));
            }
        }
    }
    all
}

/// The parts of a mesh whose triangles are connected: a number for each vertex.
pub(super) fn connected(positions: &[Vec3], indices: &[u32]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..positions.len()).collect();
    fn top(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut same: HashMap<[i32; 3], usize> = HashMap::new();
    for (i, p) in positions.iter().enumerate() {
        let key = (*p * 1e4).round().as_ivec3().to_array();
        let first = *same.entry(key).or_insert(i);
        parent[i] = first;
    }
    for t in indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| top(&mut parent, i as usize));
        parent[b] = a;
        let c = top(&mut parent, c);
        parent[c] = a;
    }
    (0..positions.len()).map(|i| top(&mut parent, i)).collect()
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    let start = (Vec3::MAX, Vec3::MIN);
    points
        .iter()
        .fold(start, |(a, b), p| (a.min(*p), b.max(*p)))
}

/// Finds long things that no bone of their own can bend, and gives them a joint. `bends` are the bones that
/// bend by themselves.
pub(super) fn split(model: &mut Model, scale: f32, bends: &[NodeId]) -> Found {
    let own = ModelInstance {
        root: NodeId(0),
        offset: 0,
        len: model.scene.len() as u32,
    };
    let trunk = ["hips", "spine", "chest", "upperChest"].map(|b| model.bone(&own, b));
    let scene = &model.scene;
    // Whether a node goes along with the trunk and nothing else moves it, and what is right below the bone
    let fixed = |id: NodeId| {
        let mut below = id;
        let mut now = Some(id);
        while let Some(id) = now {
            if trunk.contains(&Some(id)) {
                return Some(below);
            }
            if model.is_named(id) || model.swings(id) || bends.contains(&id) {
                return None;
            }
            below = id;
            now = scene[id].parent();
        }
        None
    };
    let middle = trunk[1].map_or(Vec3::ZERO, |id| scene.world_position(id));
    let axis = Axis {
        middle,
        left: Vec3::Y.cross(model.front()),
        scale,
    };
    let mut stiff = Vec::new();
    // Things that hang on a bone
    let mut hung: HashMap<NodeId, Vec<Vec3>> = HashMap::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for (id, node) in scene.nodes() {
        let Object::Mesh(mesh) = &node.object else {
            continue;
        };
        let (Some(skin), Some(weights)) = (&mesh.skin, &mesh.geometry.skin) else {
            if let Some(top) = fixed(id) {
                let world = scene.world_matrix(id);
                let all = mesh.geometry.positions.iter();
                (hung.entry(top).or_default()).extend(all.map(|p| world.transform_point3(*p)));
            }
            continue;
        };
        let is_fixed: Vec<bool> = skin.joints.iter().map(|j| fixed(*j).is_some()).collect();
        if !is_fixed.contains(&true) {
            continue;
        }
        let Some(g) = scene.pose(id) else { continue };
        let groups = connected(&g.positions, &g.indices);
        let mut all: HashMap<usize, Option<Piece>> = HashMap::new();
        for (i, (joints, w)) in weights.joints.iter().zip(&weights.weights).enumerate() {
            let strong = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
            let joint = usize::from(joints[strong]);
            let piece = all
                .entry(groups[i])
                .or_insert_with(|| Some(Piece::default()));
            if !is_fixed.get(joint).copied().unwrap_or(false) {
                *piece = None;
            } else if let Some(piece) = piece {
                piece.points.push(g.positions[i]);
                piece.from.push((id, i, joint));
            }
        }
        let mut all: Vec<(usize, Piece)> = (all.into_iter())
            .filter_map(|(k, p)| Some((k, p?)))
            .collect();
        all.sort_by_key(|p| p.0);
        pieces.extend(all.into_iter().map(|p| p.1));
    }
    let mut hung: Vec<_> = hung.into_iter().collect();
    hung.sort_by_key(|h| h.0.index());
    for (node, points) in hung.iter().filter(|h| axis.is_long(&h.1)) {
        let back = scene.world_matrix(*node).inverse();
        stiff.push(Stiff {
            node: *node,
            pivot: back.transform_point3(axis.pivot(points)),
            side: axis.side(points),
            tips: tips(points)
                .iter()
                .map(|p| back.transform_point3(*p))
                .collect(),
        });
    }
    // Small parts go along with the long one that they touch.
    pieces.retain(|p| axis.mean(&p.points) > 0.12);
    let (mut long, mut rest): (Vec<Piece>, Vec<Piece>) =
        pieces.into_iter().partition(|p| axis.is_long(&p.points));
    let mut i = 0;
    while i < long.len() {
        let mut others: Vec<Piece> = long.drain(i + 1..).collect();
        for list in [&mut others, &mut rest] {
            while let Some(k) = {
                let (low, high) = bounds(&long[i].points);
                let size = (high - low).length();
                list.iter().position(|p| {
                    let (a, b) = bounds(&p.points);
                    let near = 0.01 * scale;
                    (a - near).cmple(high).all()
                        && (b + near).cmpge(low).all()
                        && (b - a).length() < size
                })
            } {
                let more = list.swap_remove(k);
                long[i].points.extend(more.points);
                long[i].from.extend(more.from);
            }
        }
        long.extend(others);
        i += 1;
    }
    let mut vertices: HashMap<NodeId, HashSet<usize>> = HashMap::new();
    for piece in long {
        let pivot = axis.pivot(&piece.points);
        let (mesh, _, joint) = piece.from[0];
        let joint_of = |scene: &Scene, mesh: NodeId, joint: usize| {
            let skin = scene[mesh].as_mesh().and_then(|m| m.skin.as_ref())?;
            Some((
                *skin.joints.get(joint)?,
                *skin.inverse_bind_matrices.get(joint)?,
            ))
        };
        let Some((bone, _)) = joint_of(&model.scene, mesh, joint) else {
            continue;
        };
        let above = model.scene.world_matrix(bone);
        let place = above.inverse().transform_point3(pivot);
        let node = (model.scene).add_to(bone, Node::group().with_position(place).named("joint"));
        let world = above * Mat4::from_translation(place);
        let mut added: HashMap<NodeId, u16> = HashMap::new();
        for (mesh, i, joint) in &piece.from {
            let Some((bone, bind)) = joint_of(&model.scene, *mesh, *joint) else {
                continue;
            };
            let bind = world.inverse() * model.scene.world_matrix(bone) * bind;
            let Some(mesh_of) = model.scene[*mesh].mesh_mut() else {
                continue;
            };
            let Some(skin) = &mut mesh_of.skin else {
                continue;
            };
            let index = *added.entry(*mesh).or_insert_with(|| {
                skin.joints.push(node);
                Arc::make_mut(&mut skin.inverse_bind_matrices).push(bind);
                (skin.joints.len() - 1) as u16
            });
            let geometry = Arc::make_mut(&mut mesh_of.geometry);
            if let Some(weights) = &mut geometry.skin {
                weights.joints[*i] = [index, 0, 0, 0];
                weights.weights[*i] = [1.0, 0.0, 0.0, 0.0];
            }
            vertices.entry(*mesh).or_default().insert(*i);
        }
        let back = world.inverse();
        stiff.push(Stiff {
            node,
            pivot: Vec3::ZERO,
            side: axis.side(&piece.points),
            tips: tips(&piece.points)
                .iter()
                .map(|p| back.transform_point3(*p))
                .collect(),
        });
    }
    (stiff, vertices)
}

impl Actor {
    /// Turns long things without bones until no part of them is in the ground. `part` is how much of
    /// it is done.
    pub(super) fn turn_up(
        &self,
        scene: &mut Scene,
        at: &ModelInstance,
        ground: &Ground,
        part: f32,
    ) {
        let turn = self.torso(scene, at).turn;
        let (left, up) = (turn * Vec3::X, turn * Vec3::Y);
        for thing in &self.build.stiff {
            let node = at.node(thing.node);
            let world = scene.world_matrix(node);
            let place = world.transform_point3(thing.pivot);
            // The place where it is fixed can be so near to the ground that it has to come up itself.
            let floor = ground.between(place, place.y - 0.05, place.y + 0.2);
            let lift = floor.map_or(0.0, |y| (y + 0.02 - place.y).max(0.0));
            let mut pivot = place + Vec3::Y * lift;
            let mut tips: Vec<Vec3> = (thing.tips.iter())
                .map(|p| world.transform_point3(*p) - place)
                .collect();
            // Out from under the body, to the side on which it is and a bit to the head
            let out = (left * thing.side + 0.6 * up).with_y(0.0);
            let mut turn = Quat::IDENTITY;
            let far = tips.iter().map(|p| p.length()).fold(1e-3, f32::max);
            for _ in 0..16 {
                let deep = |p: &Vec3| {
                    let p = pivot + *p;
                    let floor = ground.between(p, p.y - 0.05, pivot.y.max(p.y) + 0.12);
                    floor.map_or(0.0, |y| y + 0.012 - p.y)
                };
                let Some((p, by)) = (tips.iter())
                    .map(|p| (*p, deep(p)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .filter(|p| p.1 > 1e-4)
                else {
                    break;
                };
                let long = p.length().max(1e-3);
                if long < 0.35 * far {
                    // What is next to the pivot comes up with a turn around the long way.
                    let axis = tips.iter().sum::<Vec3>().normalize_or(Vec3::X);
                    let rises = axis.cross(p).y;
                    if rises.abs() < 0.05 * long {
                        break;
                    }
                    let more = Quat::from_axis_angle(axis, (by / rises).clamp(-0.4, 0.4));
                    turn = (more * turn).normalize();
                    for p in &mut tips {
                        *p = more * *p;
                    }
                    continue;
                }
                let rise = (p.y + by).clamp(-0.99 * long, 0.99 * long);
                let level = p.with_y(0.0) + out * by * 1.5;
                let level = level.with_y(0.0).normalize_or(Vec3::X);
                let goal = level * (long * long - rise * rise).max(0.0).sqrt() + Vec3::Y * rise;
                let more = Quat::from_rotation_arc(p / long, goal.normalize_or(Vec3::X));
                turn = (more * turn).normalize();
                for p in &mut tips {
                    *p = more * *p;
                }
            }
            let rest = tips.iter().map(|p| {
                let p = pivot + *p;
                let floor = ground.between(p, p.y - 0.05, pivot.y.max(p.y) + 0.12);
                floor.map_or(0.0, |y| y + 0.004 - p.y)
            });
            pivot.y += rest.fold(0.0, f32::max);
            if turn == Quat::IDENTITY && pivot == place {
                continue;
            }
            let turn = Quat::IDENTITY.slerp(turn, part);
            let to = Mat4::from_translation(place.lerp(pivot, part))
                * Mat4::from_quat(turn)
                * Mat4::from_translation(-place)
                * world;
            let above = scene[node].parent();
            let above = above.map_or(Mat4::IDENTITY, |p| scene.world_matrix(p));
            let (scale, rotation, position) =
                (above.inverse() * to).to_scale_rotation_translation();
            let node = &mut scene[node];
            (node.scale, node.rotation, node.position) = (scale, rotation, position);
        }
    }
}
