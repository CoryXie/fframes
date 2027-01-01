//! Bags that people take off and put down, and take up again.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use super::actor::{Goal, Grip};
use super::gait::{Spot, ease, yaw_of};
use super::stiff::connected;
use super::touch::Part;
use super::whole::sign;
use super::{Hand, Held, Play, Prop, Role};
use crate::{Aabb, Geometry, Model, ModelInstance, MorphTarget, Node, NodeId, Scene, SkinWeights};

/// A thing of the set that is a part of what someone wears.
#[derive(Debug, Clone)]
pub(super) struct Bag {
    pub owner: Role,
    /// The names of its meshes
    names: Vec<String>,
    /// From when on it is a thing, and until when
    times: Vec<(f32, f32)>,
    /// When it stands on the ground, and what dangles lies there
    lies: (f32, f32),
    /// How far its middle is below the hand
    pub below: f32,
    /// Where the owner stood, the hand, and the middle of the bag on the back
    spot: Spot,
    side: usize,
    back: Vec3,
}

impl Bag {
    /// Shows it when it is a thing.
    pub fn show(&self, scene: &mut Scene, node: NodeId, time: f32) {
        let is_there = self.times.iter().any(|t| (t.0..t.1).contains(&time));
        scene[node].visible = is_there;
        if !is_there {
            return;
        }
        let part = ease((time - self.lies.0) / 0.5 + 1.0) * ease((self.lies.1 - time) / 0.5 + 1.0);
        for id in scene.descendants(node) {
            if let Some(mesh) = scene[id].mesh_mut() {
                mesh.morph_weights.fill(part);
            }
        }
    }
}

/// Whether a bone swings, or hangs on one that does.
fn dangles(model: &Model, scene: &Scene, at: &ModelInstance, bone: NodeId) -> bool {
    let mut now = Some(bone);
    while let Some(id) = now.filter(|id| *id != at.root) {
        if model.swings(NodeId(id.0 - at.offset)) {
            return true;
        }
        now = scene[id].parent();
    }
    false
}

/// Lays what dangles on a floor at this height.
fn lay(model: &Model, scene: &mut Scene, at: &ModelInstance, floor: f32) {
    for bone in scene.descendants(at.root) {
        if !dangles(model, scene, at, bone) {
            continue;
        }
        let from = scene.world_position(bone);
        let ends = scene[bone].children().to_vec();
        let far = |id: &NodeId| scene.world_position(*id).distance(from);
        let Some(end) = ends.into_iter().max_by(|a, b| far(a).total_cmp(&far(b))) else {
            continue;
        };
        let to = scene.world_position(end);
        let long = from.distance(to);
        if to.y >= floor || long < 1e-3 {
            continue;
        }
        let rise = (floor - from.y).clamp(-0.98 * long, 0.98 * long);
        let level = (to - from).with_y(0.0).normalize_or(Vec3::NEG_Z);
        let goal = level * (long * long - rise * rise).max(0.0).sqrt() + Vec3::Y * rise;
        let turn = Quat::from_rotation_arc((to - from) / long, goal / long);
        let world = |id: NodeId| scene.world_matrix(id).to_scale_rotation_translation().1;
        let above = scene[bone].parent().map_or(Quat::IDENTITY, world);
        let own = world(bone);
        scene[bone].rotation = (above.inverse() * turn * own).normalize();
    }
}

/// The name of a part of a mesh that belongs to a bag.
pub(super) const NAME: &str = "bag";

/// Some of the triangles of a geometry, with their vertices.
fn some(g: &Geometry, is_in: impl Fn(usize) -> bool) -> Geometry {
    let mut new = vec![u32::MAX; g.positions.len()];
    let mut old: Vec<usize> = Vec::new();
    let mut indices = Vec::new();
    for t in g.indices.as_chunks::<3>().0 {
        if !is_in(t[0] as usize) {
            continue;
        }
        for i in t.map(|i| i as usize) {
            if new[i] == u32::MAX {
                new[i] = old.len() as u32;
                old.push(i);
            }
            indices.push(new[i]);
        }
    }
    fn pick<T: Copy>(list: &[T], old: &[usize]) -> Vec<T> {
        old.iter().filter_map(|i| list.get(*i).copied()).collect()
    }
    let mut part = Geometry::new(
        pick(&g.positions, &old),
        pick(&g.normals, &old),
        pick(&g.uvs, &old),
        indices,
    );
    part.colors = pick(&g.colors, &old);
    part.skin = g.skin.as_ref().map(|s| SkinWeights {
        joints: pick(&s.joints, &old),
        weights: pick(&s.weights, &old),
    });
    part
}

/// Gives the parts of a bag that share a mesh with other things, as a lamp does with a watch, a mesh of
/// their own. Returns all meshes of the bag.
pub(super) fn part(model: &mut Model) -> Vec<NodeId> {
    let mut stage = Scene::new();
    let at = model.add_to(&mut stage, None);
    let place = |bone: &str| model.bone(&at, bone).map(|id| stage.world_position(id));
    let (Some(chest), Some(hips), Some(foot)) = (
        place("chest").or_else(|| place("spine")),
        place("leftUpperLeg"),
        place("leftFoot"),
    ) else {
        return Vec::new();
    };
    let (front, scale) = (model.front(), hips.distance(foot) / 0.8);
    let left = Vec3::Y.cross(front);
    // All that hangs together, on the trunk and behind it
    struct Piece {
        mesh: NodeId,
        group: usize,
        low: Vec3,
        high: Vec3,
        mean: f32,
        on_trunk: bool,
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let mut groups: Vec<(NodeId, Vec<usize>)> = Vec::new();
    for (id, parts) in super::touch::parts(model, &stage, &at) {
        let (Some(mesh), Some(g)) = (stage[id].as_mesh(), stage.pose(id)) else {
            continue;
        };
        if !mesh.geometry.morph_targets.is_empty() {
            continue;
        }
        let group = connected(&g.positions, &g.indices);
        let mut all: BTreeMap<usize, (Vec3, Vec3, f32, f32, bool)> = BTreeMap::new();
        for (i, p) in g.positions.iter().enumerate() {
            let own = *p - chest;
            let own = vec3(own.dot(left), own.y, own.dot(front)) / scale;
            let start = (Vec3::MAX, Vec3::MIN, 0.0, 0.0, true);
            let one = all.entry(group[i]).or_insert(start);
            one.0 = one.0.min(own);
            one.1 = one.1.max(own);
            one.2 += own.z;
            one.3 += 1.0;
            one.4 &= parts[i] == Part::Body;
        }
        pieces.extend(all.into_iter().map(|(group, a)| Piece {
            mesh: id,
            group,
            low: a.0,
            high: a.1,
            mean: a.2 / a.3,
            on_trunk: a.4,
        }));
        groups.push((id, group));
    }
    let is_behind = |p: &&Piece| p.on_trunk && p.mean < -0.1 && p.low.x > -0.35 && p.high.x < 0.35;
    let is_bag = |p: &&Piece| is_behind(p) && p.low.z < -0.24 && p.mean < -0.12;
    let start = (Vec3::MAX, Vec3::MIN);
    let (mut low, mut high) =
        (pieces.iter().filter(is_bag)).fold(start, |(a, b), p| (a.min(p.low), b.max(p.high)));
    if low.x > high.x {
        return Vec::new();
    }
    let mut found = Vec::new();
    // And all behind the back that touches it
    let touches = |p: &&Piece, low: Vec3, high: Vec3| {
        is_behind(p) && p.low.cmple(high + 0.02).all() && p.high.cmpge(low - 0.02).all()
    };
    for _ in 0..4 {
        for p in &pieces {
            if touches(&p, low, high) {
                (low, high) = (low.min(p.low), high.max(p.high));
            }
        }
    }
    let near = |p: &&Piece| touches(p, low, high);
    for (id, group) in groups {
        let own: BTreeSet<usize> = (pieces.iter().filter(|p| p.mesh == id))
            .filter(|p| is_bag(p) || near(p))
            .map(|p| p.group)
            .collect();
        let part = group.iter().filter(|g| own.contains(g)).count() as f32 / group.len() as f32;
        // With its straps around the shoulders
        let straps = (pieces.iter())
            .filter(|p| p.mesh == id && part > 0.3 && p.low.x > -0.3 && p.high.x < 0.3)
            .map(|p| p.group);
        let own: BTreeSet<usize> = own.iter().copied().chain(straps).collect();
        if own.is_empty() {
            continue;
        }
        let node = NodeId(id.0 - at.offset);
        if group.iter().all(|g| own.contains(g)) {
            found.push(node);
            continue;
        }
        let mut bag = model.scene[node].clone();
        let above = bag.parent();
        bag.name = Some(NAME.into());
        let Some(mesh) = model.scene[node].mesh_mut() else {
            continue;
        };
        let whole = mesh.geometry.clone();
        mesh.geometry = Arc::new(some(&whole, |i| !own.contains(&group[i])));
        if let Some(mesh) = bag.mesh_mut() {
            mesh.geometry = Arc::new(some(&whole, |i| own.contains(&group[i])));
        }
        let new = model.scene.insert(above, bag);
        found.push(new);
        if let Some(name) = model.materials.get(&node).cloned() {
            model.materials.insert(new, name);
        }
    }
    found
}

/// How long a bag takes from the back to the hand.
pub(super) const SLIDE: f32 = 0.8;

impl Play {
    /// Takes a bag off the back and puts it on the ground, about 40 cm beside the feet.
    /// `part` is a part of the name of its mesh or material, see [`Play::wears`]. It stays there until
    /// [`Play::take_up`].
    pub fn set_down(&mut self, role: Role, time: f32, part: &str, place: Vec3) -> f32 {
        let names = self.wears(role).into_iter().filter(|n| n.contains(part));
        let mut names: Vec<String> = names.collect();
        let all = self.actors[role.0].bag(time);
        if names.iter().any(|n| all.contains(n)) {
            // All of it, also lamps and tubes with the names of other materials
            names.extend(all);
            names.sort();
            names.dedup();
        }
        self.lay_down(role, time, names, place)
    }

    /// Where a hand takes the strap, before its own shoulder.
    fn strap(&self, role: Role, spot: Spot, side: usize) -> Vec3 {
        let build = &self.actors[role.0].build;
        let high = build.legs.hips + build.shoulder.y;
        let own = vec3(
            sign(side) * build.shoulder.x.abs() * 0.95,
            high - 0.04 * build.scale,
            build.breast + 0.05 * build.scale,
        );
        spot.at + spot.turn() * own
    }

    pub(super) fn lay_down(
        &mut self,
        role: Role,
        time: f32,
        names: Vec<String>,
        place: Vec3,
    ) -> f32 {
        let time = self.stand(role, time);
        let spot = self.mark(role);
        let side = usize::from((place - spot.at).dot(spot.turn() * Vec3::X) < 0.0);
        let hand = [Hand::Left, Hand::Right][side];
        let strap = Goal::At(self.strap(role, spot, side));
        let has = self.reach(role, hand, time, 0.55, strap, Grip::default());

        // As it is on the back now
        let actor = &self.actors[role.0];
        let mut stage = Scene::new();
        let at = actor.model.add_to(&mut stage, None);
        actor.pose(&mut stage, &at, has, None);
        let model = actor.model.clone();
        let mut parts = Vec::new();
        // Without what dangles
        let mut bounds = Aabb::EMPTY;
        for id in stage.descendants(at.root) {
            let name = super::actor::names(&model, &stage, &at, id);
            let (Some(mesh), true) = (stage[id].as_mesh(), names.contains(&name)) else {
                continue;
            };
            if let Some(shape) = stage.pose(id) {
                let loose: Vec<bool> = mesh.skin.as_ref().map_or_else(Vec::new, |skin| {
                    let joints = skin.joints.iter();
                    joints.map(|j| dangles(&model, &stage, &at, *j)).collect()
                });
                let weights = mesh.geometry.skin.as_ref();
                for (i, p) in shape.positions.iter().enumerate() {
                    let strong = weights.map(|w| {
                        let by = &w.weights[i];
                        let most = (0..4).max_by(|a, b| by[*a].total_cmp(&by[*b])).unwrap_or(0);
                        usize::from(w.joints[i][most])
                    });
                    if strong.is_none_or(|j| loose.get(j) != Some(&true)) {
                        bounds.min = bounds.min.min(*p);
                        bounds.max = bounds.max.max(*p);
                    }
                }
                let mut node = Node::mesh(shape, mesh.material.clone());
                if let Some(own) = node.mesh_mut() {
                    own.cast_shadow = mesh.cast_shadow;
                    own.receive_shadow = mesh.receive_shadow;
                }
                parts.push((id, node));
            }
        }
        if parts.is_empty() || bounds.min.x > bounds.max.x {
            return self.release(role, side, has);
        }
        lay(&model, &mut stage, &at, bounds.min.y + 0.035);
        let title = format!("bag of {}", actor.name);
        let group = self.set.add(Node::group().named(&title));
        for (id, mut node) in parts {
            if let (Some(there), Some(mesh)) = (stage.pose(id), node.mesh_mut()) {
                let less = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| *a - *b).collect();
                let mut shape = (*mesh.geometry).clone();
                shape.morph_targets = vec![MorphTarget {
                    name: None,
                    positions: less(&there.positions, &shape.positions),
                    normals: less(&there.normals, &shape.normals),
                }];
                mesh.geometry = Arc::new(shape);
                mesh.morph_weights = vec![0.0];
            }
            self.set.add_to(group, node);
        }
        let i = self.prop(group);
        self.set[group].visible = false;
        for name in &names {
            self.take_off(role, has, name);
        }
        let prop = &mut self.props[i];
        prop.bounds = bounds;
        let (back, size) = (prop.bounds.center(), prop.bounds.size());
        // By the loop at its upper end
        let below = 0.5 * size.y + 0.04 * self.actors[role.0].build.scale;
        let floor = self.ground.between(place, place.y - 0.3, place.y + 0.3);
        let lies = place.with_y(floor.unwrap_or(place.y) + 0.5 * size.y);
        prop.bag = Some(Bag {
            owner: role,
            names,
            times: vec![(has, f32::MAX)],
            lies: (f32::MAX, f32::MAX),
            below,
            spot,
            side,
            back,
        });
        prop.states.push((has, Held::By(role, hand)));
        let handle = Goal::At(lies + Vec3::Y * below);
        let down = self.reach(role, hand, has, 1.25, handle, Grip::default());
        self.props[i].states.push((down, Held::Lies(lies, 0.0)));
        if let Some(bag) = &mut self.props[i].bag {
            bag.lies = (down, f32::MAX);
        }
        self.release(role, side, down + 0.1)
    }

    /// Goes back to a bag from [`Play::set_down`] and puts it on again.
    pub fn take_up(&mut self, role: Role, time: f32) -> f32 {
        let is_own = |p: &Prop| {
            let bag = p.bag.as_ref();
            bag.is_some_and(|b| b.owner == role && b.times.last().is_some_and(|t| t.1 == f32::MAX))
        };
        let Some(i) = self.props.iter().position(is_own) else {
            return time;
        };
        let Some(bag) = self.props[i].bag.clone() else {
            return time;
        };
        let time = self.stand(role, time);
        let spot = bag.spot;
        let time = if (self.mark(role).at - spot.at).with_y(0.0).length() > 0.03 {
            self.actor(role).way.walk(time, &[spot.at], 1.0)
        } else {
            time
        };
        let time = self.actor(role).way.turn(time, yaw_of(spot.front()));
        let hand = [Hand::Left, Hand::Right][bag.side];
        let lies = match self.props[i].states.last() {
            Some((_, Held::Lies(at, _))) => *at,
            _ => bag.back,
        };
        let handle = Goal::At(lies + Vec3::Y * bag.below);
        let has = self.reach(role, hand, time, 0.9, handle, Grip::default());
        self.props[i].states.push((has, Held::By(role, hand)));
        let strap = Goal::At(self.strap(role, spot, bag.side));
        let up = self.reach(role, hand, has + 0.05, 1.0, strap, Grip::default());
        // Around the side to the back
        let slides = up - 0.45;
        self.props[i]
            .states
            .push((slides, Held::Lies(bag.back, 0.0)));
        let on = slides + SLIDE;
        for name in &bag.names {
            self.put_on(role, on, name);
        }
        if let Some(own) = &mut self.props[i].bag
            && let Some(last) = own.times.last_mut()
        {
            last.1 = on;
            own.lies.1 = has;
        }
        self.release(role, bag.side, on)
    }
}
