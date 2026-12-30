//! Limbs that reach, eyes that follow, and feet that stay where they stand.

use std::f32::consts::PI;

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::{AnimationClip, Model, ModelInstance, NodeId, Scene};

impl Scene {
    /// The rotation of a node in world space, without its scale.
    fn world_rotation(&self, id: NodeId) -> Quat {
        let m = Mat3::from_mat4(self.world_matrix(id));
        let axes = m.x_axis.normalize_or(Vec3::X);
        let y = (m.y_axis - axes * axes.dot(m.y_axis)).normalize_or(Vec3::Y);
        Quat::from_mat3(&Mat3::from_cols(axes, y, axes.cross(y)))
    }

    /// Turns a node by `turn` in world space, around its own place.
    fn turn_in_world(&mut self, id: NodeId, turn: Quat) {
        let parent = self[id]
            .parent()
            .map_or(Quat::IDENTITY, |p| self.world_rotation(p));
        let node = &mut self[id];
        node.rotation = (parent.inverse() * turn * parent * node.rotation).normalize();
    }

    /// Moves a hand, a foot or a paw to a place in the world by bending the two bones above it. `end`
    /// is the bone at the end of the limb, and its parent and grandparent are the bones that turn.
    /// The knee or the elbow bends the way it bends now, or toward `bend` when that is given. `end`
    /// keeps its direction. A place that is too far away gets a straight limb toward it. Returns
    /// whether it was near enough.
    pub fn reach(&mut self, end: NodeId, target: Vec3, bend: Option<Vec3>) -> bool {
        let Some(lower) = self.get(end).and_then(crate::Node::parent) else {
            return false;
        };
        let Some(upper) = self[lower].parent() else {
            return false;
        };
        self.bend_limb([upper, lower, end], target, bend)
    }

    /// [`Scene::reach`] for limbs with more bones between those that turn.
    pub(crate) fn bend_limb(
        &mut self,
        [upper, lower, end]: [NodeId; 3],
        target: Vec3,
        bend: Option<Vec3>,
    ) -> bool {
        let direction = self.world_rotation(end);
        let place = |s: &Self, id: NodeId| s.world_position(id);
        let (a, b, c) = (place(self, upper), place(self, lower), place(self, end));
        let (long, short) = (a.distance(b), b.distance(c));
        let way = target - a;
        let most = (long + short) * 0.9999;
        let distance = way
            .length()
            .clamp((long - short).abs() * 1.0001 + 1e-6, most);
        let ahead = way.normalize_or((c - a).normalize_or(Vec3::NEG_Y));
        // The knee, off the straight line.
        let now = (c - a).normalize_or(ahead);
        let side = bend.map_or_else(
            || {
                // The bend turns along with the limb.
                Quat::from_rotation_arc(now, ahead) * ((b - a) - now * now.dot(b - a))
            },
            |bend| bend - a,
        );
        let side = side - ahead * ahead.dot(side);
        let side = side.normalize_or(ahead.any_orthonormal_vector());
        let along = (long * long - short * short + distance * distance) / (2.0 * distance);
        let off = (long * long - along * along).max(0.0).sqrt();
        let knee = a + ahead * along + side * off;
        let goal = a + ahead * distance;

        let from = (b - a).normalize_or(Vec3::Y);
        self.turn_in_world(
            upper,
            Quat::from_rotation_arc(from, (knee - a).normalize_or(from)),
        );
        let (b, c) = (place(self, lower), place(self, end));
        let from = (c - b).normalize_or(Vec3::Y);
        self.turn_in_world(
            lower,
            Quat::from_rotation_arc(from, (goal - b).normalize_or(from)),
        );
        let turned = self.world_rotation(end);
        self.turn_in_world(end, direction * turned.inverse());
        way.length() <= long + short
    }

    /// Turns a head or an eye toward a place in the world. `front` is the direction in which the
    /// node looks, in its own space. It turns by no more than `most` radians from where it looks
    /// now: 1.2 for a head, and 0.6 for an eye.
    pub fn look_at(&mut self, node: NodeId, target: Vec3, front: Vec3, most: f32) {
        let m = self.world_matrix(node);
        let now = m.transform_vector3(front).normalize_or(Vec3::Z);
        let to = (target - m.w_axis.truncate()).normalize_or(now);
        let turn = Quat::from_rotation_arc(now, to);
        let (axis, angle) = turn.to_axis_angle();
        self.turn_in_world(node, Quat::from_axis_angle(axis, angle.min(most.max(0.0))));
    }
}

/// The feet of a walk: when each one stands, so that it can stay on its place while the body moves
/// on. Without this, feet slide over the ground.
///
/// ```rust,ignore
/// // In the constructor. The clip walks on the spot, as clips for games do.
/// let feet = Feet::new(&model, clip, &["Foot.L", "Foot.R"]).unwrap();
///
/// // In render_frame:
/// let path = |t: f32| Mat4::from_translation(vec3(0.0, 0.0, feet.speed() * t));
/// let walker = model.add_to(&mut scene, None);
/// feet.walk(&mut scene, &walker, clip, time, path, |x, z| hill(x, z));
/// ```
#[derive(Debug, Clone)]
pub struct Feet {
    feet: Vec<Foot>,
    speed: f32,
    length: f32,
}

#[derive(Debug, Clone)]
struct Foot {
    node: NodeId,
    /// When it stands: the start in the clip and how long, in seconds.
    stands: Vec<(f32, f32)>,
    /// The height of the bone above the ground while the foot stands.
    height: f32,
    /// The place in the model for each step of the clip.
    places: Vec<Vec3>,
}

/// The steps in which a clip is looked at.
const LOOKS: usize = 120;

impl Feet {
    /// Finds out when the feet of a clip stand. `feet` are the names of the bones at their ends.
    /// `None` when the model has no such bones or the clip has no length.
    pub fn new(model: &Model, clip: &AnimationClip, feet: &[&str]) -> Option<Self> {
        let length = clip.duration;
        if length <= 0.0 || feet.is_empty() {
            return None;
        }
        let nodes: Vec<NodeId> =
            (feet.iter().map(|n| model.scene.find(n))).collect::<Option<_>>()?;
        let mut scene = model.scene.clone();
        let mut places = vec![Vec::with_capacity(LOOKS); nodes.len()];
        for i in 0..LOOKS {
            clip.apply(&mut scene, 0, length * i as f32 / LOOKS as f32, 1.0);
            let worlds = scene.world_matrices();
            for (list, node) in places.iter_mut().zip(&nodes) {
                list.push(worlds[node.index()].w_axis.truncate());
            }
        }
        let step = length / LOOKS as f32;
        // The feet that are low, and how they move there.
        let ways = |places: &[Vec3], down: &[bool]| -> Vec<Vec3> {
            (0..LOOKS)
                .filter(|&i| down[i] && down[(i + 1) % LOOKS])
                .map(|i| (places[(i + 1) % LOOKS] - places[i]).with_y(0.0) / step)
                .collect()
        };
        let low = |places: &[Vec3]| -> (f32, Vec<bool>) {
            let low = places.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let high = places.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
            (
                low,
                places
                    .iter()
                    .map(|p| p.y <= low + (high - low) * 0.18)
                    .collect(),
            )
        };
        let near: Vec<(f32, Vec<bool>)> = places.iter().map(|p| low(p)).collect();
        // A foot that stands moves back below the body. The middle one of all speeds is right also
        // when some of the low moments belong to the next step.
        let all: Vec<Vec3> = (places.iter().zip(&near))
            .flat_map(|(p, n)| ways(p, &n.1))
            .collect();
        let middle = |of: fn(&Vec3) -> f32| {
            let mut list: Vec<f32> = all.iter().map(of).collect();
            list.sort_by(f32::total_cmp);
            list.get(list.len() / 2).copied().unwrap_or(0.0)
        };
        let back = Vec3::new(middle(|v| v.x), 0.0, middle(|v| v.z));
        let (mut way, mut time) = (Vec3::ZERO, 0.0);
        let feet = (nodes.into_iter().zip(places).zip(near))
            .map(|((node, places), (height, low))| {
                let down: Vec<bool> = (0..LOOKS)
                    .map(|i| {
                        let (a, b) = ((i + LOOKS - 1) % LOOKS, (i + 1) % LOOKS);
                        let speed = (places[b] - places[a]) / (2.0 * step);
                        low[i] && speed.dot(back) >= 0.35 * back.length_squared()
                    })
                    .collect();
                for v in ways(&places, &down) {
                    (way, time) = (way + v * step, time + step);
                }
                Foot {
                    node,
                    stands: runs(&down, step),
                    height,
                    places,
                }
            })
            .collect();
        let way = way.with_y(0.0);
        Some(Self {
            feet,
            speed: if time > 0.0 { way.length() / time } else { 0.0 },
            length,
        })
    }

    /// How fast the body has to move so that the feet do not slide, in meters per second for the
    /// model at its own size.
    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// Plays the clip at `time` seconds, puts the model at `path(time)`, and keeps each foot where
    /// it came down, on the height `ground(x, z)`.
    pub fn walk(
        &self,
        scene: &mut Scene,
        model: &ModelInstance,
        clip: &AnimationClip,
        time: f32,
        path: impl Fn(f32) -> Mat4,
        ground: impl Fn(f32, f32) -> f32,
    ) {
        model.play(scene, clip, time);
        let now = path(time);
        let (scale, rotation, position) = now.to_scale_rotation_translation();
        let root = &mut scene[model.root];
        (root.scale, root.rotation, root.position) = (scale, rotation, position);
        for foot in &self.feet {
            let id = model.node(foot.node);
            let place = scene.world_position(id);
            // The ground lifts a foot that is in the air too.
            let own = now.transform_point3(foot.place(time.rem_euclid(self.length), self.length));
            let lift = ground(place.x, place.z) - position.y;
            let mut target = place + Vec3::Y * lift;
            let clock = time.rem_euclid(self.length);
            for &(start, long) in &foot.stands {
                let since = (clock - start).rem_euclid(self.length);
                if since >= long {
                    continue;
                }
                // Where it was in the middle of the time that it stands.
                let middle = time - since + long * 0.5;
                let then = foot.place((start + long * 0.5).rem_euclid(self.length), self.length);
                let mut stand = path(middle).transform_point3(then) + (place - own);
                stand.y = ground(stand.x, stand.z) + foot.height * scale.y;
                // It comes and goes softly.
                let edge = (long * 0.2).min(0.08);
                let part = (since.min(long - since) / edge).clamp(0.0, 1.0);
                let part = 0.5 - 0.5 * (part * PI).cos();
                target = target.lerp(stand, part);
            }
            scene.reach(id, target, None);
        }
    }
}

impl Foot {
    fn place(&self, time: f32, length: f32) -> Vec3 {
        let x = time / length * LOOKS as f32;
        let i = x as usize % LOOKS;
        self.places[i].lerp(self.places[(i + 1) % LOOKS], x.fract())
    }
}

/// The starts and the lengths of the times in which `down` is true. The end goes on at the start.
fn runs(down: &[bool], step: f32) -> Vec<(f32, f32)> {
    let n = down.len();
    if down.iter().all(|d| *d) {
        return vec![(0.0, n as f32 * step)];
    }
    (0..n)
        .filter(|&i| down[i] && !down[(i + n - 1) % n])
        .map(|i| {
            let long = (0..n).take_while(|k| down[(i + k) % n]).count();
            (i as f32 * step, long as f32 * step)
        })
        // A moment is no step.
        .filter(|(_, long)| *long > step * 4.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Channel, Interpolation, Keyframes, Node, vec3};

    /// A leg of two bones of 1 m that hangs down, bent a little forward, in a parent that is turned.
    fn leg() -> (Scene, [NodeId; 3]) {
        let mut scene = Scene::new();
        let hip = scene.add(Node::group().at(1.0, 2.0, 0.5).rotate_y(0.7).scaled(1.5));
        let upper = scene.add_to(hip, Node::group().rotate_x(-0.2));
        let lower = scene.add_to(upper, Node::group().at(0.0, -1.0, 0.0).rotate_x(0.4));
        let foot = scene.add_to(lower, Node::group().at(0.0, -1.0, 0.0).rotate_x(-0.2));
        (scene, [upper, lower, foot])
    }

    #[test]
    fn a_leg_reaches_its_target_and_keeps_its_foot_straight() {
        let (scene, [upper, lower, foot]) = leg();
        for target in [
            vec3(1.2, -0.3, 0.9),
            vec3(0.2, 0.4, 0.1),
            vec3(1.0, -0.5, 0.5),
        ] {
            let mut s = scene.clone();
            assert!(s.reach(foot, target, None));
            assert!(
                s.world_position(foot).distance(target) < 1e-3,
                "{}",
                s.world_position(foot)
            );
            // No bone got longer.
            let bone = s.world_position(upper).distance(s.world_position(lower));
            assert!((bone - 1.5).abs() < 1e-3);
            let (a, b) = (scene.world_rotation(foot), s.world_rotation(foot));
            assert!(a.dot(b).abs() > 0.9999);
            // The knee still bends forward.
            let forward = scene.world_rotation(upper) * Vec3::Z;
            let line = (s.world_position(upper) + s.world_position(foot)) * 0.5;
            assert!((s.world_position(lower) - line).dot(forward) > 0.0);
        }
        // Too far: straight toward it.
        let mut s = scene.clone();
        assert!(!s.reach(foot, vec3(1.0, -9.0, 0.5), None));
        assert!((s.world_position(foot) - vec3(1.0, -1.0, 0.5)).length() < 0.01);
        // To the side that is asked for.
        let mut s = scene.clone();
        s.reach(foot, vec3(1.0, 0.0, 0.5), Some(vec3(9.0, 1.0, 0.5)));
        assert!(s.world_position(lower).x > 1.5);
    }

    #[test]
    fn heads_turn_as_far_as_they_can() {
        let mut scene = Scene::new();
        let body = scene.add(Node::group().rotate_y(0.5).at(1.0, 0.0, 0.0));
        let head = scene.add_to(body, Node::group().at(0.0, 1.5, 0.0));
        let target = vec3(2.0, 1.2, 3.0);
        scene.look_at(head, target, Vec3::Z, 2.0);
        let front = |s: &Scene| s.world_matrix(head).transform_vector3(Vec3::Z).normalize();
        let to = (target - scene.world_position(head)).normalize();
        assert!(front(&scene).distance(to) < 1e-4);
        let before = front(&scene);
        scene.look_at(head, vec3(1.0, 1.5, -9.0), Vec3::Z, 0.4);
        assert!((front(&scene).angle_between(before) - 0.4).abs() < 1e-3);
    }

    /// A hip with two legs that walk on the spot: each foot goes back on the ground for half of the
    /// time, and forward through the air.
    fn walker() -> (Model, AnimationClip) {
        let mut scene = Scene::new();
        let hip = scene.add(Node::group().at(0.0, 1.9, 0.0));
        let mut channels = Vec::new();
        for (side, shift) in [("L", 0.0), ("R", 0.5)] {
            let x = if side == "L" { -0.2 } else { 0.2 };
            let upper = scene.add_to(hip, Node::group().at(x, 0.0, 0.0));
            let lower = scene.add_to(upper, Node::group().at(0.0, -1.0, 0.0));
            let foot = scene.add_to(
                lower,
                Node::group()
                    .at(0.0, -1.0, 0.0)
                    .named(&format!("Foot.{side}")),
            );
            let (mut times, mut turns) = (Vec::new(), [Vec::new(), Vec::new(), Vec::new()]);
            for i in 0..=60 {
                let t = i as f32 / 60.0;
                let phase = (t + shift).fract();
                // With a mistake in the speed of the foot, as real clips have.
                let (z, y) = if phase < 0.5 {
                    let p = phase * 2.0;
                    (0.4 - 0.8 * p + 0.05 * (p * 2.0 * PI).sin(), 0.0)
                } else {
                    let p = phase * 2.0 - 1.0;
                    (-0.4 + 0.8 * p, 0.25 * (p * PI).sin())
                };
                let mut pose = scene.clone();
                pose[lower].rotation = Quat::from_rotation_x(0.2);
                pose[upper].rotation = Quat::from_rotation_x(-0.1);
                pose.reach(foot, vec3(x, y, z), None);
                times.push(t);
                for (list, id) in turns.iter_mut().zip([upper, lower, foot]) {
                    list.push(pose[id].rotation);
                }
            }
            for (list, node) in turns.into_iter().zip([upper, lower, foot]) {
                channels.push(Channel {
                    node,
                    interpolation: Interpolation::Linear,
                    times: times.clone(),
                    keyframes: Keyframes::Rotation(list),
                });
            }
        }
        let clip = AnimationClip {
            name: "walk".into(),
            duration: 1.0,
            channels,
        };
        (Model::from_scene(scene, vec![clip.clone()]), clip)
    }

    #[test]
    fn feet_that_stand_do_not_slide() {
        let (model, clip) = walker();
        let feet = Feet::new(&model, &clip, &["Foot.L", "Foot.R"]).unwrap();
        // 0.8 m in half a second.
        assert!((feet.speed() - 1.6).abs() < 0.1, "{}", feet.speed());
        assert!(Feet::new(&model, &clip, &["Tail"]).is_none());
        let speed = feet.speed();
        let hill = |_: f32, z: f32| 0.05 * (z * 1.3).sin();
        let path = |t: f32| {
            let z = speed * t;
            Mat4::from_translation(vec3(0.0, hill(0.0, z), z))
        };
        let foot = model.scene.find("Foot.L").unwrap();
        let place = |t: f32, held: bool| {
            let mut scene = Scene::new();
            let walker = model.add_to(&mut scene, None);
            if held {
                feet.walk(&mut scene, &walker, &clip, t, path, hill);
            } else {
                walker.play(&mut scene, &clip, t);
                scene[walker.root].position = path(t).w_axis.truncate();
            }
            scene.world_position(walker.node(foot))
        };
        // The left foot stands in the first half of each second.
        let slide = |held: bool| {
            let at: Vec<Vec3> = (0..20)
                .map(|i| place(3.1 + 0.3 * i as f32 / 20.0, held))
                .collect();
            at.iter().map(|p| p.distance(at[10])).fold(0.0, f32::max)
        };
        assert!(slide(false) > 0.04, "{}", slide(false));
        assert!(slide(true) < 0.004, "{}", slide(true));
        let p = place(3.25, true);
        assert!((p.y - hill(p.x, p.z)).abs() < 0.01, "{p}");
        // No jumps when it leaves the ground and comes back.
        let mut last = place(2.0, true);
        for i in 1..200 {
            let now = place(2.0 + i as f32 / 200.0, true);
            assert!(now.distance(last) < 0.05, "{i}: {}", now.distance(last));
            last = now;
        }
    }
}
