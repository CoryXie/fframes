//! A narrow beam to balance on.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec3, vec3};

use super::{Line, Stunt, Trick};
use crate::play::actor::Actor;
use crate::play::gait::{Sizes, Spot, ease, yaw_of};
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, sign};
use crate::play::{Hand, Play, Role};
use crate::{Geometry, Material, Node, NodeId, Scene};

/// A beam on two feet, see [`Play::balance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beam {
    /// The middle of its upper side at both ends
    from: Vec3,
    to: Vec3,
}

/// What someone does on a [`Beam`] besides walking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeamMove {
    /// A cartwheel along the beam. It needs 3.6 m of it.
    Cartwheel,
    /// A whole turn in the air to the front, with one foot before the other one. It needs 1.6 m of it.
    Somersault,
    /// A whole turn in the air to the back. It needs 1 m of it.
    Backflip,
    /// Turns around and walks the other way from here.
    Turn,
}

impl Beam {
    /// A beam between two places on the ground, so high: up to half a meter, or people do not get on it.
    pub fn new(from: Vec3, to: Vec3, high: f32) -> Self {
        let y = from.y.max(to.y) + high;
        Self {
            from: from.with_y(y),
            to: to.with_y(y),
        }
    }

    /// Adds the beam to a set that has its ground at a height. Do it before [`Play::new`].
    pub fn add_to(&self, set: &mut Scene, ground: f32, material: &Material) -> NodeId {
        let group = set.add(Node::group().named("beam"));
        let way = self.to - self.from;
        let turn = Quat::from_rotation_y(yaw_of(way.normalize_or(Vec3::Z)));
        let mut block = |size: Vec3, at: Vec3, name: &str| {
            let g = Geometry::cuboid(size.x, size.y, size.z);
            let mut node = Node::mesh(g, material.clone()).with_position(at);
            node.rotation = turn;
            set.add_to(group, node.named(name));
        };
        let middle = (self.from + self.to) * 0.5;
        let thick = 0.12f32.min(self.from.y - ground);
        let size = vec3(0.1, thick, way.length());
        block(size, middle - Vec3::Y * 0.5 * thick, "top");
        let tall = self.from.y - thick - ground;
        if tall > 0.02 {
            for x in [0.12, 0.88] {
                let at = self.from.lerp(self.to, x).with_y(ground + 0.5 * tall);
                block(vec3(0.34, tall, 0.07), at, "foot");
            }
        }
        group
    }
}

impl Actor {
    /// The arms to the sides, and the trunk against what the legs do.
    pub(in crate::play) fn balances(&self, base: &Frame, time: f32) -> Frame {
        let scale = self.build.scale;
        let mut to = *base;
        let front = (base.turns[2] * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let world = Quat::from_rotation_y(yaw_of(front));
        let side = world * Vec3::X;
        // To the leg that stands
        let [left, right] = base.feet.map(|f| f.end.y);
        let load = ((right - left) / (0.09 * scale)).clamp(-1.0, 1.0);
        let seed = self.seed as f32;
        let sway = 0.05 * (time * 2.3 + seed).sin() + 0.03 * (time * 3.9).sin();
        let roll = -0.06 * load + sway;
        let chest = world * Quat::from_rotation_z(roll) * Quat::from_rotation_x(0.03);
        to.turns[1] = world * Quat::from_rotation_z(0.5 * roll);
        to.turns[2] = chest;
        to.turns[3] = world * Quat::from_rotation_x(0.22);
        for (i, hand) in to.hands.iter_mut().enumerate() {
            let x = sign(i);
            let own = base.hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            let up = 0.05 - 2.2 * roll * x + 0.05 * (time * 1.7 + x + seed).sin();
            let way = (side * x + Vec3::Y * up + front * 0.1).normalize();
            *hand = Limb {
                end: own + way * self.build.arm * 0.965,
                joint: own + (side * x * 0.5 - Vec3::Y * 0.1 - front * 0.3) * scale,
                turn: axes(way * x, (Vec3::Y - way * way.y).normalize_or(Vec3::Y)),
                bend: 0.06,
            };
        }
        to
    }
}

impl Play {
    /// Gets on the nearer end of a beam, walks to the other end with the arms to the sides, and jumps down.
    /// The moves come one after the other on the way. Leave 0.8 m free at both ends.
    pub fn balance(&mut self, role: Role, time: f32, beam: &Beam, moves: &[BeamMove]) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role).at;
        let scale = self.actors[role.0].scale();
        let far = |p: Vec3| (p - start).with_y(0.0).length();
        let (from, to) = if far(beam.from) <= far(beam.to) {
            (beam.from, beam.to)
        } else {
            (beam.to, beam.from)
        };
        let long = from.distance(to);
        let along = (to - from).normalize_or(Vec3::Z);
        let yaw = yaw_of(along);
        let low = |play: &Self, p: Vec3| {
            let y = play.ground.between(p, f32::MIN, from.y - 0.05);
            p.with_y(y.unwrap_or(start.y))
        };
        let before = low(self, from - along * 0.42 * scale);
        let time = self.goes(role, time, &[before], 1.0);
        let time = self.actor(role).way.turn(time, yaw);
        self.actor(role).way.line = Some((from, along));
        let mut s = 0.24 * scale;
        let mut now = self.jump(role, time, from + along * s);
        // 1 to the end, and -1 back
        let mut way = 1.0f32;
        let mut begins = now - 0.25;
        let count = moves.len();
        for i in 0..=count {
            let next = moves.get(i).copied();
            let end = if way > 0.0 {
                long - 0.2 * scale
            } else {
                0.2 * scale
            };
            let left = (end - s) * way;
            let need = match next {
                Some(BeamMove::Cartwheel) => 3.3 * scale,
                Some(BeamMove::Somersault) => 1.0 * scale,
                _ => 0.0,
            };
            let fits = left > need;
            // The way is shared by all moves that come.
            let goes = match next {
                None => left,
                Some(BeamMove::Cartwheel | BeamMove::Somersault | BeamMove::Backflip) => {
                    (left - need).clamp(0.0, 0.7 * scale)
                }
                Some(BeamMove::Turn) => 0.6 * left,
            };
            if goes > 0.1 {
                let steps = (goes / (0.42 * scale)).ceil();
                let spots: Vec<Spot> = (1..=steps as usize)
                    .map(|k| Spot {
                        at: from + along * (s + way * goes * k as f32 / steps),
                        yaw: if way > 0.0 { yaw } else { yaw + PI },
                    })
                    .collect();
                now = self.actor(role).way.steps(now, &spots, 0.62, i % 2);
                s += way * goes;
            }
            match next {
                Some(BeamMove::Turn) => {
                    way = -way;
                    let to = if way > 0.0 { yaw } else { yaw + PI };
                    now = self.actor(role).way.turn(now, to);
                }
                Some(BeamMove::Cartwheel) if fits => {
                    // With the left side ahead
                    let ahead = if way > 0.0 { yaw } else { yaw + PI };
                    now = self.actor(role).way.turn(now, ahead - FRAC_PI_2);
                    self.balancing(role, begins, now + 0.2);
                    let spot = self.mark(role);
                    let mut stunt = Stunt::plan(Trick::Cartwheel(Hand::Left), spot);
                    stunt.line = Some(Line::Side);
                    now = self.perform_stunt(role, now + 0.1, stunt);
                    begins = now - 0.25;
                    s = (self.mark(role).at - from).dot(along);
                    now = self.actor(role).way.turn(now + 0.1, ahead);
                }
                Some(BeamMove::Somersault | BeamMove::Backflip) if fits => {
                    self.balancing(role, begins, now + 0.3);
                    let trick = if next == Some(BeamMove::Somersault) {
                        Trick::Somersault
                    } else {
                        Trick::Backflip
                    };
                    let mut stunt = Stunt::plan(trick, self.mark(role));
                    stunt.line = Some(Line::Front);
                    now = self.perform_stunt(role, now + 0.2, stunt);
                    begins = now - 0.3;
                    s = (self.mark(role).at - from).dot(along);
                    now += 0.3;
                }
                _ => {}
            }
        }
        self.balancing(role, begins, now + 0.3);
        self.actor(role).way.line = None;
        let on = from + along * s;
        let down = low(self, on + along * way * 0.75 * scale);
        self.jump(role, now + 0.1, down)
    }

    fn balancing(&mut self, role: Role, from: f32, to: f32) {
        let bout = Bout::new(from, to.max(from + 0.5), (0.4, 0.3), Kind::Balances);
        self.begin_bout(role, bout);
    }
}

/// How far a foot is before the middle when both stand on a line.
pub(in crate::play) fn stagger(sizes: &Sizes) -> f32 {
    0.15 * sizes.leg()
}

/// How far a foot of a body at a spot has to go to the side to be on a line.
pub(in crate::play) fn to_line(at: Vec3, (from, along): (Vec3, Vec3)) -> Vec3 {
    let off = (at - from).with_y(0.0);
    along * off.dot(along) - off
}

/// The part of a step in which a foot goes around the other one, `0..1`.
pub(in crate::play) fn around(x: f32) -> f32 {
    ease(2.0 * x) * ease(2.0 - 2.0 * x)
}
