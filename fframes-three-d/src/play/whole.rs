//! Moves of the whole body, in which it is not on its two feet: crawling, climbing, swimming, and
//! lying on a side. Hands, knees and feet have places in the world, and the body goes between them.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use glam::{Mat3, Quat, Vec3, vec3};

use super::actor::{Actor, Grip, Posture, SIDES};
use super::gait::{Spot, along, ease, rounded, turned, yaw_of};
use super::leap::{Face, Flight, Leap};
use super::touch::Torso;
use super::tricks::{Bears, Lifted, Stack, Stunt, Tower};
use super::{Play, Role};
use crate::{Geometry, Material, ModelInstance, Node, NodeId, Scene};

/// How someone swims, see [`Play::swim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stroke {
    /// One arm after the other over the water, about 1.1 m/s.
    Crawl,
    /// Both arms and both legs together, with the head up for each breath, about 0.8 m/s.
    Breast,
}

/// The side on which someone lies, see [`Play::roll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lying {
    Back,
    /// The left shoulder is down.
    Left,
    Right,
    Front,
}

/// A ladder to climb, see [`Play::climb`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ladder {
    foot: Vec3,
    top: Vec3,
    /// To where someone on it looks
    front: Vec3,
    rungs: usize,
}

/// How far the rails go on above the last rung, and how far they are from the middle.
const RAILS: f32 = 1.0;
const HALF: f32 = 0.23;

impl Ladder {
    /// A ladder from its foot on the ground to the edge of the floor above. `front` is to where people
    /// look who are on it: to the wall. It can lean to the wall, up to about 20 degrees.
    pub fn new(foot: Vec3, top: Vec3, front: Vec3) -> Self {
        let long = foot.distance(top).max(0.3);
        Self {
            foot,
            top,
            front: front.with_y(0.0).normalize_or(Vec3::NEG_Z),
            rungs: ((long / 0.28).round() as usize).max(1),
        }
    }

    /// The middle of a rung, from 0 on the ground. The last one is at the edge above.
    fn rung(&self, i: f32) -> Vec3 {
        self.foot + (self.top - self.foot) * (i / self.rungs as f32)
    }

    /// Adds the ladder to a set: rungs where hands and feet go, and rails that end 1 m above the edge.
    pub fn add_to(&self, set: &mut Scene, material: &Material) -> NodeId {
        let group = set.add(Node::group().named("ladder"));
        let way = (self.top - self.foot).normalize_or(Vec3::Y);
        let side = Vec3::Y.cross(self.front).normalize_or(Vec3::X);
        let mut bar = |a: Vec3, b: Vec3, thick: f32| {
            let g = Geometry::cylinder(thick, thick, a.distance(b), 16);
            let mut node = Node::mesh(g, material.clone()).with_position((a + b) * 0.5);
            node.rotation = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize_or(Vec3::Y));
            set.add_to(group, node.named("ladder bar"));
        };
        for x in [-HALF, HALF] {
            bar(
                self.foot + side * x,
                self.top + side * x + way * RAILS,
                0.02,
            );
        }
        // The edge is the last rung.
        for i in 1..self.rungs {
            let at = self.rung(i as f32);
            bar(at - side * HALF, at + side * HALF, 0.014);
        }
        group
    }
}

/// The end of an arm or a leg, in the world.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limb {
    /// The wrist or the ankle
    pub end: Vec3,
    /// Where the elbow or the knee points
    pub joint: Vec3,
    pub turn: Quat,
    /// How far the fingers are closed, or the toes bent
    pub bend: f32,
}

impl Limb {
    pub fn mix(self, to: Self, part: f32) -> Self {
        Self {
            end: self.end.lerp(to.end, part),
            joint: self.joint.lerp(to.joint, part),
            turn: self.turn.slerp(to.turn, part),
            bend: self.bend + (to.bend - self.bend) * part,
        }
    }
}

/// The whole body at a moment, in the world. All turns are from the rest of a character that looks to
/// +Z.
#[derive(Debug, Clone, Copy)]
pub(super) struct Frame {
    pub hips: Vec3,
    /// Of the hips, the spine, the chest and the head
    pub turns: [Quat; 4],
    pub hands: [Limb; 2],
    pub feet: [Limb; 2],
}

impl Frame {
    pub fn mix(self, to: Self, part: f32) -> Self {
        let both = |a: [Limb; 2], b: [Limb; 2]| [a[0].mix(b[0], part), a[1].mix(b[1], part)];
        let mut turns = self.turns;
        for (a, b) in turns.iter_mut().zip(to.turns) {
            *a = a.slerp(b, part);
        }
        Self {
            hips: self.hips.lerp(to.hips, part),
            turns,
            hands: both(self.hands, to.hands),
            feet: both(self.feet, to.feet),
        }
    }
}

/// Between poses at times. Hands and feet go up on their way.
pub(super) fn glide(keys: &[(f32, Frame)], time: f32) -> Frame {
    let i = keys.partition_point(|k| k.0 <= time);
    if i == 0 {
        return keys[0].1;
    }
    if i == keys.len() {
        return keys[i - 1].1;
    }
    let ((from, a), (to, b)) = (keys[i - 1], keys[i]);
    let x = (time - from) / (to - from);
    let mut now = a.mix(b, ease(x));
    let up = (x * PI).sin().powi(2);
    let lift = |now: &mut [Limb; 2], a: &[Limb; 2], b: &[Limb; 2]| {
        for k in 0..2 {
            let far = a[k].end.distance(b[k].end);
            now[k].end.y += up * (0.35 * far).min(0.12);
        }
    };
    lift(&mut now.hands, &a.hands, &b.hands);
    lift(&mut now.feet, &a.feet, &b.feet);
    now
}

/// Where a hand or a foot is on its way: it moves from one place to the next, and waits there.
#[derive(Debug, Clone, Default)]
pub(super) struct Track {
    /// The start and the end of each move, and from where to where
    moves: Vec<[f32; 4]>,
}

impl Track {
    /// The place, and how far it is raised, `0..1`.
    pub fn at(&self, time: f32) -> (f32, f32) {
        self.goes(time, 0.0)
    }

    /// As [`Track::at`], but it is raised before it goes on, and comes down after that. `wait` is the part
    /// of the time for each.
    pub fn goes(&self, time: f32, wait: f32) -> (f32, f32) {
        let i = self.moves.partition_point(|m| m[0] <= time);
        let Some(m) = i.checked_sub(1).map(|i| self.moves[i]) else {
            return (self.moves.first().map_or(0.0, |m| m[2]), 0.0);
        };
        let x = ((time - m[0]) / (m[1] - m[0])).clamp(0.0, 1.0);
        let goes = (m[3] - m[2]).abs() > 1e-4;
        let up = if goes { (x * PI).sin().powi(2) } else { 0.0 };
        let on = ease((x - wait) / (1.0 - 2.0 * wait));
        (m[2] + (m[3] - m[2]) * on, up)
    }
}

/// Four limbs that go along something, two and two: the left leg with the right arm.
#[derive(Debug, Clone)]
pub(super) struct Four {
    /// The left leg, the right leg, the left arm, the right arm
    pub tracks: [Track; 4],
    /// The seconds in which two of them move
    beat: f32,
    pub long: f32,
}

impl Four {
    /// Over `length`, with strides of `stride`. `whole` has all places at full numbers.
    pub fn new(length: f32, stride: f32, beat: f32, whole: bool) -> Self {
        let shift = if whole { 0.5 } else { 0.25 } * stride;
        let place = |pair: usize, i: usize| {
            if i == 0 {
                return 0.0;
            }
            let more = if whole {
                [-shift, 0.0][pair]
            } else {
                [-shift, shift][pair]
            };
            (i as f32 * stride + more).clamp(0.0, length)
        };
        let mut tracks: [Track; 4] = Default::default();
        let mut now = 0.0;
        let mut i = 0;
        while place(0, i) < length - 1e-4 || place(1, i) < length - 1e-4 {
            for pair in 0..2 {
                let (from, to) = (place(pair, i), place(pair, i + 1));
                // The hand is a moment before the leg.
                tracks[pair]
                    .moves
                    .push([now + 0.12 * beat, now + beat, from, to]);
                tracks[3 - pair]
                    .moves
                    .push([now, now + 0.86 * beat, from, to]);
                now += beat;
            }
            i += 1;
        }
        Self {
            tracks,
            beat,
            long: now,
        }
    }

    /// The middle of all limbs. It goes on evenly while two of them wait.
    pub fn body(&self, time: f32) -> f32 {
        let mut sum = 0.0;
        for k in -8..=8 {
            let time = time + k as f32 / 8.0 * self.beat;
            sum += self.tracks.iter().map(|t| t.at(time).0).sum::<f32>();
        }
        sum / (17.0 * 4.0)
    }
}

/// What the body does in a [`Bout`].
#[derive(Debug, Clone)]
pub(super) enum Kind {
    /// The way of the knees on the ground, with the lengths of its parts
    Crawl(Arc<(Vec<Vec3>, Vec<f32>)>, Four),
    Climb(Ladder, Four, bool),
    /// On the surface of water
    Swim(Arc<(Vec<Vec3>, Vec<f32>)>, Stroke, f32),
    /// Upright in deep water, with a look to this angle
    Tread(Vec3, f32),
    /// From one angle around the long axis to another, on a bed
    Roll(Spot, f32, f32),
    /// Through the air with both feet, or into water
    Flight(Arc<Flight>),
    /// A long step of a run
    Leap(Leap),
    /// On a tree or a rock, up or down
    Scale(Arc<Face>, Four, bool),
    /// Rolls, cartwheels, somersaults
    Trick(Arc<Stunt>),
    /// Below someone else
    Bears(Bears),
    /// On the back of someone, which is so deep
    Rides(Role, f32),
    /// Below and above in a lift
    Lifts(usize, Arc<Lifted>),
    Lifted(Arc<Lifted>),
    /// On a beam
    Balances,
    /// In a pyramid
    Stacks(Arc<Stack>),
    /// On the shoulders of someone, and the one below
    Towers(Tower),
    HoldsUp(Tower),
}

/// A time in which a move of the whole body has the pose.
#[derive(Debug, Clone)]
pub(super) struct Bout {
    pub start: f32,
    pub end: f32,
    /// How long it takes until it has the whole pose, and to give it back
    fades: (f32, f32),
    kind: Kind,
}

impl Bout {
    pub fn new(start: f32, end: f32, fades: (f32, f32), kind: Kind) -> Self {
        Self {
            start,
            end,
            fades,
            kind,
        }
    }

    fn share(&self, time: f32) -> f32 {
        if time < self.start || time > self.end {
            return 0.0;
        }
        let part = |x: f32, long: f32| if long > 0.0 { ease(x / long) } else { 1.0 };
        part(time - self.start, self.fades.0) * part(self.end - time, self.fades.1)
    }

    pub fn is_roll(&self) -> bool {
        matches!(self.kind, Kind::Roll(..))
    }

    /// The moments that are heard: when, how hard, and whether it is water.
    pub fn sounds(&self) -> Vec<(f32, f32, bool)> {
        let begin = self.start + self.fades.0;
        match &self.kind {
            Kind::Crawl(_, four) | Kind::Climb(_, four, false) | Kind::Scale(_, four, false) => {
                (four.tracks.iter())
                    .flat_map(|t| &t.moves)
                    .filter(|m| m[2] != m[3])
                    .map(|m| (begin + m[1], 0.16, false))
                    .collect()
            }
            Kind::Climb(_, four, true) | Kind::Scale(_, four, true) => (four.tracks.iter())
                .flat_map(|t| &t.moves)
                .filter(|m| m[2] != m[3])
                .map(|m| (begin + four.long - m[0], 0.16, false))
                .collect(),
            Kind::Swim(_, stroke, _) => {
                let (cycle, step) = match stroke {
                    Stroke::Crawl => (CRAWL, 0.5),
                    Stroke::Breast => (BREAST, 1.0),
                };
                let count = ((self.end - self.start) / (cycle * step)) as usize;
                (0..count)
                    .map(|i| (self.start + i as f32 * cycle * step, 0.3, true))
                    .collect()
            }
            Kind::Flight(f) if f.is_wet() => {
                let t = self.start + f.hits();
                let hard = if f.dives { 0.5 } else { 0.9 };
                vec![
                    (t, hard, true),
                    (t + 0.12, 0.6 * hard, true),
                    (t + 0.3, 0.3 * hard, true),
                ]
            }
            _ => Vec::new(),
        }
    }
}

/// The seconds of a cycle of both arms
const CRAWL: f32 = 1.5;
const BREAST: f32 = 1.9;

pub(super) fn axes(x: Vec3, y: Vec3) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

pub(super) fn sign(side: usize) -> f32 {
    if side == 0 { 1.0 } else { -1.0 }
}

/// A hand with the fingers to the front and the palm down.
pub(super) fn flat(side: usize) -> Quat {
    Quat::from_rotation_y(-sign(side) * FRAC_PI_2)
}

impl Actor {
    /// Whether the whole body does something else than to stand, walk or sit.
    pub fn is_busy(&self, time: f32) -> bool {
        self.bouts.iter().any(|b| b.share(time) > 0.02)
    }

    /// Whether it is on a wall or in the air, where nothing lies on the ground.
    pub fn is_busy_in_air(&self, time: f32) -> bool {
        let is_up = |b: &Bout| matches!(b.kind, Kind::Flight(_) | Kind::Leap(_) | Kind::Scale(..));
        self.bouts.iter().any(|b| is_up(b) && b.share(time) > 0.0)
    }

    /// Whether it does a trick, in which the head is not always above the rest.
    pub fn is_upside_down(&self, time: f32) -> bool {
        let is = |b: &Bout| matches!(b.kind, Kind::Trick(_)) && b.share(time) > 0.0;
        self.bouts.iter().any(is)
    }

    /// Whether it does what needs free height: a trick, or in the hands or on the back of others.
    pub fn needs_height(&self, time: f32) -> bool {
        let is = |b: &Bout| {
            matches!(
                b.kind,
                Kind::Trick(_) | Kind::Lifted(_) | Kind::Stacks(_) | Kind::Towers(_)
            )
        };
        (self.bouts.iter()).any(|b| is(b) && b.share(time) > 0.5)
    }

    /// Whether it is on the back or in the hands of someone at a time.
    pub fn rides_on(&self, role: Role, time: f32) -> bool {
        let is = |b: &Bout| match &b.kind {
            Kind::Rides(on, _) => *on == role,
            Kind::Towers(tower) => tower.below == role || tower.under.is_some_and(|u| u.0 == role),
            Kind::Lifted(plan) => plan.is_held_by(role),
            Kind::Stacks(stack) => stack.members.contains(&role),
            _ => false,
        };
        self.bouts.iter().any(|b| is(b) && b.share(time) > 0.0)
    }

    /// Whether it is on someone who is on someone else at some time.
    pub fn rides_high(&self) -> bool {
        let is = |b: &Bout| matches!(&b.kind, Kind::Towers(tower) if tower.under.is_some());
        self.bouts.iter().any(is)
    }

    /// Whether someone carries it at some time.
    pub fn rides_at_all(&self) -> bool {
        let is = |b: &Bout| matches!(b.kind, Kind::Rides(..) | Kind::Towers(_));
        self.bouts.iter().any(is)
    }

    /// How water draws the hair of someone who is in it.
    pub fn stream(&self, time: f32) -> Option<Vec3> {
        let bout = self.bouts.iter().rev().find(|b| b.share(time) > 0.3)?;
        match &bout.kind {
            Kind::Swim(line, ..) => {
                let length: f32 = line.1.iter().sum();
                let part = (time - bout.start) / (bout.end - bout.start).max(0.1);
                let yaw = along(&line.0, &line.1, part * length).1;
                Some(Quat::from_rotation_y(yaw) * Vec3::NEG_Z + Vec3::Y * 0.25)
            }
            Kind::Tread(..) => Some(Vec3::ZERO),
            _ => None,
        }
    }

    /// Puts the moves of the whole body over the pose that a scene has.
    pub fn whole(
        &self,
        scene: &mut Scene,
        at: &ModelInstance,
        time: f32,
        torso: impl Fn(Role) -> Option<Torso>,
    ) {
        let mut now: Option<Frame> = None;
        for bout in &self.bouts {
            let share = bout.share(time);
            if share <= 0.0 {
                continue;
            }
            let base = now.unwrap_or_else(|| self.capture(scene, at));
            let x = time - bout.start - bout.fades.0;
            let to = match &bout.kind {
                Kind::Crawl(line, four) => self.crawls(line, four, x),
                Kind::Climb(ladder, four, down) => {
                    let x = if *down { four.long - x } else { x };
                    self.climbs(ladder, four, x, *down)
                }
                Kind::Swim(line, stroke, speed) => {
                    let length: f32 = line.1.iter().sum();
                    // It gets faster, and slower at the end.
                    let long = (bout.end - bout.start).max(0.1);
                    let part = (time - bout.start) / long;
                    let even = length / long;
                    let s = part * length - even * 0.12 * (part * TAU).sin();
                    self.swims(line, *stroke, *speed, s, time - bout.start)
                }
                Kind::Tread(place, yaw) => self.treads(*place, *yaw, time),
                Kind::Flight(flight) => self.flies(flight, &base, time - bout.start),
                Kind::Leap(leap) => {
                    let part = (time - bout.start) / (bout.end - bout.start).max(1e-3);
                    self.leaps(&base, leap, part)
                }
                Kind::Scale(face, four, down) => {
                    let x = if *down { four.long - x } else { x };
                    self.scales(face, four, x, *down)
                }
                Kind::Trick(stunt) => self.tricks(stunt, time - bout.start),
                Kind::Bears(bears) => self.bears(&base, *bears, time),
                Kind::Lifts(who, plan) => self.lifts(&base, plan, *who, time),
                Kind::Lifted(plan) => self.lifted(plan, time),
                Kind::Balances => self.balances(&base, time),
                Kind::Stacks(stack) => stack.at(time),
                Kind::HoldsUp(tower) => self.holds_up(&base, tower, time),
                Kind::Towers(tower) => match torso(tower.below) {
                    Some(on) => {
                        let under = tower.under.and_then(|u| torso(u.0));
                        self.towers(&on, under, tower, time)
                    }
                    None => base,
                },
                Kind::Rides(role, back) => match torso(*role) {
                    Some(on) => self.rides(&on, *back),
                    None => base,
                },
                Kind::Roll(spot, from, to) => {
                    let part = ease((time - bout.start) / 1.4);
                    self.rolled(&base, *spot, from + (to - from) * part, time)
                }
            };
            // A roll knows by itself how much of it there is.
            let share = if bout.is_roll() { 1.0 } else { share };
            now = Some(base.mix(to, share));
        }
        if let Some(frame) = now {
            self.show(scene, at, &frame);
        }
    }

    /// The turn of a bone from its rest, in the world.
    fn turn_of(&self, scene: &Scene, at: &ModelInstance, bone: &str) -> Quat {
        let id = self.model.bone(at, bone).unwrap_or(at.root);
        let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
        let rest = self.model.rest_of(bone).unwrap_or_default();
        (turn * rest.inverse() * super::actor::axes(&self.model).inverse()).normalize()
    }

    fn capture(&self, scene: &Scene, at: &ModelInstance) -> Frame {
        let place = |bone: &str| {
            let id = self.model.bone(at, bone).unwrap_or(at.root);
            scene.world_position(id)
        };
        let limb = |side: usize, middle: &str, end: &str, bend: f32| {
            let name = |part: &str| format!("{}{part}", SIDES[side]);
            Limb {
                end: place(&name(end)),
                joint: place(&name(middle)),
                turn: self.turn_of(scene, at, &name(end)),
                bend,
            }
        };
        let chest = if self.model.bone(at, "chest").is_some() {
            "chest"
        } else {
            "spine"
        };
        Frame {
            hips: place("hips"),
            turns: ["hips", "spine", chest, "head"].map(|b| self.turn_of(scene, at, b)),
            hands: [0, 1].map(|s| limb(s, "LowerArm", "Hand", 0.28)),
            feet: [0, 1].map(|s| limb(s, "LowerLeg", "Foot", 0.0)),
        }
    }

    fn show(&self, scene: &mut Scene, at: &ModelInstance, frame: &Frame) {
        let root = scene
            .world_matrix(at.root)
            .to_scale_rotation_translation()
            .1;
        let root = (root * super::actor::axes(&self.model).inverse()).inverse();
        let [hips, spine, chest, head] = frame.turns.map(|q| (root * q).normalize());
        let turn = |scene: &mut Scene, bone: &str, q: Quat| self.model.aim(scene, at, bone, q);
        turn(scene, "hips", hips);
        turn(scene, "spine", spine);
        turn(scene, "chest", chest);
        turn(scene, "upperChest", chest);
        turn(scene, "neck", chest.slerp(head, 0.45));
        turn(scene, "head", head);
        if let Some(id) = self.model.bone(at, "hips") {
            self.move_to(scene, id, frame.hips);
        }
        for side in 0..2 {
            let name = |part: &str| format!("{}{part}", SIDES[side]);
            for (limb, parts) in [
                (frame.hands[side], ["UpperArm", "LowerArm", "Hand"]),
                (frame.feet[side], ["UpperLeg", "LowerLeg", "Foot"]),
            ] {
                let ids = parts.map(|p| self.model.bone(at, &name(p)));
                if let [Some(upper), Some(lower), Some(end)] = ids {
                    scene.bend_limb([upper, lower, end], limb.end, Some(limb.joint));
                }
                let turn = (root * limb.turn).normalize();
                self.model.aim(scene, at, &name(parts[2]), turn);
                if parts[2] == "Hand" {
                    self.close(scene, at, side, turn, limb.bend);
                } else {
                    let toes = turn * Quat::from_rotation_x(-limb.bend);
                    self.model.aim(scene, at, &name("Toes"), toes);
                }
            }
        }
    }

    /// On hands and knees.
    fn crawls(&self, line: &(Vec<Vec3>, Vec<f32>), four: &Four, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let on = |s: f32| {
            let (mut at, yaw) = along(&line.0, &line.1, s);
            let beyond = s - line.1.iter().sum::<f32>();
            if beyond > 0.0 {
                at += Quat::from_rotation_y(yaw) * Vec3::Z * beyond;
            }
            at.y = self.way.near(at);
            (at, yaw)
        };
        let s = four.body(time);
        // The body turns before it is around the corner.
        let yaw = {
            let (a, b) = (on(s).1, on(s + 0.3).1);
            a + turned(a, b) * 0.5
        };
        let world = Quat::from_rotation_y(yaw);
        let (middle, _) = on(s);
        let knees = [0, 1].map(|side| {
            let (s, up) = four.tracks[side].at(time);
            let (at, yaw) = on(s);
            let side = Quat::from_rotation_y(yaw) * Vec3::X * sign(side) * l.joint.x.abs() * 1.15;
            at + side + Vec3::Y * (0.055 + 0.035 * up) * scale
        });
        // Each hip is over its knee, as high as the thigh lets it, so that the hips roll.
        let highs = knees.map(|k| {
            let far = ((k - middle).dot(world * Vec3::Z)).abs().min(0.7 * l.thigh);
            k.y + (l.thigh * l.thigh - far * far).sqrt() * 0.985
        });
        let roll = (highs[0] - highs[1]) / (2.0 * l.joint.x.abs().max(0.04));
        let roll = roll.clamp(-0.22, 0.22);
        let high = f32::midpoint(highs[0], highs[1]);
        let shoulder = self.build.shoulder;
        let long = shoulder.y;
        let ahead = middle + world * Vec3::Z * long;
        let ground = self.way.near(ahead);
        let up = ((ground + 0.05 * scale + self.build.arm * 0.95 - high) / long).clamp(-0.35, 0.6);
        let pitch = FRAC_PI_2 - up.asin();
        let trunk = world * Quat::from_rotation_x(pitch);
        let hips_turn = world * Quat::from_rotation_z(roll) * Quat::from_rotation_x(pitch - 0.12);
        let chest =
            world * Quat::from_rotation_z(-0.6 * roll) * Quat::from_rotation_x(pitch + 0.06);
        let hips = middle.with_y(high) - hips_turn * (l.joint.with_x(0.0));
        let hands = [0, 1].map(|side| {
            let (s, up) = four.tracks[2 + side].at(time);
            let (at, yaw) = on(s + long * up_to(pitch) + 0.03 * scale);
            let turn = Quat::from_rotation_y(yaw);
            let out = turn * Vec3::X * sign(side) * (shoulder.x.abs() + 0.02 * scale);
            let end = at + out + Vec3::Y * (0.045 + 0.06 * up) * scale;
            let shoulder = hips + trunk * (shoulder * vec3(sign(side), 1.0, 1.0));
            Limb {
                end,
                joint: shoulder + turn * vec3(sign(side) * 0.35, -0.2, -0.45) * scale,
                turn: turn
                    * Quat::from_rotation_y(sign(side) * 0.12)
                    * flat(side)
                    * Quat::from_rotation_z(-sign(side) * 0.35 * up),
                bend: 0.06 + 0.2 * up,
            }
        });
        let feet = [0, 1].map(|side| {
            let knee = knees[side];
            let (_, yaw) = on(four.tracks[side].at(time).0);
            let turn = Quat::from_rotation_y(yaw);
            let ankle = knee - turn * Vec3::Z * l.shin * 0.99;
            let ankle = ankle.with_y(
                self.way.near(ankle) + 0.05 * scale + 0.3 * (knee.y - middle.y - 0.055 * scale),
            );
            Limb {
                end: ankle,
                joint: knee + (knee - (hips + ankle) * 0.5) * 0.5,
                turn: turn * Quat::from_rotation_x(PI * 0.97),
                bend: 0.0,
            }
        });
        let nod = 0.03 * (time * TAU * 0.5).sin();
        Frame {
            hips,
            turns: [
                hips_turn,
                trunk,
                chest,
                world * Quat::from_rotation_x(0.42 + nod),
            ],
            hands,
            feet,
        }
    }

    /// How far from the ladder the hips are.
    fn off(&self) -> f32 {
        0.36 * self.build.scale
    }

    fn climbs(&self, ladder: &Ladder, four: &Four, time: f32, down: bool) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = Quat::from_rotation_y(yaw_of(ladder.front));
        let step = ladder.rung(1.0) - ladder.rung(0.0);
        let s = four.body(time);
        let feet = [0, 1].map(|side| {
            let (i, up) = four.tracks[side].at(time);
            let x = world * Vec3::X * sign(side) * 0.11 * scale;
            // The ball of the foot is on the rung, or on the ground before it.
            let low = (1.0 - i).clamp(0.0, 1.0);
            let back = l.ball * (0.75 + 0.6 * low) + 0.1 * up * scale;
            let over = (0.016 * (1.0 - low) + 0.05 * up) * Vec3::Y;
            let turn = world * Quat::from_rotation_x(-0.1 * (1.0 - low) + 0.3 * up);
            let end = ladder.rung(i) + x - ladder.front * back + over + Vec3::Y * l.ankle.y;
            Limb {
                end,
                joint: Vec3::ZERO,
                turn: turn * Quat::from_rotation_y(sign(side) * 0.12),
                bend: 0.0,
            }
        });
        let middle = ladder.rung(s) - ladder.front * self.off();
        let mut high = middle.y + l.ankle.y + 0.8 * l.leg();
        for foot in &feet {
            let far = (foot.end - middle).with_y(0.0).length().min(0.6 * l.leg());
            let most = foot.end.y + ((0.985 * l.leg()).powi(2) - far * far).sqrt();
            high = super::actor::lower(high, most, 0.03 * scale);
        }
        let hips = middle.with_y(high) - Vec3::Y * l.joint.y;
        let sway = (four.tracks[0].at(time).1 - four.tracks[1].at(time).1) * -0.05;
        let lean = 0.1 + yaw_lean(step, ladder.front);
        let chest = world * Quat::from_rotation_z(sway) * Quat::from_rotation_x(lean);
        let shoulder = self.build.shoulder;
        // The rung before the face when both feet are on the ground
        let first = ((shoulder.y + l.hips + 0.04) / step.y.max(0.1)).round();
        let hands = [0, 1].map(|side| {
            let (i, up) = four.tracks[2 + side].at(time);
            let n = ladder.rungs as f32;
            let i = (i + first).min(n + (0.82 / step.length()).floor());
            let own = hips + chest * (shoulder * vec3(sign(side), 1.0, 1.0));
            // Above the edge the hands are on the rails.
            let rail = ease(i - n + 0.6);
            let x = world * Vec3::X * sign(side) * (0.13 * scale + (HALF - 0.13 * scale) * rail);
            let grip = Grip {
                wide: 0.016,
                deep: 0.016,
                is_both: false,
            };
            let palm = grip.offset(sign(side), scale);
            let over = axes(Vec3::Y * sign(side), Vec3::NEG_Z);
            let around = flat(side) * Quat::from_rotation_x(-FRAC_PI_2);
            let turn = world * over.slerp(around, rail);
            let place = ladder.rung(i) + x - ladder.front * 0.09 * up * scale;
            Limb {
                end: place - turn * palm,
                joint: own + world * vec3(sign(side) * 0.3, -0.5, -0.25) * scale,
                turn,
                bend: grip.bend() * (1.0 - 0.75 * up),
            }
        });
        let mut feet = feet;
        for (side, foot) in feet.iter_mut().enumerate() {
            // Knees go to the sides of the ladder.
            foot.joint =
                hips.lerp(foot.end, 0.5) + world * vec3(sign(side) * 0.5, 0.0, 0.6) * scale;
        }
        let look = if down { 0.35 } else { -0.3 };
        let chin = Quat::from_rotation_y(if down { 0.5 } else { 0.0 });
        Frame {
            hips,
            turns: [
                chest,
                chest,
                chest,
                world * chin * Quat::from_rotation_x(look),
            ],
            hands,
            feet,
        }
    }

    fn swims(
        &self,
        line: &(Vec<Vec3>, Vec<f32>),
        stroke: Stroke,
        speed: f32,
        s: f32,
        time: f32,
    ) -> Frame {
        let (l, scale, arm) = (&self.build.legs, self.build.scale, self.build.arm);
        let (at, yaw) = along(&line.0, &line.1, s);
        let next = along(&line.0, &line.1, s + 0.5).1;
        let world = Quat::from_rotation_y(yaw + turned(yaw, next) * 0.5);
        let cycle = match stroke {
            Stroke::Crawl => CRAWL,
            Stroke::Breast => BREAST,
        };
        let phase = time * speed.sqrt() / cycle;
        let shoulder = self.build.shoulder;
        let mut roll = 0.0;
        let (mut rise, mut look, mut aside) = (0.06, 1.2, 0.0);
        if stroke == Stroke::Crawl {
            // The side of the arm that comes over the water is up.
            roll = 0.5 * (TAU * (phase + 0.03)).sin();
            // One breath in a cycle, to the right
            let x = (phase + 0.32).rem_euclid(1.0);
            aside = -1.15 * (ease(x / 0.16) * ease((0.5 - x) / 0.16));
        } else {
            let x = phase.rem_euclid(1.0);
            let up = ease((x - 0.12) / 0.2) * ease((0.66 - x) / 0.22);
            rise += 0.34 * up;
            look -= 0.95 * up;
        }
        let deep = if stroke == Stroke::Crawl { 0.07 } else { 0.1 };
        let trunk = world * Quat::from_rotation_z(roll) * Quat::from_rotation_x(FRAC_PI_2 - rise);
        let hips_turn = world
            * Quat::from_rotation_z(0.6 * roll)
            * Quat::from_rotation_x(FRAC_PI_2 - 0.4 * rise);
        let hips = at - Vec3::Y * deep * scale;
        let hands = [0, 1].map(|side| {
            let own = hips + trunk * (shoulder * vec3(sign(side), 1.0, 1.0));
            // From the shoulder: to the outside, up, and to the front
            let (place, elbow, palm) = match stroke {
                Stroke::Crawl => {
                    let x = (phase + 0.5 * side as f32).rem_euclid(1.0);
                    crawl_arm(x)
                }
                Stroke::Breast => breast_arm(phase.rem_euclid(1.0)),
            };
            let out = |v: Vec3| world * (v * vec3(sign(side), 1.0, 1.0));
            let turn = world
                * Quat::from_rotation_z(-sign(side) * palm.1)
                * Quat::from_rotation_x(palm.0)
                * flat(side);
            Limb {
                end: own + out(place) * arm,
                joint: own + out(elbow) * arm,
                turn,
                bend: 0.08,
            }
        });
        let feet = [0, 1].map(|side| {
            let joint = hips + hips_turn * (l.joint * vec3(sign(side), 1.0, 1.0));
            let (place, knee, pitch, open) = match stroke {
                Stroke::Crawl => {
                    // Six kicks in a cycle
                    let kick = (TAU * (phase * 3.0 + 0.5 * side as f32)).sin();
                    let place = vec3(0.02, 0.02 + 0.13 * kick, -0.975);
                    (place, vec3(0.0, -0.5, -0.4), 2.75 + 0.2 * kick, 0.0)
                }
                Stroke::Breast => {
                    let x = phase.rem_euclid(1.0);
                    // The heels come to the hips, and go around and together again.
                    let bent = ease((x - 0.3) / 0.3) * (1.0 - ease((x - 0.62) / 0.24));
                    let wide = ease((x - 0.45) / 0.15) * (1.0 - ease((x - 0.74) / 0.16));
                    let place = vec3(
                        0.02 + 0.05 * bent + 0.26 * wide,
                        -0.03 + 0.1 * bent,
                        -0.98 + 0.45 * bent,
                    );
                    let pitch = 2.85 - 1.25 * bent;
                    (place, vec3(0.5 * bent, -0.5, -0.3), pitch, 0.7 * wide)
                }
            };
            let out = |v: Vec3| world * (v * vec3(sign(side), 1.0, 1.0)) * l.leg();
            Limb {
                end: joint + out(place),
                joint: joint + out(knee),
                turn: world
                    * Quat::from_rotation_y(-sign(side) * open)
                    * Quat::from_rotation_x(pitch),
                bend: 0.0,
            }
        });
        let head = world
            * Quat::from_rotation_z(0.0)
            * Quat::from_rotation_x(look)
            * Quat::from_rotation_y(aside + 0.4 * roll.min(0.0));
        Frame {
            hips,
            turns: [hips_turn, hips_turn.slerp(trunk, 0.5), trunk, head],
            hands,
            feet,
        }
    }

    /// Upright in deep water, with the head over it.
    fn treads(&self, place: Vec3, yaw: f32, time: f32) -> Frame {
        let (l, scale, arm) = (&self.build.legs, self.build.scale, self.build.arm);
        let world = Quat::from_rotation_y(yaw);
        let x = time * TAU / 1.7 + self.seed as f32;
        // The water is at the shoulders.
        let bob = 0.022 * (x * 1.0).sin() * scale;
        let hips = place - Vec3::Y * (self.build.shoulder.y + 0.02 * scale - bob);
        let lean = 0.12;
        let trunk = world * Quat::from_rotation_x(lean);
        let hands = [0, 1].map(|side| {
            let own = hips + trunk * (self.build.shoulder * vec3(sign(side), 1.0, 1.0));
            let out = |v: Vec3| world * (v * vec3(sign(side), 1.0, 1.0)) * arm;
            let sweep = x.sin();
            let place = vec3(
                0.45 + 0.3 * sweep,
                -0.3 - 0.05 * (2.0 * x).sin(),
                0.55 - 0.12 * sweep,
            );
            Limb {
                end: own + out(place),
                joint: own + out(vec3(0.7, -0.6, -0.2)),
                turn: world
                    * Quat::from_rotation_z(sign(side) * 0.45 * x.cos())
                    * Quat::from_rotation_y(sign(side) * 0.6)
                    * flat(side),
                bend: 0.1,
            }
        });
        let feet = [0, 1].map(|side| {
            // One leg after the other goes around, as an egg beater
            let x = x + PI * side as f32;
            let joint = hips + trunk * (l.joint * vec3(sign(side), 1.0, 1.0));
            let out = |v: Vec3| world * (v * vec3(sign(side), 1.0, 1.0)) * l.leg();
            let place = vec3(
                0.17 + 0.13 * x.cos(),
                -0.8 + 0.07 * x.sin(),
                0.02 - 0.17 * x.sin(),
            );
            Limb {
                end: joint + out(place),
                joint: joint + out(vec3(0.35, -0.3, 0.7)),
                turn: world
                    * Quat::from_rotation_y(sign(side) * 0.35)
                    * Quat::from_rotation_x(0.5 + 0.3 * x.cos()),
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [trunk, trunk, trunk, world * Quat::from_rotation_x(-0.08)],
            hands,
            feet,
        }
    }

    /// Lying, turned by an angle around the long axis: 0 is on the back, and below 0 the left side is
    /// down. `base` is how it lies on the back.
    fn rolled(&self, base: &Frame, spot: Spot, angle: f32, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = spot.turn();
        let bed = world * Quat::from_rotation_z(angle) * Quat::from_rotation_x(-FRAC_PI_2);
        let (up, over) = (angle.cos(), angle.sin().abs());
        let front = (-up).max(0.0);
        let shoulder = self.build.shoulder;
        let breath = 0.004 * (time * TAU * 0.22).sin() * scale;
        // On a side it lies on the shoulder.
        let side_high = (shoulder.x.abs() + 0.045 * scale).max(0.14 * scale);
        let chest_high = self.build.breast + 0.015 * scale;
        let low = 0.085 * scale * up.max(0.0) + chest_high * front;
        let hips = spot.at
            + Vec3::Y * (low + (side_high - low) * over * over + breath)
            + world * Vec3::Z * l.joint.y;
        let bends = over.powi(2);
        let is_under = |side: usize| (angle.sin() < 0.0) == (side == 0);
        let feet = [0, 1].map(|side| {
            let joint = hips + bed * (l.joint * vec3(sign(side), 1.0, 1.0));
            // Bent on a side, the upper leg more
            let hip = bends * if is_under(side) { 0.35 } else { 0.75 };
            let knee = bends * if is_under(side) { 0.75 } else { 1.25 };
            let way = |a: f32| bed * vec3(0.0, -a.cos(), a.sin());
            let knee_at = joint + way(hip) * l.thigh;
            let mut end = knee_at + way(hip - knee) * l.shin * 0.995;
            end.y = end.y.max(spot.at.y + 0.055 * scale);
            Limb {
                end,
                joint: knee_at + way(hip + FRAC_PI_2) * 0.4 * scale,
                turn: bed * Quat::from_rotation_x(knee - hip + 0.75 + 0.6 * front),
                bend: 0.0,
            }
        });
        let head_at = hips + bed * (Vec3::Y * self.trunk());
        let hands = [0, 1].map(|side| {
            let back = base.hands[side];
            let own = hips + bed * (shoulder * vec3(sign(side), 1.0, 1.0));
            let faces = (bed * Vec3::Z).with_y(0.0).normalize_or(world * Vec3::X);
            let to_head = world * Vec3::NEG_Z;
            let on = |p: Vec3, high: f32| p.with_y(spot.at.y + high * scale);
            // On a side: one hand before the face, and the other one on the bed before the breast
            let beside = if is_under(side) {
                let end = on(
                    head_at + faces * 0.28 * scale - to_head * 0.04 * scale,
                    0.05,
                );
                (
                    end,
                    on(own + faces * 0.3 * scale - to_head * 0.12 * scale, 0.03),
                )
            } else {
                let end = on(own + faces * 0.37 * scale + to_head * 0.02 * scale, 0.05);
                (end, own + faces * 0.25 * scale - to_head * 0.35 * scale)
            };
            let down = |fingers: Vec3| {
                let x = fingers * sign(side);
                axes(x, (Vec3::Y - x * x.y).normalize_or(Vec3::Y))
            };
            let beside = Limb {
                end: beside.0,
                joint: beside.1,
                turn: down((to_head + faces * 0.6).normalize()),
                bend: 0.3,
            };
            // On the front: beside the head
            let out = (own - hips)
                .reject_from_normalized(to_head)
                .with_y(0.0)
                .normalize_or(faces);
            let face_down = Limb {
                end: on(own + to_head * 0.2 * scale + out * 0.14 * scale, 0.045),
                joint: on(own + out * 0.4 * scale - to_head * 0.05 * scale, 0.05),
                turn: down((to_head - out * 0.35).normalize()),
                bend: 0.2,
            };
            let first = back.mix(beside, ease(over * 1.2 + front * 2.0));
            first.mix(face_down, ease(front * 1.15))
        });
        // Face down the head is turned to a side.
        let aside = if angle < 0.0 { 1.25 } else { -1.25 } * ease(front * 1.1);
        let head = bed
            * Quat::from_rotation_y(aside)
            * Quat::from_rotation_x(0.22 * up.max(0.0) + 0.12 * bends);
        let tilt = |part: f32| bed * Quat::from_rotation_x(0.16 * part * bends);
        let part = ease(turned(0.0, angle).abs() / 0.7);
        let to = Frame {
            hips,
            turns: [tilt(-0.5), tilt(0.3), tilt(1.0), head],
            hands,
            feet,
        };
        base.mix(to, part)
    }
}

/// How much of a length is level at a pitch.
fn up_to(pitch: f32) -> f32 {
    pitch.sin()
}

/// How far a ladder leans to its wall.
fn yaw_lean(step: Vec3, front: Vec3) -> f32 {
    (step.dot(front) / step.y.max(0.05)).atan()
}

/// An arm of the front crawl in arm lengths from the shoulder, its elbow, and how the palm is turned:
/// down with the fingers, and to the outside.
fn crawl_arm(x: f32) -> (Vec3, Vec3, (f32, f32)) {
    if x < 0.56 {
        // Under water from the front to the hip
        let a = ease(x / 0.56 * 0.92 + 0.04) * PI;
        let place = vec3(
            0.02 - 0.12 * a.sin() + 0.08 * (1.0 - a.cos()),
            -0.08 - 0.72 * a.sin(),
            0.93 * a.cos(),
        );
        (place, vec3(0.6, -0.2, 0.3 * a.cos()), (a * 0.85, 0.0))
    } else {
        // Over the water with a high elbow
        let y = (x - 0.56) / 0.44;
        let a = ease(y) * PI;
        let place = vec3(
            0.02 + 0.34 * a.sin() + 0.08 * (1.0 + a.cos()),
            -0.08 + 0.55 * a.sin(),
            -0.93 * a.cos() * (1.0 - 0.12 * a.sin()),
        );
        let turn = 0.85 * PI * (1.0 - ease(y * 1.25)) + 0.35 * a.sin();
        (place, vec3(0.55, 0.9, -0.1), (turn, 0.0))
    }
}

/// Both arms of the breast stroke.
fn breast_arm(x: f32) -> (Vec3, Vec3, (f32, f32)) {
    // Out, in before the breast, and to the front again
    let out = ease((x - 0.08) / 0.24) * (1.0 - ease((x - 0.3) / 0.18));
    let back = ease((x - 0.16) / 0.3) * (1.0 - ease((x - 0.52) / 0.26));
    let place = vec3(
        -0.12 + 0.62 * out - 0.02 * back,
        -0.1 - 0.28 * back - 0.05 * out,
        0.94 - 0.2 * out - 0.5 * back,
    );
    let elbow = vec3(0.7, -0.35 + 0.1 * out, 0.2);
    (place, elbow, (0.15 + 0.5 * out, 0.5 * out))
}

impl Play {
    /// Lets a move of the whole body begin. What it did before goes on until this one has the pose.
    pub(super) fn begin_bout(&mut self, role: Role, bout: Bout) {
        let bouts = &mut self.actor(role).bouts;
        if let Some(last) = bouts.last_mut()
            && last.end > bout.start
        {
            // A jump has the arms of what was before, until that has faded.
            let goes_on = bout.fades.0 == 0.0 && matches!(last.kind, Kind::Balances);
            if !goes_on {
                last.end = bout.start + bout.fades.0;
                last.fades.1 = 0.0;
            }
        }
        bouts.push(bout);
    }

    /// Whether someone is in deep water at the end of all that is planned.
    fn is_deep(&self, role: Role) -> bool {
        let last = self.actors[role.0].bouts.last();
        last.is_some_and(|b| matches!(b.kind, Kind::Tread(..)) && b.end == f32::MAX)
    }

    /// Goes down on hands and knees, crawls over these places, about 0.5 m/s, and stays on its knees at
    /// the last one. [`Play::stand`] gets it up. A child under a table, a cat to look for, a tunnel.
    pub fn crawl(&mut self, role: Role, time: f32, places: &[Vec3]) -> f32 {
        let start = self.actors[role.0].way.end().1;
        // Someone who is on the knees already crawls on, if it is not back.
        let last = self.actors[role.0].postures.last().copied();
        let ahead = places.iter().find(|p| p.distance(start.at) > 0.05);
        let goes_on = matches!(last, Some((_, _, Posture::Kneel(_))))
            && ahead.is_some_and(|p| (*p - start.at).with_y(0.0).dot(start.front()) > 0.3);
        let time = if goes_on {
            let end = self.actors[role.0].way.end().0;
            time.max(end).max(last.map_or(0.0, |l| l.1))
        } else {
            self.stand(role, time)
        };
        let Some(first) = places.iter().find(|p| p.distance(start.at) > 0.05) else {
            return time;
        };
        let (scale, knee) = {
            let b = &self.actors[role.0].build;
            let l = &b.legs;
            (b.scale, l.ankle.z + 2.0 * l.ball + l.shin * 0.99)
        };
        let ahead = (*first - start.at).with_y(0.0).normalize_or(Vec3::Z);
        let down = if goes_on {
            time
        } else {
            let time = self.actor(role).way.turn(time, yaw_of(ahead));
            self.kneel_here(role, time)
        };
        // The way of the knees, which are before the feet
        let start = self.actors[role.0].way.end().1;
        let line = rounded(start.at, places);
        let from = start.at + start.front() * knee;
        let mut points: Vec<Vec3> = vec![from];
        points.extend((line.iter().skip(1).copied()).filter(|p| {
            (*p - from).with_y(0.0).dot(start.front()) > 0.05 || p.distance(from) > knee * 1.2
        }));
        let last = [line[line.len().saturating_sub(2)], line[line.len() - 1]];
        let way = (last[1] - last[0]).with_y(0.0).normalize_or(start.front());
        points.push(last[1] + way * knee);
        points.dedup_by(|a, b| a.distance(*b) < 0.02);
        let lengths: Vec<f32> = points.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        let four = Four::new(length, 0.42 * scale, 0.42 * scale.sqrt(), false);
        let (rise, sink) = (0.8, 1.0);
        let begin = down + rise;
        let end = begin + four.long + sink;
        let mut keys = vec![(begin, start)];
        let count = (length / 0.2).ceil().max(1.0) as usize;
        for i in 1..=count {
            let time = begin + four.long * i as f32 / count as f32;
            let (at, yaw) = along(&points, &lengths, four.body(time - begin));
            let front = Quat::from_rotation_y(yaw) * Vec3::Z;
            let at = at - front * knee;
            keys.push((time, Spot { at, yaw }));
        }
        let goal = last[1];
        if let Some(key) = keys.last_mut() {
            key.1 = Spot {
                at: goal,
                yaw: yaw_of(way),
            };
        }
        self.actor(role).way.carried(&keys);
        self.begin_bout(
            role,
            Bout {
                start: down,
                end,
                fades: (rise, sink),
                kind: Kind::Crawl(Arc::new((points, lengths)), four),
            },
        );
        self.actor(role).way.rest(end);
        end
    }

    pub(super) fn kneel_here(&mut self, role: Role, time: f32) -> f32 {
        let actor = &self.actors[role.0];
        let spot = actor.way.end().1;
        let place = spot.at - spot.front() * actor.before_seat(Posture::Kneel(0.0));
        self.kneel(role, time, place, place + spot.front())
    }

    /// Goes to a ladder and climbs it: up, or down when it is above. At the end it stands on the floor
    /// there. From deep water it takes hold of the ladder where it is.
    pub fn climb(&mut self, role: Role, time: f32, ladder: &Ladder) -> f32 {
        let is_deep = self.is_deep(role);
        let off = self.actors[role.0].off();
        let now = self.actors[role.0].way.end().1.at;
        let down = !is_deep && (now.y - ladder.top.y).abs() < (now.y - ladder.foot.y).abs();
        let below = ladder.foot - ladder.front * (off + 0.02);
        let above = ladder.top + ladder.front * 0.4;
        let (from, to) = if down { (above, below) } else { (below, above) };
        let time = if is_deep {
            time.max(self.actors[role.0].way.end().0)
        } else {
            let time = self.stand(role, time);
            let time = if (now - from).with_y(0.0).length() > 0.03 {
                self.goes(role, time, &[from], 1.0)
            } else {
                time
            };
            self.actor(role).way.turn(time, yaw_of(ladder.front))
        };
        let four = Four::new(ladder.rungs as f32, 2.0, 0.52, true);
        let (take, leave) = (0.9, 0.9);
        let end = time + take + four.long + leave;
        let spot = |at: Vec3| Spot {
            at,
            yaw: yaw_of(ladder.front),
        };
        let to = to.with_y(if down { ladder.foot.y } else { ladder.top.y });
        self.actor(role).way.carried(&[
            (time + take, spot(from)),
            (time + take + four.long, spot(to)),
        ]);
        self.begin_bout(
            role,
            Bout {
                start: time,
                end,
                fades: (take, leave),
                kind: Kind::Climb(*ladder, four, down),
            },
        );
        self.actor(role).way.rest(end);
        end
    }

    /// Swims over these places, whose heights are that of the water. It begins where someone is, in the
    /// water up to the breast or deeper. At the end it stands where the water is not too deep, and else
    /// it stays there with the head over the water, until it swims on or takes a [`Ladder`].
    pub fn swim(&mut self, role: Role, time: f32, places: &[Vec3], stroke: Stroke) -> f32 {
        self.swim_at(role, time, places, stroke, 1.0)
    }

    /// [`Play::swim`] with a speed: 0.7 for a calm one, and 1.5 for a race.
    pub fn swim_at(
        &mut self,
        role: Role,
        time: f32,
        places: &[Vec3],
        stroke: Stroke,
        speed: f32,
    ) -> f32 {
        let Some(last) = places.last().copied() else {
            return time;
        };
        let speed = speed.clamp(0.5, 2.0);
        let is_deep = self.is_deep(role);
        let time = if is_deep {
            time.max(self.actors[role.0].way.end().0)
        } else {
            self.stand(role, time)
        };
        let start = self.actors[role.0].way.end().1;
        let from = start.at.with_y(last.y);
        let line = rounded(from, places);
        let ahead = yaw_of(line[1] - line[0]);
        let time = if is_deep {
            time
        } else {
            self.actor(role).way.turn(time, ahead)
        };
        let lengths: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        let pace = match stroke {
            Stroke::Crawl => 1.1,
            Stroke::Breast => 0.8,
        };
        let long = (length / (pace * speed)).max(1.6) + 0.8;
        let end = time + long;
        let yaw = along(&line, &lengths, length).1;
        let tall = self.actors[role.0].tall();
        let floor = (self.ground).between(last, f32::MIN, last.y);
        let depth = floor.map_or(f32::MAX, |y| last.y - y);
        let stands = depth < 0.76 * tall;
        let ground = if depth < 2.0 * tall {
            last.y - depth
        } else {
            last.y - tall
        };
        let spot = Spot {
            at: last.with_y(ground),
            yaw,
        };
        let mut keys = vec![(time + 0.05, start)];
        let count = (length / 0.5).ceil().max(1.0) as usize;
        for i in 1..count {
            let part = i as f32 / count as f32;
            let (at, yaw) = along(&line, &lengths, part * length);
            let y = start.at.y + (ground - start.at.y) * part;
            keys.push((
                time + part * long,
                Spot {
                    at: at.with_y(y),
                    yaw,
                },
            ));
        }
        keys.push((end, spot));
        self.actor(role).way.carried(&keys);
        let fade = 1.1;
        self.begin_bout(
            role,
            Bout {
                start: time,
                end: if stands { end + fade } else { end },
                fades: (fade, if stands { fade } else { 0.0 }),
                kind: Kind::Swim(Arc::new((line, lengths)), stroke, speed),
            },
        );
        if stands {
            self.actor(role).way.rest(end + fade);
            return end + fade;
        }
        self.tread(role, end - fade, last, yaw);
        end
    }

    pub(super) fn tread(&mut self, role: Role, time: f32, place: Vec3, yaw: f32) {
        let bout = Bout {
            start: time,
            end: f32::MAX,
            fades: (1.3, 0.0),
            kind: Kind::Tread(place, yaw),
        };
        self.begin_bout(role, bout);
    }

    /// Someone who is in deep water from the start of the play: upright, with the head over the water.
    /// `place` is on the surface.
    pub fn float(&mut self, role: Role, place: Vec3, toward: Vec3) {
        let tall = self.actors[role.0].tall();
        let yaw = yaw_of(toward - place);
        let spot = Spot {
            at: place - Vec3::Y * tall,
            yaw,
        };
        let actor = self.actor(role);
        actor.way.starts(spot);
        actor.bouts.clear();
        actor.bouts.push(Bout {
            start: -10.0,
            end: f32::MAX,
            fades: (0.0, 0.0),
            kind: Kind::Tread(place, yaw),
        });
    }

    /// Someone who lies turns to a side, to the front or back again. [`Play::stand`] turns to the back by
    /// itself first.
    pub fn roll(&mut self, role: Role, time: f32, side: Lying) -> f32 {
        let actor = &self.actors[role.0];
        let (Some(last), Posture::Lie(spot)) = (actor.postures.last(), actor.last_posture()) else {
            return time;
        };
        let (from, since) = match actor.bouts.last() {
            Some(b) if b.end == f32::MAX => match b.kind {
                Kind::Roll(_, _, to) => (to, b.start + 1.4),
                _ => (0.0, 0.0),
            },
            _ => (0.0, 0.0),
        };
        let time = time.max(last.1 - 0.4).max(since);
        let to = match side {
            Lying::Back => 0.0,
            Lying::Left => -FRAC_PI_2,
            Lying::Right => FRAC_PI_2,
            // Over the side on which it is
            Lying::Front if turned(0.0, from) > 0.0 => PI,
            Lying::Front => -PI,
        };
        // The short way around
        let to = from + turned(from, to);
        if (to - from).abs() < 1e-3 {
            return time;
        }
        let is_back = matches!(side, Lying::Back);
        let end = if is_back { time + 1.4 } else { f32::MAX };
        let bouts = &mut self.actor(role).bouts;
        if let Some(last) = bouts.last_mut()
            && last.end > time
        {
            last.end = time;
        }
        bouts.push(Bout {
            start: time,
            end,
            fades: (0.0, 0.0),
            kind: Kind::Roll(spot, from, to),
        });
        time + 1.4
    }

    /// Gets someone out of the moves that have no end. Returns when it is on its back, or as it was.
    pub(super) fn calm(&mut self, role: Role, time: f32) -> f32 {
        let last = self.actors[role.0].bouts.last();
        match last {
            Some(b) if b.end == f32::MAX && b.is_roll() => self.roll(role, time, Lying::Back),
            _ => time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_limbs_wait_while_the_others_move() {
        for (length, stride, whole) in [(2.0, 0.42, false), (9.0, 2.0, true), (0.3, 0.42, false)] {
            let four = Four::new(length, stride, 0.5, whole);
            let mut last = 0.0;
            for i in 0..=(four.long * 60.0) as usize {
                let t = i as f32 / 60.0;
                let up = four.tracks.iter().filter(|x| x.at(t).1 > 0.02).count();
                assert!(up <= 2, "{up} are in the air at {t}");
                let s = four.body(t);
                assert!(s >= last - 1e-4 && s <= length + 1e-3, "{s} after {last}");
                last = s;
            }
            for track in &four.tracks {
                assert_eq!(track.at(0.0).0, 0.0);
                assert!((track.at(four.long + 0.1).0 - length).abs() < 1e-3);
                if whole {
                    assert!(track.moves.iter().all(|m| m[3].fract() == 0.0));
                }
            }
        }
    }
}
