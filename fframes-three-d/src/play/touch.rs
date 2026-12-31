//! What two people do together with their hands and bodies, and dances.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use super::actor::{Goal, Grip, Reach};
use super::gait::{Spot, ease, yaw_of};
use super::{Hand, Held, Play, Posture, Role};
use crate::{Model, ModelInstance, NodeId, Object, Quat, Scene, Vec3, vec3};

/// A dance without a motion file, see [`Play::dance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dance {
    /// From side to side with bent arms, as people do at a party.
    Groove,
    /// The same steps with arms that go up on the beat.
    Cheer,
    /// The slow dance of Japanese summer festivals, about 100 beats in a minute.
    Bon,
    /// Poses on each beat, as pop groups dance.
    Idol,
}

/// The breast of someone, for the hands of others.
#[derive(Debug, Clone, Copy)]
pub(super) struct Torso {
    pub at: Vec3,
    /// From the axes of the actor, with its left at +X
    pub turn: Quat,
    pub scale: f32,
}

/// How two hands meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Join {
    /// Up and down in front of both.
    Shake,
    /// Hanging between two people who go side by side.
    Hang,
    /// Low between two people who look at each other.
    Facing,
    /// High at the side.
    Waltz,
}

/// What the body does in a dance at a time.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct Moves {
    /// How much of it there is, `0..1`
    pub part: f32,
    pub down: f32,
    pub twist: f32,
    pub tilt: f32,
    pub lean: f32,
    /// To the left side
    pub roll: f32,
    /// For each arm: 0 hangs and 1 is up, how far it is in front, and the bend of the elbow
    pub arms: [(f32, f32, f32); 2],
}

/// A dance of an actor.
#[derive(Debug, Clone)]
pub(super) struct Danced {
    pub start: f32,
    pub end: f32,
    /// The length of a beat
    pub beat: f32,
    pub steps: Steps,
}

#[derive(Debug, Clone)]
pub(super) enum Steps {
    Dance(Dance),
    Waltz,
    /// What the body does at the end of each count
    Counts(Arc<[(f32, Moves)]>),
}

impl Danced {
    pub fn at(&self, time: f32) -> Moves {
        let part = ease((time - self.start) / 0.4) * ease((self.end - time) / 0.4);
        if part <= 0.0 {
            return Moves::default();
        }
        let beat = (time - self.start) / self.beat;
        // The knees give on each beat.
        let bounce = (0.5 + 0.5 * (beat * TAU).cos()).powi(2);
        let side = (beat * PI * 0.5).sin();
        let dance = match &self.steps {
            Steps::Dance(dance) => *dance,
            Steps::Waltz => {
                let first = (0.5 + 0.5 * (beat * TAU / 3.0).cos()).powi(2);
                return Moves {
                    part,
                    down: 0.028 * first,
                    tilt: 0.05 * (beat * TAU / 6.0).sin(),
                    ..Moves::default()
                };
            }
            Steps::Counts(counts) => {
                let i = counts.partition_point(|c| c.0 <= time);
                let rest = (self.start, Moves::default());
                let before = i.checked_sub(1).map_or(rest, |i| counts[i]);
                let next = counts
                    .get(i)
                    .copied()
                    .unwrap_or((self.end, Moves::default()));
                let quick = (next.0 - before.0).clamp(0.01, 0.4);
                let x = ease((time - next.0 + quick) / quick);
                let mix = |f: fn(&Moves) -> f32| f(&before.1) + (f(&next.1) - f(&before.1)) * x;
                return Moves {
                    part: ease((time - self.start) / 0.2) * ease((self.end - time) / 0.3),
                    down: mix(|m| m.down),
                    twist: mix(|m| m.twist),
                    tilt: mix(|m| m.tilt),
                    lean: mix(|m| m.lean),
                    roll: mix(|m| m.roll),
                    arms: [(0.0, 0.05, 0.25); 2],
                };
            }
        };
        let arm = |sign: f32| {
            let swing = (beat * PI).sin() * sign;
            match dance {
                Dance::Groove => (0.08, 0.35 + 0.4 * swing, 1.5 - 0.3 * swing),
                Dance::Cheer => {
                    // Both up for four beats, then one after the other
                    let turns = ease(((beat / 8.0).fract() - 0.45) * 10.0)
                        * ease((1.0 - (beat / 8.0).fract()) * 10.0);
                    let both = 0.72 + 0.2 * (beat * TAU).cos();
                    let single = 0.45 + 0.45 * swing;
                    let up = both + (single - both) * turns;
                    (up, 0.25, 0.9 - 0.6 * up)
                }
                Dance::Bon | Dance::Idol => (0.0, 0.05, 0.25),
            }
        };
        Moves {
            part,
            down: 0.045 * bounce,
            twist: 0.16 * side,
            tilt: 0.09 * side,
            arms: [arm(1.0), arm(-1.0)],
            ..Moves::default()
        }
    }
}

/// The part of a body that a vertex of a character belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    /// With the legs and the skirt
    Body,
    /// With the hair
    Head,
    Arm(usize),
}

/// The part of each vertex of each skinned mesh, by the strongest bone.
pub(super) fn parts(model: &Model, scene: &Scene, at: &ModelInstance) -> Vec<(NodeId, Vec<Part>)> {
    let bone = |name: &str| model.bone(at, name);
    let mut starts: Vec<(NodeId, Part)> = Vec::new();
    for (side, name) in ["left", "right"].into_iter().enumerate() {
        for bone in [
            bone(&format!("{name}Shoulder")),
            bone(&format!("{name}UpperArm")),
        ] {
            starts.extend(bone.map(|b| (b, Part::Arm(side))));
        }
    }
    for name in ["neck", "head"] {
        starts.extend(bone(name).map(|b| (b, Part::Head)));
    }
    let part = |id: NodeId| {
        let mut now = Some(id);
        while let Some(id) = now {
            if let Some((_, part)) = starts.iter().find(|s| s.0 == id) {
                return *part;
            }
            now = scene[id].parent();
        }
        Part::Body
    };
    let mut all = Vec::new();
    for id in scene.descendants(at.root) {
        let Object::Mesh(mesh) = &scene[id].object else {
            continue;
        };
        let (Some(skin), Some(weights)) = (&mesh.skin, &mesh.geometry.skin) else {
            continue;
        };
        let joints: Vec<Part> = skin.joints.iter().map(|j| part(*j)).collect();
        let list = (weights.joints.iter().zip(&weights.weights))
            .map(|(j, w)| {
                let strong = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
                joints
                    .get(usize::from(j[strong]))
                    .copied()
                    .unwrap_or(Part::Body)
            })
            .collect();
        all.push((id, list));
    }
    all
}

impl Play {
    /// Both hands of two people get together at a time: the reaches that lead there.
    fn join(&mut self, role: Role, side: usize, with: Role, kind: Join, time: f32, long: f32) {
        let grip = Grip::touch();
        let goal = Goal::Join { with, kind };
        self.add_reach(role, side, time, long, goal, true, grip);
    }

    pub(super) fn release(&mut self, role: Role, side: usize, time: f32) -> f32 {
        self.add_reach(role, side, time, 0.6, Goal::Rest, false, Grip::default())
    }

    /// Where someone stands at the end of all that is planned.
    pub(super) fn mark(&self, role: Role) -> Spot {
        self.actors[role.0].way.end().1
    }

    /// Brings two people together, `apart` meters from middle to middle, and lets them look at each
    /// other. `a` goes to `b`. Returns when both stand, and the direction from `b` to `a`.
    pub(super) fn meet(
        &mut self,
        a: Role,
        b: Role,
        time: f32,
        apart: f32,
        speed: f32,
    ) -> (f32, Vec3) {
        let time = self.stand(a, time).max(self.stand(b, time));
        let (from, to) = (self.mark(a), self.mark(b));
        let way = (from.at - to.at).with_y(0.0);
        let way = way.normalize_or(to.front());
        let turned = self.turn(b, time, to.at + way);
        let far = (from.at - to.at).with_y(0.0).length();
        let there = if (far - apart).abs() < 0.04 {
            time
        } else if far > apart {
            let mark = to.at + way * apart;
            self.actor(a).way.walk(time, &[mark], speed)
        } else {
            let mark = to.at + way * apart;
            self.actor(a).way.shift(time, mark, from.yaw, 0.5)
        };
        let there = self.actor(a).way.turn(there, yaw_of(-way));
        (there.max(turned), way)
    }

    /// `a` goes to `b`, and they shake hands.
    pub fn shake_hands(&mut self, a: Role, b: Role, time: f32) -> f32 {
        let size = self.actors[a.0].scale() + self.actors[b.0].scale();
        let (time, _) = self.meet(a, b, time, 0.42 * size, 1.0);
        let mut end = time;
        for (one, other) in [(a, b), (b, a)] {
            self.look(one, time - 0.3, super::Look::Role(other));
            self.join(one, 1, other, Join::Shake, time, 0.6);
            end = self.release(one, 1, time + 2.2);
        }
        end
    }

    /// `a` goes to `b`, and they hold each other for some seconds. Then `a` goes one step back.
    pub fn hug(&mut self, a: Role, b: Role, time: f32, seconds: f32) -> f32 {
        let deep: f32 = [a, b].map(|r| self.actors[r.0].breast()).iter().sum();
        let (time, way) = self.meet(a, b, time, deep + 0.42, 1.0);
        // Both are a bit to their right, so that the heads get past each other.
        let place = self.mark(b);
        let size = f32::midpoint(self.actors[a.0].scale(), self.actors[b.0].scale());
        let side = Vec3::Y.cross(way) * 0.11 * size;
        let near = place.at + way * (deep + 0.015) + side;
        let there = self.actor(a).way.shift(time, near, yaw_of(-way), 0.42);
        let closed = there + 0.35;
        let opens = closed + seconds.max(0.5);
        for (one, other) in [(a, b), (b, a)] {
            for hand in 0..2 {
                let none = Grip::default();
                self.add_reach(one, hand, time, 0.5, Goal::Open, false, none);
                self.add_reach(one, hand, there - 0.25, 0.6, Goal::Back(other), true, none);
                self.add_reach(one, hand, opens, 0.5, Goal::Open, false, none);
                self.release(one, hand, opens + 0.5);
            }
            self.actor(one).hugs.push((there - 0.2, opens + 0.3));
            self.actor(one).touches.push((time, opens + 1.2, other));
        }
        let back = place.at + way * (deep + 0.5);
        self.actor(a)
            .way
            .shift(opens + 0.35, back, yaw_of(-way), 0.45)
            .max(opens + 1.1)
    }

    /// Two people hold hands from now until a time, standing or on the way. Let both go side by side,
    /// about 0.5 m apart, with walks that begin at the same time.
    pub fn hold_hands(&mut self, a: Role, b: Role, time: f32, until: f32) -> f32 {
        let [one, other] = [a, b].map(|r| self.actors[r.0].way.middle(time + 0.6).spot);
        let from = |s: Spot, to: Spot| s.turn().inverse() * (to.at - s.at);
        let (p, q) = (from(one, other), from(other, one));
        let is_facing = p.z.abs() > p.x.abs() && q.z.abs() > q.x.abs();
        let (kind, sides) = if is_facing {
            (Join::Facing, [1, 0])
        } else {
            let side = |x: f32| usize::from(x < 0.0);
            (Join::Hang, [side(p.x), side(q.x)])
        };
        let mut end = until;
        for (role, with, side) in [(a, b, sides[0]), (b, a, sides[1])] {
            self.join(role, side, with, kind, time, 0.6);
            end = self.release(role, side, until);
        }
        end
    }

    /// Gives the thing in a hand to someone who is near, about 0.8 m away.
    pub fn give(&mut self, from: Role, time: f32, hand: Hand, to: Role, with: Hand) -> f32 {
        let holds = |p: &super::Prop| matches!(p.states.last(), Some((_, Held::By(r, h))) if (*r, *h) == (from, hand));
        let Some(i) = self.props.iter().position(holds) else {
            return time;
        };
        let time = time
            .max(self.hands_free(from, hand))
            .max(self.hands_free(to, with));
        let place = {
            let middle = |r: Role| self.actors[r.0].hands_at(time + 0.9);
            (middle(from) + middle(to)) * 0.5
        };
        let grip = |play: &Self, role: Role, hand: Hand| {
            play.props[i].grip(play.actors[role.0].way.middle(time).spot, hand)
        };
        let (gives, takes) = (grip(self, from, hand), grip(self, to, with));
        let mut there = time;
        for side in hand.sides() {
            there = self.add_reach(from, side, time, 0.9, Goal::At(place), true, gives);
        }
        for side in with.sides() {
            self.add_reach(to, side, time + 0.15, 0.75, Goal::At(place), true, takes);
        }
        let has = there + 0.2;
        self.props[i].states.push((has, Held::By(to, with)));
        for side in hand.sides() {
            self.release(from, side, has + 0.15);
        }
        let mut end = has;
        for side in with.sides() {
            let own = Goal::Own(super::Place::Chest);
            end = self.add_reach(to, side, has + 0.2, 0.7, own, true, takes);
        }
        end
    }

    /// Dances on the spot for some seconds, with `bpm` beats in a minute: 90 is slow and 125 is a party.
    /// It needs half a meter of room on each side. For your own dances there is
    /// [`Play::choreography`].
    pub fn dance(&mut self, role: Role, time: f32, seconds: f32, dance: Dance, bpm: f32) -> f32 {
        if let Some(counts) = dance.counts() {
            let long = counts.len() as f32 * 60.0 / bpm.clamp(40.0, 220.0);
            let times = (seconds / long).round().max(1.0) as usize;
            return self.choreography(role, time, bpm, &counts.repeat(times));
        }
        let time = self.stand(role, time);
        let beat = 60.0 / bpm.clamp(50.0, 180.0);
        let place = self.mark(role);
        let side = place.turn() * Vec3::NEG_X * 0.26 * self.actors[role.0].scale();
        let count = (seconds / (beat * 4.0)).round().max(1.0) as usize;
        let mut now = time;
        let way = &mut self.actor(role).way;
        for _ in 0..count {
            // One foot goes to the side and the other one follows, and back.
            for (to, first) in [(place.at + side, 1), (place.at, 0)] {
                let spot = Spot { at: to, ..place };
                now = way.steps(now, &[spot], beat, first);
            }
        }
        self.actor(role).dances.push(Danced {
            start: time,
            end: now,
            beat,
            steps: Steps::Dance(dance),
        });
        now
    }

    /// `a` goes to `b`, and they dance a slow waltz: they turn around each other in a circle of about
    /// 2 m. `a` leads. `bpm` is about 90.
    pub fn waltz(&mut self, a: Role, b: Role, time: f32, seconds: f32, bpm: f32) -> f32 {
        let deep: f32 = [a, b].map(|r| self.actors[r.0].breast()).iter().sum();
        let apart = deep + 0.13;
        let (time, way) = self.meet(a, b, time, apart, 1.0);
        let beat = 60.0 / bpm.clamp(50.0, 180.0);
        for (one, other, sides) in [(a, b, [0, 1]), (b, a, [1, 0])] {
            self.join(one, sides[0], other, Join::Waltz, time, 0.8);
            let goal = if one == a {
                Goal::Blade(other)
            } else {
                Goal::Shoulder(other)
            };
            self.add_reach(one, sides[1], time, 0.8, goal, true, Grip::default());
        }
        let start = time + 0.9;
        let count = ((seconds / (beat * 3.0)).round().max(1.0) * 3.0) as usize;
        let middle = self.mark(b).at + way * apart * 0.5;
        let angle = yaw_of(way);
        // The circle begins where they stand.
        let hub = middle - Quat::from_rotation_y(angle) * Vec3::X * 0.5;
        let mut end = start;
        for (role, sign, first) in [(a, 1.0, 0), (b, -1.0, 1)] {
            let spots: Vec<Spot> = (1..=count)
                .map(|i| {
                    let i = i as f32;
                    let around = Quat::from_rotation_y(angle + i * 0.2) * Vec3::X * 0.5;
                    let own = angle + i * 0.42;
                    let out = Quat::from_rotation_y(own) * Vec3::Z * sign;
                    let at = hub + around + out * apart * 0.5;
                    Spot {
                        at,
                        yaw: yaw_of(-out),
                    }
                })
                .collect();
            end = self.actor(role).way.steps(start, &spots, beat, first);
            self.actor(role).dances.push(Danced {
                start,
                end,
                beat,
                steps: Steps::Waltz,
            });
        }
        for (one, other) in [(a, b), (b, a)] {
            for side in 0..2 {
                self.release(one, side, end);
            }
            self.actor(one).touches.push((time - 0.5, end + 0.6, other));
        }
        end + 0.6
    }

    /// When the hands have done all that is planned for them.
    pub(super) fn hands_free(&self, role: Role, hand: Hand) -> f32 {
        let hands = &self.actors[role.0].hands;
        let ends = hand.sides().filter_map(|s| hands[s].last());
        ends.map(|r: &Reach| r.end).fold(0.0, f32::max)
    }

    /// Adds what a hand does next, not before it is free.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_reach(
        &mut self,
        role: Role,
        side: usize,
        time: f32,
        long: f32,
        goal: Goal,
        holds: bool,
        grip: Grip,
    ) -> f32 {
        let list = &mut self.actor(role).hands[side];
        let start = time.max(list.last().map_or(0.0, |r| r.end));
        let end = start + long;
        list.push(Reach {
            start,
            end,
            goal,
            holds,
            grip,
        });
        end
    }

    /// The same for one or both hands, at the same time.
    pub(super) fn reach(
        &mut self,
        role: Role,
        hand: Hand,
        time: f32,
        long: f32,
        goal: Goal,
        grip: Grip,
    ) -> f32 {
        let time = time.max(self.hands_free(role, hand));
        let holds = !matches!(goal, Goal::Rest);
        for side in hand.sides() {
            self.add_reach(role, side, time, long, goal, holds, grip);
        }
        time + long
    }
}

impl super::Actor {
    /// Where the hands of someone are who gives something, in the world.
    fn hands_at(&self, time: f32) -> Vec3 {
        let spot = self.way.middle(time).spot;
        let low = if self.stands(time) { 0.0 } else { 1.0 };
        let hips = self.seat(self.last_posture());
        let high = if low > 0.0 {
            hips.y
        } else {
            self.seat(Posture::Stand).y
        };
        spot.at + spot.turn() * vec3(0.0, high + 0.2 * self.scale(), hips.z * low)
    }
}
