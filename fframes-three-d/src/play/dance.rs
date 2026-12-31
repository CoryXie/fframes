//! Dances that are written down count by count, and stage fights.

use std::sync::Arc;

use super::actor::{Goal, Grip, Posture};
use super::gait::Spot;
use super::touch::{Danced, Moves, Steps};
use super::{Dance, Hand, Look, Play, Role};
use crate::{Vec3, vec3};

/// A foot of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Foot {
    Left,
    Right,
}

/// Where an arm is at the end of a [`Count`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Arm {
    /// As before.
    #[default]
    Keep,
    Down,
    /// Down and out, half way to the side.
    Low,
    /// Out to the side, level.
    Side,
    /// Up and out.
    High,
    Up,
    Front,
    /// The hand on the hip.
    Hip,
    /// The forearm level before the chest.
    Chest,
    /// The hand at the side of the head.
    Head,
    /// Both together: the hands clap.
    Clap,
    /// Both together: crossed before the face, to block.
    Cross,
    /// A fist before the chin.
    Guard,
    /// A place from the shoulder: to the outside, up and to the front, where 1 is the length of the arm.
    To(Vec3),
}

impl Arm {
    /// The wrist from the shoulder in lengths of the arm, the way of the fingers, the way of the back
    /// of the hand, and how far the fingers are closed. +X is to the outside.
    pub(super) fn pose(self, shoulder: f32) -> (Vec3, Vec3, Vec3, f32) {
        let v = vec3;
        match self {
            Self::Keep | Self::Down => (v(0.14, -0.96, 0.06), Vec3::NEG_Y, Vec3::X, 0.3),
            Self::Low => (v(0.66, -0.7, 0.1), v(0.7, -0.7, 0.0), v(0.7, 0.7, 0.0), 0.1),
            Self::Side => (v(0.96, 0.02, 0.06), Vec3::X, Vec3::Y, 0.05),
            Self::High => (v(0.64, 0.7, 0.12), v(0.65, 0.75, 0.0), Vec3::NEG_Z, 0.05),
            Self::Up => (v(0.1, 0.96, 0.06), Vec3::Y, Vec3::X, 0.05),
            Self::Front => (v(0.0, 0.04, 0.96), Vec3::Z, Vec3::Y, 0.05),
            Self::Hip => (
                v(0.3, -0.7, 0.12),
                v(-0.6, -0.25, 0.75),
                v(0.75, 0.2, 0.6),
                0.5,
            ),
            Self::Chest => (v(-0.12, -0.28, 0.52), v(-1.0, 0.05, 0.1), Vec3::Z, 0.2),
            Self::Head => (
                v(0.12, 0.34, 0.16),
                v(-0.5, 0.86, 0.0),
                v(0.86, 0.5, 0.0),
                0.2,
            ),
            Self::Clap => (
                v(0.055 - shoulder, -0.12, 0.72),
                v(0.0, 0.6, 0.8),
                Vec3::X,
                0.08,
            ),
            Self::Cross => (
                v(-0.05 - shoulder, 0.22, 0.6),
                v(-0.45, 0.89, 0.0),
                Vec3::Z,
                0.9,
            ),
            Self::Guard => (
                v(-0.16, 0.05, 0.5),
                v(-0.25, 0.9, 0.35),
                v(0.6, -0.1, 0.8),
                1.25,
            ),
            Self::To(p) => {
                let p = p.clamp_length_max(0.97);
                let way = p.normalize_or(Vec3::NEG_Y);
                let back = if way.y.abs() > 0.8 { Vec3::X } else { Vec3::Y };
                (p, way, back, 0.1)
            }
        }
    }
}

/// A part of a dance, see [`Play::choreography`]. All that is given here is reached on its last beat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Count {
    beats: f32,
    feet: [Option<(Foot, f32, f32)>; 2],
    turn: Option<f32>,
    arms: [Arm; 2],
    moves: Moves,
    kick: Option<(Foot, f32)>,
}

impl Count {
    /// It takes so many beats. Without more, the body comes back to the middle, and arms and feet stay.
    pub fn new(beats: f32) -> Self {
        Self {
            beats: beats.max(0.25),
            feet: [None; 2],
            turn: None,
            arms: [Arm::Keep; 2],
            moves: Moves::default(),
            kick: None,
        }
    }

    pub fn left(mut self, arm: Arm) -> Self {
        self.arms[0] = arm;
        self
    }

    pub fn right(mut self, arm: Arm) -> Self {
        self.arms[1] = arm;
        self
    }

    pub fn arms(self, arm: Arm) -> Self {
        self.left(arm).right(arm)
    }

    /// Puts a foot where it is when the dancer stands `side` meters to the left and `front` meters to
    /// the front of the mark on which the dance began. With both feet at (0, 0) the dancer is back.
    /// Two steps in a count come one after the other.
    pub fn step(mut self, foot: Foot, side: f32, front: f32) -> Self {
        let i = usize::from(self.feet[0].is_some());
        self.feet[i] = Some((foot, side, front));
        self
    }

    /// The direction of the dancer in degrees to the left, from the start. Feet take it with their
    /// next step, so give steps for both, and not more than 90 degrees in a count.
    pub fn turn(mut self, degrees: f32) -> Self {
        self.turn = Some(degrees.to_radians());
        self
    }

    /// Bends the knees, in meters: 0.05 is a bounce, and 0.3 is deep.
    pub fn down(mut self, down: f32) -> Self {
        self.moves.down = down.clamp(0.0, 0.5);
        self
    }

    /// Leans to the front in degrees, or to the back below 0.
    pub fn lean(mut self, degrees: f32) -> Self {
        self.moves.lean = degrees.to_radians();
        self
    }

    /// Leans to the left in degrees, or to the right below 0.
    pub fn sway(mut self, degrees: f32) -> Self {
        self.moves.roll = degrees.to_radians();
        self
    }

    /// Turns the shoulders to the left against the hips, in degrees.
    pub fn twist(mut self, degrees: f32) -> Self {
        self.moves.twist = degrees.to_radians() * 0.5;
        self
    }

    /// Tilts the head, in degrees.
    pub fn tilt(mut self, degrees: f32) -> Self {
        self.moves.tilt = degrees.to_radians();
        self
    }

    /// Raises a foot to the front, so many meters above the ground, and puts it back. It takes two beats
    /// or more to look right.
    pub fn kick(mut self, foot: Foot, high: f32) -> Self {
        self.kick = Some((foot, high));
        self
    }

    /// The same with left and right exchanged.
    pub fn mirrored(&self) -> Self {
        let other = |f: Foot| match f {
            Foot::Left => Foot::Right,
            Foot::Right => Foot::Left,
        };
        let mut all = *self;
        all.arms.swap(0, 1);
        all.feet = self.feet.map(|f| f.map(|(f, x, z)| (other(f), -x, z)));
        all.turn = self.turn.map(|t| -t);
        all.kick = self.kick.map(|(f, high)| (other(f), high));
        all.moves.roll *= -1.0;
        all.moves.twist *= -1.0;
        all.moves.tilt *= -1.0;
        all
    }
}

impl Dance {
    /// The counts of dances that are made of counts, for eight or sixteen beats.
    pub(super) fn counts(self) -> Option<Vec<Count>> {
        use Arm::{Chest, Clap, Front, Head, High, Hip, Low, Side, Up};
        use Foot::{Left, Right};
        let c = || Count::new(1.0);
        let half = match self {
            // The hands go up to one side, and the feet go on slowly. A clap ends it.
            Self::Bon => vec![
                c().step(Right, 0.0, 0.18)
                    .left(High)
                    .right(Chest)
                    .sway(-4.0)
                    .tilt(-6.0)
                    .down(0.04),
                c().step(Right, 0.0, 0.0).left(High).right(Head).down(0.01),
                c().step(Left, 0.0, 0.18)
                    .left(Chest)
                    .right(High)
                    .sway(4.0)
                    .tilt(6.0)
                    .down(0.04),
                c().step(Left, 0.0, 0.0).left(Head).right(High).down(0.01),
                c().arms(Front).lean(8.0).down(0.05),
                c().arms(Low).down(0.01),
                c().arms(Clap).down(0.04),
                c().arms(Clap).lean(2.0),
            ],
            Self::Idol => vec![
                c().step(Right, -0.22, 0.0)
                    .right(High)
                    .left(Hip)
                    .sway(-6.0)
                    .down(0.05),
                c().step(Left, -0.22, 0.0).right(Chest).left(Hip).down(0.01),
                c().right(High).left(Hip).sway(-6.0).tilt(-8.0).down(0.05),
                c().arms(Chest).down(0.02),
                c().step(Left, 0.0, 0.1).arms(Side).twist(16.0).down(0.05),
                c().step(Right, 0.0, 0.1).arms(Head).twist(-16.0).down(0.03),
                c().step(Left, 0.0, 0.0)
                    .step(Right, 0.0, 0.0)
                    .arms(Up)
                    .down(0.0),
                c().arms(Clap).down(0.06).lean(4.0),
            ],
            _ => return None,
        };
        let other = half.iter().map(Count::mirrored);
        Some(half.iter().copied().chain(other).collect())
    }
}

/// An attack on a stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blow {
    /// The right fist to the face. It stops before it.
    Punch,
    /// The right foot to the belly.
    Kick,
}

/// What the other one does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reply {
    /// Flies back a step.
    Hit,
    /// Is hit and falls on the back at once, see [`Play::knock_down`].
    Fall,
    /// With both arms before the face.
    Block,
    /// Down and to the side.
    Dodge,
}

impl Play {
    /// Dances what is written down, count by count, with `bpm` beats in a minute. Repeat a list to dance
    /// longer: `phrase.repeat(4)`. Give two dancers the same list for a group, or `mirrored` counts.
    ///
    /// ```rust,ignore
    /// let phrase = [
    ///     Count::new(1.0).step(Foot::Right, -0.3, 0.0).arms(Arm::Side).down(0.06),
    ///     Count::new(1.0).step(Foot::Left, -0.3, 0.0).arms(Arm::Clap),
    ///     Count::new(1.0).step(Foot::Left, 0.0, 0.0).right(Arm::Up).left(Arm::Hip).sway(8.0),
    ///     Count::new(1.0).step(Foot::Right, 0.0, 0.0).arms(Arm::Down),
    /// ];
    /// let t = play.choreography(aoi, t, 120.0, &phrase.repeat(4));
    /// ```
    pub fn choreography(&mut self, role: Role, time: f32, bpm: f32, counts: &[Count]) -> f32 {
        let time = self.stand(role, time).max(self.actors[role.0].way.end().0);
        let beat = 60.0 / bpm.clamp(40.0, 220.0);
        let mark = self.mark(role);
        let mut now = time;
        let mut yaw = mark.yaw;
        let mut moves = Vec::new();
        for count in counts {
            let long = count.beats * beat;
            let end = now + long;
            if let Some(turn) = count.turn {
                yaw = mark.yaw + turn;
            }
            let actor = self.actor(role);
            let each = long / count.feet.iter().flatten().count().max(1) as f32;
            for (i, (foot, side, front)) in count.feet.iter().flatten().enumerate() {
                let spot = Spot {
                    at: mark.at + mark.turn() * vec3(*side, 0.0, *front),
                    yaw,
                };
                let lands = now + each * (i + 1) as f32;
                let quick = each.min(0.5);
                let side = usize::from(*foot == Foot::Right);
                actor.way.one(lands - quick, side, spot, quick);
            }
            if let Some((foot, high)) = count.kick {
                let spot = actor.way.end().1;
                let leg = actor.leg();
                let sign = if foot == Foot::Left { 1.0 } else { -1.0 };
                let high = high.clamp(0.05, 1.3 * leg);
                // As far to the front as the leg is long at this height
                let up = (leg - high).abs();
                let far = ((0.95 * leg).powi(2) - up * up).max(0.04).sqrt();
                let apex = spot.at + spot.turn() * vec3(sign * 0.07, high, far);
                actor
                    .way
                    .kick(now, usize::from(foot == Foot::Right), apex, long);
            }
            for (side, arm) in count.arms.iter().enumerate() {
                if *arm != Arm::Keep {
                    let quick = long.min(0.38);
                    let goal = Goal::Pose(*arm);
                    self.add_reach(role, side, end - quick, quick, goal, true, Grip::default());
                }
            }
            moves.push((end, count.moves));
            now = end;
        }
        for side in 0..2 {
            if matches!(self.actors[role.0].hands[side].last(), Some(r) if matches!(r.goal, Goal::Pose(_)))
            {
                self.release(role, side, now);
            }
        }
        self.actor(role).dances.push(Danced {
            start: time,
            end: now + 0.4,
            beat,
            steps: Steps::Counts(Arc::from(moves)),
        });
        now
    }

    /// Raises the fists, ready to fight, and looks at someone.
    pub fn guard(&mut self, role: Role, time: f32, other: Role) -> f32 {
        let time = self.stand(role, time);
        self.look(role, time, Look::Role(other));
        for side in 0..2 {
            self.add_reach(
                role,
                side,
                time,
                0.4,
                Goal::Pose(Arm::Guard),
                true,
                Grip::default(),
            );
        }
        time + 0.4
    }

    /// Lets the arms down again.
    pub fn at_ease(&mut self, role: Role, time: f32) -> f32 {
        let time = time.max(self.hands_free(role, Hand::Both));
        for side in 0..2 {
            self.release(role, side, time);
        }
        time + 0.6
    }

    /// `a` attacks `b` as on a stage: nobody is touched, and it looks as if. `a` goes to the right
    /// distance first. Call [`Play::guard`] for both before, and [`Play::knock_down`] after a last hit.
    pub fn strike(&mut self, a: Role, b: Role, time: f32, blow: Blow, reply: Reply) -> f32 {
        let (arm, leg) = (self.actors[a.0].arm(), self.actors[a.0].leg());
        let apart = match blow {
            Blow::Punch => arm + 0.3 * self.actors[a.0].scale(),
            Blow::Kick => leg + 0.22 * self.actors[b.0].scale(),
        };
        let (time, way) = self.meet(a, b, time, apart, 1.6);
        let time = time
            .max(self.hands_free(a, Hand::Both))
            .max(self.hands_free(b, Hand::Both));
        let guard = Goal::Pose(Arm::Guard);
        let none = Grip::default();
        let (hits, ends) = match blow {
            Blow::Punch => {
                let hits = self.add_reach(a, 1, time + 0.15, 0.17, Goal::Strike(b), true, none);
                self.actor(a).jolts.push((hits - 0.12, 0.0, -0.55));
                (
                    hits,
                    self.add_reach(a, 1, hits + 0.09, 0.3, guard, true, none),
                )
            }
            Blow::Kick => {
                let theirs = self.mark(b).at;
                let high = Vec3::Y * 1.3 * self.actors[b.0].leg().min(leg);
                let front = self.actors[b.0].breast() + 0.09;
                let apex = theirs + high + way * front;
                let ends = self.actor(a).way.kick(time + 0.1, 1, apex, 1.0);
                let hits = time + 0.1 + 0.496;
                self.actor(a).jolts.push((hits - 0.2, 0.0, 0.75));
                (hits, ends)
            }
        };
        let mut done = ends;
        match reply {
            Reply::Hit => {
                self.actor(b).jolts.push((hits - 0.02, 1.0, 1.0));
                let place = self.mark(b);
                let back = place.at - way * 0.28;
                done = done.max(self.actor(b).way.shift(hits + 0.02, back, place.yaw, 0.26));
                self.bangs.push((hits, 1.0));
            }
            Reply::Fall => {
                self.actor(b).jolts.push((hits - 0.02, 1.0, 0.8));
                self.bangs.push((hits, 1.0));
                done = done.max(self.falls(b, hits + 0.06));
            }
            Reply::Block => {
                // Against a foot both hands go down before the belly.
                let low = Arm::To(vec3(-0.16, -0.42, 0.62));
                let arms = if blow == Blow::Kick { low } else { Arm::Cross };
                for side in 0..2 {
                    let up = Goal::Pose(arms);
                    self.add_reach(b, side, hits - 0.24, 0.2, up, true, none);
                    done = done.max(self.add_reach(b, side, hits + 0.3, 0.3, guard, true, none));
                }
                self.actor(b).jolts.push((hits, 0.0, 0.3));
                self.bangs.push((hits, 0.6));
            }
            Reply::Dodge => {
                let low = Moves {
                    down: 0.16,
                    roll: 0.5,
                    lean: 0.12,
                    ..Moves::default()
                };
                let steps = [
                    (hits - 0.02, low),
                    (hits + 0.16, low),
                    (hits + 0.6, Moves::default()),
                ];
                self.actor(b).dances.push(Danced {
                    start: hits - 0.36,
                    end: hits + 0.7,
                    beat: 0.4,
                    steps: Steps::Counts(Arc::from(steps.to_vec())),
                });
                done = done.max(hits + 0.7);
            }
        }
        done
    }

    /// Falls on its back, for the end of a fight or a slip. [`Play::stand`] gets it up again.
    pub fn knock_down(&mut self, role: Role, time: f32) -> f32 {
        let time = self.stand(role, time);
        self.falls(role, time)
    }

    fn falls(&mut self, role: Role, time: f32) -> f32 {
        let time = time.max(self.actors[role.0].way.end().0);
        for side in 0..2 {
            // The arms fly out, and stay beside the body.
            let hands = &mut self.actor(role).hands[side];
            hands.retain(|r| r.start < time);
            if let Some(last) = hands.last_mut() {
                last.end = last.end.min(time);
            }
            self.add_reach(
                role,
                side,
                time,
                0.3,
                Goal::Pose(Arm::Low),
                true,
                Grip::default(),
            );
            self.release(role, side, time + 0.7);
        }
        let place = self.mark(role);
        let actor = self.actor(role);
        let behind = place.turn() * Vec3::NEG_Z * 0.5 * actor.leg();
        let there = Spot {
            at: place.at + behind,
            ..place
        };
        actor
            .postures
            .push((time, time + 0.62, Posture::Floor(0.0)));
        actor
            .postures
            .push((time + 0.62, time + 1.15, Posture::Lie(there)));
        self.bangs.push((time + 0.52, 1.0));
        self.bangs.push((time + 1.02, 0.7));
        time + 1.15
    }
}
