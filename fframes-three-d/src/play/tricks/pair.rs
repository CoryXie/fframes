//! Moves of two people in which one is on the other: over a back, and on a back.

use glam::{Quat, Vec3, vec3};

use super::{Hold, Pose, Script, Stunt};
use crate::play::actor::Actor;
use crate::play::gait::{Spot, ease, yaw_of};
use crate::play::touch::Torso;
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, flat, sign};
use crate::play::{Look, Play, Role};

/// What the one below does.
#[derive(Debug, Clone, Copy)]
pub(in crate::play) enum Bears {
    /// Bends down with the hands on the knees.
    Bends,
    /// Holds the legs of someone on the back. Down at the start and at the end, for so many seconds.
    Carries(f32, f32),
}

impl Actor {
    /// Puts what the one below does over how it stands or walks.
    pub(in crate::play) fn bears(&self, base: &Frame, bears: Bears, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let mut to = *base;
        let front = base.turns[0] * Vec3::Z;
        let world = Quat::from_rotation_y(yaw_of(front.with_y(0.0).normalize_or(Vec3::Z)));
        let (down, lean) = match bears {
            Bears::Bends => (0.13 * l.leg(), 1.25),
            Bears::Carries(start, end) => {
                let low = (1.0 - ease((time - start) / 0.9)).max(ease((time - end) / 0.9));
                (0.05 * l.leg() + 0.24 * l.leg() * low, 0.3 + 0.22 * low)
            }
        };
        let turn = |part: f32| world * Quat::from_rotation_x(lean * part);
        let hips = turn(if matches!(bears, Bears::Bends) {
            0.8
        } else {
            0.5
        });
        let chest = turn(1.0);
        to.hips += Vec3::NEG_Y * down - world * Vec3::Z * (0.3 * down + 0.1 * lean * scale);
        let look = match bears {
            Bears::Bends => 1.0,
            Bears::Carries(..) => 0.12,
        };
        to.turns = [hips, turn(0.9), chest, world * Quat::from_rotation_x(look)];
        for side in 0..2 {
            let x = sign(side);
            to.feet[side].joint =
                to.hips.lerp(to.feet[side].end, 0.5) + world * vec3(0.12 * x, 0.0, 0.6) * scale;
            let root = to.hips + hips * (l.joint * vec3(x, 1.0, 1.0));
            let own = to.hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            to.hands[side] = match bears {
                Bears::Bends => {
                    // On the thighs, right over the knees
                    let foot = to.feet[side].end;
                    let far = root.distance(foot).min(0.995 * (l.thigh + l.shin));
                    let along = (l.thigh * l.thigh + far * far - l.shin * l.shin) / (2.0 * far);
                    let out = (l.thigh * l.thigh - along * along).max(0.0).sqrt();
                    let way = (foot - root).normalize_or(Vec3::NEG_Y);
                    let bend = (world * Vec3::Z)
                        .reject_from_normalized(way)
                        .normalize_or(front);
                    let knee = root + way * along + bend * out;
                    Limb {
                        end: knee.lerp(root, 0.3) + (bend * 0.085 + Vec3::Y * 0.02) * scale,
                        joint: own + world * vec3(x * 0.6, -0.2, -0.1) * scale,
                        turn: world * Quat::from_rotation_x(0.9) * flat(side),
                        bend: 0.35,
                    }
                }
                Bears::Carries(..) => Limb {
                    // Under the thighs of who is on the back
                    end: to.hips
                        + chest
                            * vec3(
                                x * (l.joint.x.abs() + 0.15 * scale),
                                -0.01 * scale,
                                0.02 * scale,
                            ),
                    joint: own + world * vec3(x * 0.45, -0.35, -0.5) * scale,
                    turn: chest * Quat::from_rotation_z(x * 2.5) * flat(side),
                    bend: 0.45,
                },
            };
        }
        to
    }

    /// On the back of someone whose breast is there.
    pub(in crate::play) fn rides(&self, on: &Torso, back: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let own = on.turn * Quat::from_rotation_x(0.12);
        let breast = self.build.breast;
        let behind = back.max(0.1 * on.scale) + breast + 0.05 * scale;
        let hips = on.at + on.turn * vec3(0.03 * scale, -0.04 * scale - 0.06 * on.scale, -behind);
        let hands = [0, 1].map(|side| {
            let x = sign(side);
            // Over the shoulders, and together before the breast
            let end = on.at + on.turn * (vec3(x * 0.08, 0.11, 0.13) * on.scale);
            let fingers = vec3(-x * 0.55, -0.75, 0.1).normalize() * x;
            let palm = vec3(0.0, 0.1, 1.0);
            let palm = palm.reject_from_normalized(fingers).normalize();
            Limb {
                end,
                joint: on.at + on.turn * vec3(x * 0.42, 0.12, 0.02) * on.scale,
                turn: on.turn * axes(fingers, palm),
                bend: 0.35,
            }
        });
        let wide = l.joint.x.abs() + 0.17 * on.scale;
        let feet = [0, 1].map(|side| {
            let x = sign(side);
            let joint = hips + own * (l.joint * vec3(x, 1.0, 1.0));
            // The knees are beside the hips of the other one.
            let out = (wide - l.joint.x.abs()) / l.thigh;
            let way = vec3(x * out, -0.18, (1.0 - out * out - 0.03).max(0.1).sqrt());
            let knee = joint + on.turn * way.normalize() * l.thigh;
            let shin = on.turn * vec3(-x * 0.06, -0.95, -0.12).normalize();
            Limb {
                end: knee + shin * l.shin * 0.99,
                joint: knee + (knee - joint) * 0.3 + Vec3::Y * 0.1,
                turn: on.turn * Quat::from_rotation_x(0.75),
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [
                own * Quat::from_rotation_x(-0.15),
                own,
                own,
                on.turn * Quat::from_rotation_y(-0.25) * Quat::from_rotation_x(0.02),
            ],
            hands,
            feet,
        }
    }
}

impl Stunt {
    /// Over a back that is so high, `far` to the other side.
    fn over(spot: Spot, far: f32, back: [Vec3; 2]) -> Self {
        let hold = Self::hold;
        let mut s = Script::new();
        let mut stunt = Self::empty(spot);
        stunt.far = far;
        let (up, air) = (0.6, 0.6);
        let down = up + air;
        s.at(0.36, |p| {
            (p.angle, p.curl) = (0.45, 0.1);
            p.legs(0.4, 0.4);
            (p.leg, p.raise, p.look) = ([0.72; 2], [-0.6; 2], -0.3);
        })
        .at(up, |p| {
            (p.angle, p.curl) = (0.42, 0.1);
            p.legs(-0.28, -0.28);
            (p.leg, p.raise, p.open) = ([0.995; 2], [1.5; 2], [0.1; 2]);
        })
        .at(up + 0.2, |p| {
            (p.angle, p.curl) = (0.85, 0.15);
            (p.flex, p.wide, p.leg) = ([0.95; 2], [0.85; 2], [0.97; 2]);
            (p.raise, p.look) = ([1.2; 2], -0.5);
        })
        .at(up + 0.36, |p| {
            p.angle = 0.45;
            (p.flex, p.wide) = ([1.0; 2], [0.95; 2]);
            p.raise = [0.7; 2];
        })
        .at(down, |p| {
            (p.angle, p.curl, p.look) = (0.05, 0.1, -0.1);
            (p.flex, p.wide, p.leg) = ([0.33; 2], [0.05; 2], [0.95; 2]);
            (p.raise, p.open) = ([0.9; 2], [0.35; 2]);
        })
        .at(down + 0.2, |p| {
            (p.angle, p.curl) = (0.45, 0.15);
            p.flex = [0.75; 2];
            (p.leg, p.wide, p.raise) = ([0.7; 2], [0.0; 2], [1.2; 2]);
        })
        .at(down + 0.8, |p| *p = Pose::STAND);
        for (time, leg) in [
            (up - 0.04, 0.9),
            (up + 0.04, 1.06),
            (down - 0.04, 1.05),
            (down + 0.06, 0.82),
        ] {
            s.leg(time, leg);
        }
        stunt.holds = vec![
            hold(0, 0.0, up),
            hold(1, 0.0, up),
            hold(0, down, 9.0),
            hold(1, down, 9.0),
        ];
        for (side, place) in back.into_iter().enumerate() {
            stunt.holds.push(Hold {
                place,
                is_given: true,
                ..hold(2 + side, up + 0.14, up + 0.3)
            });
        }
        stunt.air = Some((up, down));
        stunt.keys = s.0;
        stunt
    }
}

impl Play {
    /// `below` bends down with the hands on the knees, and `a` runs up and goes over the back with
    /// straddled legs. Leave 1.2 m free behind `below`. They stand back to back at the end. Show it from
    /// the side.
    pub fn leapfrog(&mut self, a: Role, below: Role, time: f32) -> f32 {
        let time = self.stand(a, time).max(self.stand(below, time));
        let (from, place) = (self.mark(a), self.mark(below));
        let way = (place.at - from.at).with_y(0.0).normalize_or(from.front());
        // With the side or the back to who comes, as it is nearer
        let turned = self.turn(below, time, place.at + way);
        let scale = self.actors[a.0].scale();
        let own = self.actors[below.0].scale();
        let near = place.at - way * (0.42 * own + 0.3 * scale);
        let far = (near - from.at).with_y(0.0).dot(way);
        let there = if far > 1.5 {
            self.actor(a)
                .way
                .run(time.max(turned - 0.9 - far / 2.6), &[near], 1.0)
        } else {
            self.actor(a).way.walk(time, &[near], 1.1)
        };
        let there = self.actor(a).way.turn(there.max(turned + 0.5), yaw_of(way));
        let (hips, shoulder) = {
            let b = &self.actors[below.0].build;
            (b.legs.hips - 0.13 * b.legs.leg(), b.shoulder.y)
        };
        // The middle of the back when it is bent
        let spot = self.mark(a);
        let high = hips + 0.62 * shoulder * 1.2f32.cos() + 0.14 * own;
        let middle = place.at - way * 0.12 * own + way * 0.5 * shoulder + Vec3::Y * high;
        let hands = [0, 1].map(|side| {
            let to = spot.turn().inverse() * (middle - spot.at);
            to + vec3(sign(side) * 0.1 * own, 0.03 * scale, -0.07 * scale)
        });
        let over = (place.at + way * (0.62 * own + 0.34 * scale) - spot.at).dot(way) / scale;
        let bends = there - 0.6;
        let stunt = Stunt::over(spot, over, hands);
        let end = self.perform_stunt(a, there, stunt);
        let free = there + 1.25;
        let bout = Bout::new(bends, free + 0.7, (0.5, 0.7), Kind::Bears(Bears::Bends));
        self.begin_bout(below, bout);
        self.actor(below).way.rest(free + 0.7);
        for (one, other) in [(a, below), (below, a)] {
            self.actor(one)
                .touches
                .push((there - 1.5, end + 0.3, other));
        }
        end.max(free + 0.7)
    }

    /// `rider` gets on the back of `a`, who walks with them over these places, about 0.8 m/s. Then the rider
    /// gets off behind. They can talk on the way. The rider should not be much taller. When `a` has a bag on
    /// the back, it is put down first, and [`Play::take_up`] brings it back.
    pub fn piggyback(&mut self, a: Role, rider: Role, time: f32, places: &[Vec3]) -> f32 {
        let time = self.stand(a, time).max(self.stand(rider, time));
        let spot = self.mark(a);
        let bag = self.actors[a.0].bag(time);
        let time = if bag.is_empty() {
            time
        } else {
            // To the side on which the rider is not
            let side = spot.turn() * Vec3::X;
            let from = self.mark(rider).at - spot.at;
            let side = if from.dot(side) > 0.0 { -side } else { side };
            let place = spot.at + side * 0.4 * self.actors[a.0].scale() + spot.front() * 0.15;
            self.lay_down(a, time, bag, place)
        };
        let size = self.actors[a.0].scale().max(self.actors[rider.0].scale());
        let apart = 0.42 * size;
        let behind = spot.at - spot.front() * apart;
        let from = self.mark(rider).at;
        // Not through the other one
        let is_before = (from - spot.at).with_y(0.0).dot(spot.front()) > -0.2;
        let mut around = Vec::new();
        if is_before {
            let side = spot.turn() * Vec3::X;
            let side = side * (from - spot.at).dot(side).signum();
            around.push(spot.at + side * 0.75 - spot.front() * 0.1);
            around.push(spot.at + side * 0.4 - spot.front() * 0.75);
        }
        around.push(behind);
        let there = self.actor(rider).way.walk(time, &around, 1.0);
        let there = self.actor(rider).way.turn(there, spot.yaw);
        let on = there + 1.1;
        let walks = on + 0.9;
        let stops = if places.is_empty() {
            walks + 1.0
        } else {
            self.actor(a).way.walk(walks - 0.2, places, 0.8)
        };
        let (down, off) = (stops + 0.1, stops + 1.0);
        let end = off + 1.1;
        let bears = Bears::Carries(on, down);
        let bout = Bout::new(there - 0.5, off + 0.9, (0.8, 0.8), Kind::Bears(bears));
        self.begin_bout(a, bout);
        // The feet of the rider go along.
        let count = ((stops - walks) / 0.1).ceil().max(1.0) as usize;
        let keys: Vec<(f32, Spot)> = (0..=count)
            .map(|i| {
                let t = walks + (stops - walks) * i as f32 / count as f32;
                let s = self.actors[a.0].way.middle(t).spot;
                let at = s.at - s.front() * apart;
                (t, Spot { at, ..s })
            })
            .collect();
        self.actor(rider).way.carried(&keys);
        let ride = Kind::Rides(a, self.actors[a.0].back([0.0; 3], there));
        let bout = Bout::new(there + 0.1, end, (1.1, 1.0), ride);
        self.begin_bout(rider, bout);
        self.actor(rider).way.rest(end);
        self.actor(a).way.rest(off + 0.9);
        self.look(rider, there, Look::Ahead);
        for (one, other) in [(a, rider), (rider, a)] {
            self.actor(one)
                .touches
                .push((there - 1.5, end + 0.4, other));
        }
        end
    }
}
