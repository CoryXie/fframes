//! Someone who stands on the shoulders of someone else.

use glam::{Quat, Vec3, vec3};

use crate::play::actor::Actor;
use crate::play::gait::{Spot, ease, yaw_of};
use crate::play::touch::Torso;
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, glide, sign};
use crate::play::{Look, Play, Role};

/// Who stands on whom, and when.
#[derive(Debug, Clone, Copy)]
pub(in crate::play) struct Tower {
    pub below: Role,
    /// The one below that one, with the left shoulder from the bone of the breast
    pub under: Option<(Role, Vec3)>,
    /// The left shoulder of the one below from the bone of the breast
    shoulder: Vec3,
    /// Behind the one below, where it climbs up and down: both feet are on the ground at the first and the
    /// last of these times, and both are on the shoulders between the others.
    times: [f32; 4],
    /// When it begins to stand upright up there, and when it is small again
    rises: [f32; 2],
    /// From when to when the one below holds the feet
    hold: [f32; 2],
    feet: [Vec3; 2],
    yaw: f32,
}

/// From the ground to the shoulders, in seconds.
const CLIMB: f32 = 2.5;
/// The same over the backs of two
const CLIMB_HIGH: f32 = 5.2;

impl Tower {
    /// How much it stands upright up there, `0..1`.
    fn stands(&self, time: f32) -> f32 {
        ease((time - self.rises[0]) / 1.2) * ease((self.rises[1] - time) / 1.2)
    }

    /// Whether the one below has to hold it, `0..1`.
    fn held(&self, time: f32) -> f32 {
        ease((time - self.hold[0]) / 0.5 + 0.6) * ease((self.hold[1] - time) / 0.5 + 0.6)
    }
}

impl Actor {
    /// Puts the hands of the one below at the shins of the one above, over how it kneels, stands or walks.
    pub(in crate::play) fn holds_up(&self, base: &Frame, tower: &Tower, time: f32) -> Frame {
        let scale = self.build.scale;
        let mut to = *base;
        let front = (base.turns[2] * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let world = Quat::from_rotation_y(yaw_of(front));
        // Upright: the one above is heavy.
        let chest = base.turns[2].slerp(world, 0.6);
        to.turns[1] = base.turns[1].slerp(world, 0.5);
        to.turns[2] = chest;
        to.turns[3] = world * Quat::from_rotation_x(0.06);
        let held = tower.held(time);
        for side in 0..2 {
            let x = sign(side);
            let own = to.hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            let fingers = vec3(-x * 0.75, 0.35, -0.35).normalize();
            let palm = vec3(-x * 0.3, 0.1, -0.95).reject_from_normalized(fingers);
            let has = Limb {
                end: own + world * vec3(x * 0.055, 0.2, 0.115) * scale,
                joint: own + world * vec3(x * 0.5, -0.05, 0.4) * scale,
                turn: world * axes(fingers * x, -palm.normalize()),
                bend: 0.5,
            };
            to.hands[side] = base.hands[side].mix(has, held);
        }
        to
    }

    /// The one above, when the breast of the other one is there.
    pub(in crate::play) fn towers(
        &self,
        on: &Torso,
        under: Option<Torso>,
        tower: &Tower,
        time: f32,
    ) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let front = (on.turn * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let yaw = yaw_of(front);
        let world = Quat::from_rotation_y(yaw);
        let up = soles(on, tower.shoulder, front);
        let middle = (up[0] + up[1]) * 0.5;
        let head = [0, 1].map(|side| {
            let x = sign(side);
            let neck = (on.turn * Vec3::Y * 0.6 + Vec3::Y * 0.4).normalize_or(Vec3::Y);
            middle + (neck * 0.2 + world * vec3(x * 0.075, 0.0, 0.06)) * on.scale
        });
        let hold = [0, 1].map(|side| up[side] + Vec3::Y * 0.01 * on.scale - front * 0.01);
        let sways = [0.9, 1.7].map(|rate| (time * rate + self.seed as f32).sin());
        let low = self.leans(up, head, yaw, 0.36);
        let high = self.upright(up, yaw, sways);
        let part = tower.stands(time);
        let mut top = low.mix(high, part);
        // The head of the other one is between the legs when it bends them.
        for side in 0..2 {
            let x = sign(side);
            top.feet[side].joint += world * vec3(x * 0.35, 0.0, -0.1) * scale * (1.0 - part);
        }
        let [start, on_it, off, end] = tower.times;
        if (on_it..=off).contains(&time) {
            return top;
        }
        // On the way up, or the same way back
        let x = if time < on_it {
            (time - start) / (on_it - start)
        } else {
            (end - time) / (end - off)
        };
        let ground = |low: f32| self.leans(tower.feet, hold, tower.yaw, low);
        let mut one = ground(0.0);
        one.feet[0] = top.feet[0];
        one.feet[0].joint += world * vec3(0.12, 0.0, 0.1) * scale;
        one.hips += (front * 0.1 + Vec3::Y * 0.02) * scale;
        // On the toes of the foot that is below
        let tip = Quat::from_rotation_x(0.6);
        let ball = Vec3::Z * l.ball - Vec3::Y * l.ankle.y;
        one.feet[1].end += world * (ball - tip * ball);
        one.feet[1].turn = world * tip;
        if let (Some(lowest), Some((_, shoulder))) = (under, tower.under) {
            let keys = self.climbs_two(on, &lowest, shoulder, tower, &top);
            return glide(&keys, x.clamp(0.0, 1.0));
        }
        let keys = [
            (0.0, ground(0.05)),
            (0.16, ground(0.12)),
            (0.5, one),
            (1.0, top),
        ];
        glide(&keys, x.clamp(0.0, 1.0))
    }

    /// From the ground over the shoulders of the lowest one and the bent back of the next one.
    fn climbs_two(
        &self,
        on: &Torso,
        lowest: &Torso,
        shoulder: Vec3,
        tower: &Tower,
        top: &Frame,
    ) -> [(f32, Frame); 7] {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let front = (lowest.turn * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let yaw = yaw_of(front);
        let world = Quat::from_rotation_y(yaw);
        // Behind the feet that are there, with the balls on the shoulders
        let first = soles(lowest, shoulder, front).map(|p| p - front * 0.13 * lowest.scale);
        let first = [0, 1].map(|s| first[s] + world * Vec3::X * sign(s) * 0.025 * lowest.scale);
        // The back of the next one, from the breast down to the hips
        let back = |down: f32, x: f32| {
            on.at + on.turn * vec3(x, -down, -0.115) * on.scale + Vec3::Y * 0.01 * on.scale
        };
        let hips = on.at - on.turn * Vec3::Y * 0.26 * on.scale;
        let low = [0, 1].map(|s| {
            let x = sign(s) * 0.11 * on.scale;
            hips - front * 0.17 * on.scale + world * Vec3::X * x
        });
        let high = [0, 1].map(|s| back(0.0, sign(s) * 0.1));
        let begins = |low_by: f32| self.leans(tower.feet, low, tower.yaw, low_by);
        let stands = |low_by: f32| {
            // It hangs back from the shoulders, as the other one is before its legs.
            let mut now = self.leans(first, high, yaw, low_by);
            now.hips -= front * 0.13 * scale;
            for (s, hand) in now.hands.iter_mut().enumerate() {
                hand.joint += (world * Vec3::X * sign(s) * 0.2 - front * 0.1) * scale;
            }
            now
        };
        let tip = Quat::from_rotation_x(0.5);
        let ball = Vec3::Z * l.ball - Vec3::Y * l.ankle.y;
        // The left foot goes first, and pushes the body up.
        let step = |from: Frame, to: &Frame, part: f32| {
            let mut now = from;
            now.feet[0] = to.feet[0];
            now.feet[0].joint += world * vec3(0.14, 0.0, 0.05) * scale;
            now.hips = from.hips.lerp(to.hips, part);
            now.feet[1].end += world * (ball - tip * ball);
            now.feet[1].turn = world * tip;
            now
        };
        let on_first = stands(0.06);
        // On the back of the next one with both feet, small
        let waist = [0, 1].map(|s| back(0.25, sign(s) * 0.06) - front * 0.02);
        let neck = [0, 1].map(|s| back(-0.16, sign(s) * 0.11));
        let on_back = self.leans(waist, neck, yaw, 0.34);
        [
            (0.0, begins(0.05)),
            (0.08, begins(0.1)),
            (0.24, step(begins(0.0), &on_first, 0.2)),
            (0.42, on_first),
            (0.58, step(stands(0.02), &on_back, 0.25)),
            (0.76, on_back),
            (1.0, *top),
        ]
    }

    /// Straight on both feet, with the arms to the sides.
    fn upright(&self, feet: [Vec3; 2], yaw: f32, [a, b]: [f32; 2]) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = Quat::from_rotation_y(yaw);
        let middle = (feet[0] + feet[1]) * 0.5;
        let out = (feet[0].distance(feet[1]) * 0.5 - l.joint.x.abs()).abs();
        let leg = 0.985 * l.leg();
        let high = (leg * leg - out * out).max(0.01).sqrt() + l.ankle.y - l.joint.y;
        let hips = middle + Vec3::Y * high + world * vec3(0.008 * a, 0.0, 0.03 + 0.006 * b) * scale;
        let chest =
            world * Quat::from_rotation_z(0.02 * a) * Quat::from_rotation_x(0.02 + 0.02 * b);
        let hands = [0, 1].map(|side| {
            let x = sign(side);
            let own = hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            let way = world * vec3(x, 0.12 - 0.08 * a * x, 0.12 + 0.05 * b).normalize();
            Limb {
                end: own + way * self.build.arm * 0.965,
                joint: own + world * vec3(x * 0.5, -0.1, -0.3) * scale,
                turn: axes(way * x, (Vec3::Y - way * way.y).normalize_or(Vec3::Y)),
                bend: 0.08,
            }
        });
        let feet = [0, 1].map(|side| {
            let end = feet[side] + Vec3::Y * l.ankle.y;
            Limb {
                end,
                joint: hips.lerp(end, 0.5) + world * vec3(sign(side) * 0.1, 0.0, 0.6) * scale,
                turn: world,
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [world, world, chest, world * Quat::from_rotation_x(0.05)],
            hands,
            feet,
        }
    }
}

/// Where the feet of someone are on the shoulders of someone else: beside the neck.
fn soles(on: &Torso, shoulder: Vec3, front: Vec3) -> [Vec3; 2] {
    let side = Quat::from_rotation_y(yaw_of(front)) * Vec3::X;
    [0, 1].map(|s| {
        let shoulder = on.at + on.turn * (shoulder * vec3(sign(s), 1.0, 1.0));
        let out = side * sign(s) * -0.02 * on.scale;
        shoulder + out + (Vec3::Y * 0.055 - front * 0.05) * on.scale
    })
}

impl Play {
    /// `a` kneels down, `b` climbs on the shoulders from behind, and `a` stands up and walks with them over
    /// these places, about 0.7 m/s. Without places they stand there for 2 s. Then `b` climbs down the same
    /// way. `b` should not be much taller than `a`, and neither has a bag on the back. It needs twice the
    /// height of people.
    pub fn on_shoulders(&mut self, a: Role, b: Role, time: f32, places: &[Vec3]) -> f32 {
        self.build_up(a, b, None, time, places)
    }

    /// [`Play::on_shoulders`] with three people: `c` climbs over the backs of both while they are small, and
    /// stands on the shoulders of `b`. It needs 3 times the height of people.
    pub fn tower(&mut self, a: Role, b: Role, c: Role, time: f32, places: &[Vec3]) -> f32 {
        self.build_up(a, b, Some(c), time, places)
    }

    /// On the way to a place behind someone: beside them, when it begins before them.
    fn around_to(&self, who: Role, spot: Spot, to: Vec3, size: f32) -> Vec<Vec3> {
        let from = self.mark(who).at;
        let mut all = Vec::new();
        if (from - spot.at).with_y(0.0).dot(spot.front()) > -0.3 {
            let side = spot.turn() * Vec3::X;
            let side = side
                * if (from - spot.at).dot(side) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
            all.push(spot.at + side * 0.75 * size - spot.front() * 0.1);
        }
        all.push(to);
        all
    }

    fn build_up(
        &mut self,
        a: Role,
        b: Role,
        third: Option<Role>,
        time: f32,
        places: &[Vec3],
    ) -> f32 {
        let time = self.stand(a, time).max(self.stand(b, time));
        let all: Vec<Role> = [a, b].into_iter().chain(third).collect();
        let size = (all.iter().map(|r| self.actors[r.0].scale())).fold(0.0, f32::max);
        let down = self.kneel_here(a, time);
        let spot = self.mark(a);
        // The feet of who kneels are behind the mark.
        let behind = |play: &Self| {
            let spot = play.mark(a);
            let at = spot.at - spot.front() * 0.52 * size;
            Spot { at, ..spot }
        };
        let to = behind(self);
        let way = self.around_to(b, spot, to.at, size);
        let there = self.goes(b, time, &way, 1.0);
        let there = self.actor(b).way.turn(there, spot.yaw).max(down);
        let own = |play: &Self, who: Role| {
            let build = &play.actors[who.0].build;
            build.shoulder - build.chest
        };
        let feet = |spot: Spot| {
            let x = spot.turn() * Vec3::X * 0.075 * size;
            [spot.at + x, spot.at - x]
        };
        let fade = 0.5;
        let up = there + fade + CLIMB;
        let first = Tower {
            below: a,
            under: None,
            shoulder: own(self, a),
            times: [there + fade, up, f32::MAX, f32::MAX],
            rises: [up, f32::MAX],
            hold: [up, f32::MAX],
            feet: feet(to),
            yaw: spot.yaw,
        };
        // The third one waits behind, and begins when the second one is up.
        let high = third.map(|c| {
            let now = self.stand(c, time);
            let wait = to.at - to.front() * 0.8 * size;
            let way = self.around_to(c, spot, wait, size);
            let now = self.goes(c, now, &way, 1.0);
            let now = self.actor(c).way.turn(now, spot.yaw).max(up - 1.2);
            let now = self.actor(c).way.walk(now, &[to.at], 0.9).max(up);
            let top = now + fade + CLIMB_HIGH;
            let tower = Tower {
                below: b,
                under: Some((a, own(self, a))),
                shoulder: own(self, b),
                times: [now + fade, top, f32::MAX, f32::MAX],
                ..first
            };
            (c, now, top, tower)
        });
        // The one in the middle stands up first, and then the lowest one.
        let ready = high.map_or(up, |h| h.2 + 1.3);
        let risen = self.stand(a, ready + 0.3);
        let stops = if places.is_empty() {
            risen + if third.is_some() { 3.2 } else { 2.0 }
        } else {
            let walks = risen + if third.is_some() { 1.4 } else { 0.6 };
            let end = self.actor(a).way.walk(walks, places, 0.7);
            let count = ((end - walks) / 0.1).ceil().max(1.0) as usize;
            let keys: Vec<(f32, Spot)> = (0..=count)
                .map(|i| {
                    let t = walks + (end - walks) * i as f32 / count as f32;
                    let s = self.actors[a.0].way.middle(t).spot;
                    let at = s.at - s.front() * 0.52 * size;
                    (t, Spot { at, ..s })
                })
                .collect();
            for who in &all[1..] {
                self.actor(*who).way.carried(&keys);
            }
            end + if third.is_some() { 1.5 } else { 0.5 }
        };
        self.actor(a).way.rest(stops);
        let low = self.kneel_here(a, stops);
        let to = behind(self);
        let middle = f32::midpoint(risen, stops);
        let mut small = low + 0.9;
        let mut off = small;
        let mut free = low;
        if let Some((c, now, top, tower)) = high {
            small = low + 1.3;
            let leaves = small + 0.1;
            let end = leaves + CLIMB_HIGH;
            let tower = Tower {
                times: [now + fade, top, leaves, end],
                rises: [risen - 0.2, stops],
                ..tower
            };
            self.climbs_on(c, (now, middle, end), tower, feet(to), to, fade);
            let back = to.at - to.front() * 0.8 * size;
            free = self.actor(c).way.shift(end + fade, back, to.yaw, 0.5);
            off = end + fade + 0.5;
        }
        let end = off + CLIMB;
        let tower = Tower {
            times: [there + fade, up, off, end],
            rises: [high.map_or(up, |h| h.2), small],
            hold: [up, off],
            ..first
        };
        self.climbs_on(b, (there, middle, end), tower, feet(to), to, fade);
        if let Some((_, _, top, above)) = high {
            // It holds the feet of the third one, while it stands upright.
            let hold = [top + 0.7, small - 0.9];
            let held = Tower { hold, ..above };
            let fades = (0.5, 0.5);
            let bout = Bout::new(hold[0] - 0.5, hold[1] + 0.5, fades, Kind::HoldsUp(held));
            self.actor(b).bouts.push(bout);
        }
        let bout = Bout::new(up - 0.6, off + 0.6, (0.5, 0.5), Kind::HoldsUp(tower));
        self.begin_bout(a, bout);
        self.actor(a).way.rest(end);
        let back = to.at - to.front() * 0.25 * size;
        let free = free.max(self.actor(b).way.shift(end + fade, back, to.yaw, 0.5));
        let stands = self.stand(a, end + 0.4).max(free);
        for who in &all {
            self.look(*who, there, Look::Ahead);
            for other in all.iter().filter(|o| *o != who) {
                let touch = (there - 1.5, stands + 0.2, *other);
                self.actor(*who).touches.push(touch);
            }
        }
        stands
    }

    /// Someone is on others from a time to another one, and climbs down at another place after the middle.
    fn climbs_on(
        &mut self,
        who: Role,
        (from, middle, end): (f32, f32, f32),
        tower: Tower,
        feet: [Vec3; 2],
        to: Spot,
        fade: f32,
    ) {
        let off = tower.times[2];
        let mark = self.mark(who);
        self.actor(who).way.carried(&[(off - 0.1, mark), (off, to)]);
        let last = Tower {
            feet,
            yaw: to.yaw,
            ..tower
        };
        let parts = [
            (from, middle, (fade, 0.0), tower),
            (middle, end + fade, (0.0, fade), last),
        ];
        for (from, to, fades, tower) in parts {
            self.begin_bout(who, Bout::new(from, to, fades, Kind::Towers(tower)));
        }
        self.actor(who).way.rest(end + fade);
    }
}
