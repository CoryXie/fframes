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
    /// The left shoulder of the one below from the bone of the breast
    shoulder: Vec3,
    /// Behind the one below, where it climbs up and down: both feet are on the ground at the first and the
    /// last of these times, and both are on the shoulders between the others.
    times: [f32; 4],
    feet: [Vec3; 2],
    yaw: f32,
}

/// From the ground to the shoulders, in seconds.
const CLIMB: f32 = 2.5;

impl Tower {
    /// How much it stands upright up there, `0..1`.
    fn stands(&self, time: f32) -> f32 {
        ease((time - self.times[1]) / 1.2) * ease((self.times[2] - time) / 1.2)
    }

    /// Whether the one below has to hold it, `0..1`.
    fn held(&self, time: f32) -> f32 {
        ease((time - self.times[1]) / 0.5 + 0.6) * ease((self.times[2] - time) / 0.5 + 0.6)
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
    pub(in crate::play) fn towers(&self, on: &Torso, tower: &Tower, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let front = (on.turn * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        let yaw = yaw_of(front);
        let world = Quat::from_rotation_y(yaw);
        // The soles: the middle of each foot is beside the neck.
        let up = [0, 1].map(|side| {
            let shoulder = on.at + on.turn * (tower.shoulder * vec3(sign(side), 1.0, 1.0));
            let out = world * Vec3::X * sign(side) * -0.02 * on.scale;
            shoulder + out + (Vec3::Y * 0.055 - front * 0.05) * on.scale
        });
        let middle = (up[0] + up[1]) * 0.5;
        let head = [0, 1].map(|side| {
            let x = sign(side);
            middle + world * vec3(x * 0.075, 0.2, 0.06) * on.scale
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
        let keys = [
            (0.0, ground(0.05)),
            (0.16, ground(0.12)),
            (0.5, one),
            (1.0, top),
        ];
        glide(&keys, x.clamp(0.0, 1.0))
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

impl Play {
    /// `a` kneels down, `b` climbs on the shoulders from behind, and `a` stands up and walks with them over
    /// these places, about 0.7 m/s. Without places they stand there for 2 s. Then `b` climbs down the same
    /// way. `b` should not be much taller than `a`, and neither has a bag on the back. It needs twice the
    /// height of people.
    pub fn on_shoulders(&mut self, a: Role, b: Role, time: f32, places: &[Vec3]) -> f32 {
        let time = self.stand(a, time).max(self.stand(b, time));
        let size = self.actors[a.0].scale().max(self.actors[b.0].scale());
        let down = self.kneel_here(a, time);
        let spot = self.mark(a);
        // The feet of who kneels are behind the mark.
        let behind = |play: &Self| {
            let spot = play.mark(a);
            let at = spot.at - spot.front() * 0.52 * size;
            Spot { at, ..spot }
        };
        let to = behind(self);
        let from = self.mark(b).at;
        let mut places_of_b = Vec::new();
        if (from - spot.at).with_y(0.0).dot(spot.front()) > -0.3 {
            let side = spot.turn() * Vec3::X;
            let side = side
                * if (from - spot.at).dot(side) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
            places_of_b.push(spot.at + side * 0.75 * size - spot.front() * 0.1);
        }
        places_of_b.push(to.at);
        let there = self.goes(b, time, &places_of_b, 1.0);
        let there = self.actor(b).way.turn(there, spot.yaw).max(down);
        let own = {
            let below = &self.actors[a.0].build;
            below.shoulder - below.chest
        };
        let feet = |spot: Spot| {
            let x = spot.turn() * Vec3::X * 0.075 * size;
            [spot.at + x, spot.at - x]
        };
        let fade = 0.5;
        let up = there + fade + CLIMB;
        let first = Tower {
            below: a,
            shoulder: own,
            times: [there + fade, up, 1e6, 2e6],
            feet: feet(to),
            yaw: spot.yaw,
        };
        let risen = self.stand(a, up + 0.3);
        let stops = if places.is_empty() {
            risen + 2.0
        } else {
            let walks = risen + 0.6;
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
            self.actor(b).way.carried(&keys);
            end + 0.5
        };
        self.actor(a).way.rest(stops);
        let low = self.kneel_here(a, stops);
        let off = low + 0.9;
        let end = off + CLIMB;
        let to = behind(self);
        let tower = Tower {
            times: [there + fade, up, off, end],
            ..first
        };
        // It climbs down where the other one is then.
        let last = Tower {
            feet: feet(to),
            yaw: to.yaw,
            ..tower
        };
        let from = self.mark(b);
        self.actor(b).way.carried(&[(off - 0.1, from), (off, to)]);
        let middle = f32::midpoint(risen, stops);
        let parts = [
            (there, middle, (fade, 0.0), tower),
            (middle, end + fade, (0.0, fade), last),
        ];
        for (from, to, fades, tower) in parts {
            self.begin_bout(b, Bout::new(from, to, fades, Kind::Towers(tower)));
        }
        let bout = Bout::new(up - 0.6, off + 0.6, (0.5, 0.5), Kind::HoldsUp(tower));
        self.begin_bout(a, bout);
        self.actor(b).way.rest(end + fade);
        self.actor(a).way.rest(end);
        let back = to.at - to.front() * 0.25 * size;
        let free = self.actor(b).way.shift(end + fade, back, to.yaw, 0.5);
        let stands = self.stand(a, end + 0.4);
        self.look(b, there, Look::Ahead);
        self.look(a, down, Look::Ahead);
        for (one, other) in [(a, b), (b, a)] {
            let touch = (there - 1.5, free.max(stands) + 0.2, other);
            self.actor(one).touches.push(touch);
        }
        free.max(stands)
    }
}
