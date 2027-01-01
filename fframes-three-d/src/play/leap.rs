//! Jumps, leaps, dives, and climbing on trees and rocks.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use super::actor::{Actor, Posture, lower};
use super::gait::{Spot, ease, turned, yaw_of};
use super::whole::{Bout, Four, Frame, Kind, Limb, axes, flat, sign};
use super::{Play, Role};

const G: f32 = 9.81;

/// A curve from one place to another one with a speed at both ends (Hermite).
fn curve(a: Vec3, u: Vec3, b: Vec3, v: Vec3, long: f32, t: f32) -> Vec3 {
    let long = long.max(1e-3);
    let x = (t / long).clamp(0.0, 1.0);
    let (x2, x3) = (x * x, x * x * x);
    a * (2.0 * x3 - 3.0 * x2 + 1.0)
        + u * long * (x3 - 2.0 * x2 + x)
        + b * (3.0 * x2 - 2.0 * x3)
        + v * long * (x3 - x2)
}

/// The way of the hips through the air. Bends down, pushes, flies, and lands or gets into the water.
#[derive(Debug, Clone)]
pub(super) struct Flight {
    /// Standing at the start and at the end
    from: Vec3,
    to: Vec3,
    /// The hips when the feet leave the ground, and when they are down again or under water
    leaves: Vec3,
    lands: Vec3,
    speed: Vec3,
    /// How deep the knees bend before and after
    deep: [f32; 2],
    /// How long it bends, pushes, flies, and gives way
    pub times: [f32; 4],
    yaw: f32,
    feet: [[Vec3; 2]; 2],
    /// The height of the water, when it ends there, and how long the way down in it is
    water: Option<(f32, f32)>,
    pub dives: bool,
}

/// How long it takes to stand up again after a jump.
const UP: f32 = 0.45;

impl Flight {
    pub fn long(&self) -> f32 {
        self.times.iter().sum::<f32>() + if self.water.is_some() { 1.6 } else { UP }
    }

    /// When the feet or the hands come down.
    pub fn hits(&self) -> f32 {
        self.times[..3].iter().sum()
    }

    pub fn is_wet(&self) -> bool {
        self.water.is_some()
    }

    fn falls(&self) -> Vec3 {
        self.speed - Vec3::Y * G * self.times[2]
    }

    /// The hips and their speed.
    fn hips(&self, time: f32) -> Vec3 {
        let [bend, push, air, give] = self.times;
        let low = self.from - Vec3::Y * self.deep[0];
        if time < bend {
            return self.from.lerp(low, ease(time / bend));
        }
        let t = time - bend;
        if t < push {
            return curve(low, Vec3::ZERO, self.leaves, self.speed, push, t);
        }
        let t = t - push;
        if t < air {
            return self.leaves + self.speed * t - Vec3::Y * 0.5 * G * t * t;
        }
        let t = t - air;
        if let Some((_, soft)) = self.water {
            // Water stops a body, and brings it up again.
            let on = 1.0 - (-t / soft).exp();
            let v = self.falls();
            return self.lands
                + (v.with_y(0.0) * soft * on)
                + Vec3::Y * v.y * t * (-t / soft).exp();
        }
        let deep = self.to - Vec3::Y * self.deep[1];
        if t < give {
            return curve(self.lands, self.falls(), deep, Vec3::ZERO, give, t);
        }
        deep.lerp(self.to, ease((t - give) / UP))
    }
}

/// A long step of a run.
#[derive(Debug, Clone, Copy)]
pub(super) struct Leap {
    front: Vec3,
    /// The foot that lands
    first: usize,
    high: f32,
    /// The height of the ground before and after
    from: f32,
    lands: f32,
}

fn lerp(a: f32, b: f32, x: f32) -> f32 {
    a + (b - a) * x
}

/// Where a hand or a foot can hold.
#[derive(Debug, Clone, Copy)]
struct Hold {
    place: Vec3,
    /// Away from the wall
    normal: Vec3,
}

/// A way up a tree, a rock or a wall.
#[derive(Debug, Clone)]
pub(super) struct Face {
    /// The holds of the left foot, the right foot, the left hand and the right hand
    holds: [Vec<Hold>; 4],
    /// The surface in the middle at each of them
    middle: Vec<Vec3>,
    front: Vec3,
    /// How many holds the feet go
    pub count: usize,
    /// How far the body is pushed out by what sticks out above, at each hold
    push: Vec<f32>,
    /// The surface along the front at each 4 cm from the foot, with room for the feet
    outline: Vec<f32>,
    /// The room above is too low to stand in.
    low: bool,
}

/// The distance of two heights of an outline
const FINE: f32 = 0.04;

impl Face {
    /// Keeps something that moves before what sticks out, `near` from it, until it is `over` the top.
    fn around(&self, p: Vec3, near: f32, over: f32, up: f32) -> Vec3 {
        if self.outline.is_empty() {
            return p;
        }
        let free = at(&self.outline, (p.y - self.middle[0].y) / FINE, lerp) - near;
        let below = ease((self.middle[self.count].y + over + 0.12 - p.y) / 0.12);
        let in_it = (p.dot(self.front) - free).max(0.0);
        p - self.front * in_it * ease(up) * below
    }
}

impl Face {
    /// How far a foot has to come out, so that the leg from the hips to it is not in what sticks out.
    fn clear(&self, hip: Vec3, foot: Vec3, thick: f32) -> f32 {
        let (low, high) = (self.middle[0].y, self.middle[self.count].y);
        let tall = hip.y - foot.y;
        if tall < 0.05 {
            return 0.0;
        }
        let (own, end) = (hip.dot(self.front), foot.dot(self.front));
        let most = (self.outline.iter().enumerate())
            .map(|(i, out)| (low + i as f32 * FINE, out - thick))
            .filter(|(y, _)| *y < high + FINE)
            .map(|(y, out)| ((y - foot.y) / tall, out))
            .filter(|(s, _)| (0.0..0.85).contains(s))
            .map(|(s, out)| (out - own * s) / (1.0 - s))
            .fold(f32::MAX, f32::min);
        (end - most).clamp(0.0, 0.9)
    }

    /// How much room there is to the front of a place.
    fn room(&self, p: Vec3, thick: f32) -> f32 {
        let (low, high) = (self.middle[0].y, self.middle[self.count].y);
        let near = (self.outline.iter().enumerate())
            .map(|(i, out)| (low + i as f32 * FINE - p.y, *out))
            .filter(|(y, _)| p.y < high + 0.1 && (-0.14..0.14).contains(y));
        near.map(|(_, out)| out).fold(f32::MAX, f32::min) - thick - p.dot(self.front)
    }
}

fn at<T: Copy>(list: &[T], i: f32, mix: impl Fn(T, T, f32) -> T) -> T {
    let i = i.clamp(0.0, (list.len() - 1) as f32);
    let k = i as usize;
    mix(list[k], list[(k + 1).min(list.len() - 1)], i.fract())
}

impl Actor {
    pub(super) fn flies(&self, flight: &Flight, base: &Frame, time: f32) -> Frame {
        let (l, scale, arm) = (&self.build.legs, self.build.scale, self.build.arm);
        let [bend, push, air, give] = flight.times;
        let world = Quat::from_rotation_y(flight.yaw);
        let hips = flight.hips(time);
        let up = time - bend;
        let x = ((up - push) / air).clamp(0.0, 1.0);
        let after = up - push - air;
        let pushes = ease(up / push);
        // How far it is bent: before, and after
        let low = ease(time / bend) * (1.0 - pushes);
        let soft = if after > 0.0 && !flight.is_wet() {
            ease(after / give) * (1.0 - ease((after - give) / UP))
        } else {
            0.0
        };
        let mut pitch = 0.72 * low + 0.55 * soft + 0.12 * pushes * (1.0 - soft);
        if flight.dives {
            // The body goes where it flies to.
            let v = flight.hips(time + 0.01) - flight.hips(time - 0.01);
            let rise = v.y.atan2(v.with_y(0.0).length());
            let along = FRAC_PI_2 - rise.max(-1.15);
            pitch += (along - pitch) * ease((up - 0.5 * push) / (push + 0.35 * air));
        }
        let trunk = world * Quat::from_rotation_x(pitch);
        let straight = if flight.dives {
            ease((up - 0.3 * push) / (0.6 * push + 0.3 * air))
        } else {
            0.0
        };
        let bent = pitch * (1.0 - 0.45 * (low + soft));
        let hips_turn = world * Quat::from_rotation_x(bent);
        let shoulder = self.build.shoulder;
        let hands = [0, 1].map(|side| {
            let own = hips + trunk * (shoulder * vec3(sign(side), 1.0, 1.0));
            // Back while it bends, and up with the push
            let rests = 1.0 - ease(time / bend * 1.4);
            let back = low * (1.0 - rests);
            let swings = ease((time - 0.55 * bend) / (0.45 * bend + push + 0.12));
            let high =
                swings * (1.0 - ease((x - 0.05) / 0.95) * f32::from(u8::from(!flight.dives)));
            let wet = if flight.is_wet() && !flight.dives {
                x
            } else {
                0.0
            };
            let swing = -0.9 * back
                + 1.75 * high
                + 0.55 * (x * PI).sin() * wet
                + 0.7 * soft
                + 0.35 * ease(x * 2.0) * (1.0 - high) * (1.0 - soft);
            let wide = 0.16 + 0.35 * (x * PI).sin() * (1.0 - straight) + 0.1 * soft;
            let way =
                |a: f32, wide: f32| world * vec3(sign(side) * wide, -a.cos(), a.sin()).normalize();
            let end = own + way(swing, wide) * arm * (0.93 - 0.12 * soft);
            let elbow = own + way(swing - 0.5, wide + 0.35) * arm * 0.6;
            let turn = world * Quat::from_rotation_x(FRAC_PI_2 - swing) * flat(side);
            let free = Limb {
                end,
                joint: elbow,
                turn,
                bend: 0.18,
            };
            let free = base.hands[side].mix(free, 1.0 - rests);
            // One hand on the other, before the head
            let ahead =
                own + trunk * vec3(-sign(side) * (shoulder.x.abs() - 0.02), 0.98, 0.02) * arm;
            let ahead = Limb {
                end: ahead,
                joint: own + trunk * vec3(sign(side) * 0.6, 0.5, 0.1) * arm,
                turn: trunk * Quat::from_rotation_x(-FRAC_PI_2) * flat(side),
                bend: 0.04,
            };
            free.mix(ahead, straight)
        });
        let feet = [0, 1].map(|side| {
            let joint = hips + hips_turn * (l.joint * vec3(sign(side), 1.0, 1.0));
            let [a, b] = [flight.feet[0][side], flight.feet[1][side]];
            // Heels up at the end of the push
            let tip = pushes * (1.0 - ease(x * 3.0));
            let roll = |foot: Vec3, by: f32| {
                let ball = foot + world * Vec3::Z * l.ball - Vec3::Y * l.ankle.y;
                ball + world * Quat::from_rotation_x(by) * vec3(0.0, l.ankle.y, -l.ball)
            };
            let (end, tilt) = if up < push {
                (roll(a, 0.8 * tip), 0.8 * tip)
            } else if after > 0.0 && !flight.is_wet() {
                (b, 0.0)
            } else {
                let first = roll(a, 0.8) - flight.leaves;
                let last = if flight.is_wet() {
                    world * vec3(sign(side) * 0.09, -0.93 * l.leg(), 0.1 * l.leg())
                } else {
                    b - flight.lands
                };
                let rise = (b.y - a.y).max(0.0);
                let tuck = (0.24 + 0.3 * rise.min(0.8)) * l.leg() * (x * PI).sin().powi(2);
                let end = hips + first.lerp(last, ease(x)) + Vec3::Y * tuck;
                (end, 0.8 - 0.8 * ease(x * 1.4) - 0.2 * (x * PI).sin())
            };
            let free = Limb {
                end,
                joint: joint.lerp(end, 0.5) + world * vec3(sign(side) * 0.12, 0.0, 0.6) * scale,
                turn: world * Quat::from_rotation_x(tilt),
                bend: tilt.max(0.0) * (1.0 - ease((up - push) / 0.1)),
            };
            let free = base.feet[side].mix(free, ease(time / 0.1));
            let long = Limb {
                end: joint - trunk * Vec3::Y * l.leg() * 0.992,
                joint: joint + trunk * vec3(0.0, -0.5, 0.4) * scale,
                turn: trunk * Quat::from_rotation_x(1.15),
                bend: -0.2,
            };
            free.mix(long, straight)
        });
        let look = if flight.dives {
            // To the water, and then between the arms
            pitch - 0.3 * (1.0 - x)
        } else {
            0.25 + 0.25 * low - 0.15 * soft
        };
        Frame {
            hips,
            turns: [
                hips_turn,
                hips_turn.slerp(trunk, 0.6),
                trunk,
                world * Quat::from_rotation_x(look),
            ],
            hands,
            feet,
        }
    }

    /// A long step through the air over what is below. `base` is how it runs.
    pub(super) fn leaps(&self, base: &Frame, leap: &Leap, x: f32) -> Frame {
        let Leap {
            front,
            first,
            high,
            from,
            lands,
        } = *leap;
        let l = &self.build.legs;
        let world = Quat::from_rotation_y(yaw_of(front));
        let mut to = *base;
        let split = (x * PI).sin().powf(0.7).min(1.0);
        // A foot far behind does not hold the body in the air.
        let stands = lerp(from, lands, x) + l.hips - 0.05 * l.leg();
        let free = stands + high * 4.0 * x * (1.0 - x);
        let part = ease(x / 0.12) * ease((1.0 - x) / 0.12);
        let up = Vec3::Y * (free - base.hips.y) * part;
        to.hips += up;
        for side in 0..2 {
            to.hands[side].end += up;
            to.hands[side].joint += up;
            let joint = to.hips + world * (l.joint * vec3(sign(side), 1.0, 1.0));
            let leads = side == first;
            let place = if leads {
                vec3(0.0, -0.6 - 0.2 * x, 0.62)
            } else {
                vec3(0.0, -0.62, -0.62)
            };
            let knee = if leads {
                vec3(0.0, 0.2, 0.8)
            } else {
                vec3(0.0, -0.6, 0.3)
            };
            let limb = Limb {
                end: joint + world * place * l.leg(),
                joint: joint + world * knee * l.leg(),
                turn: world * Quat::from_rotation_x(if leads { 0.1 } else { 1.2 }),
                bend: 0.0,
            };
            let mut own = to.feet[side];
            own.end += up;
            own.joint += up;
            to.feet[side] = own.mix(limb, split);
        }
        to
    }

    /// On a wall with two or three limbs that hold.
    pub(super) fn scales(&self, face: &Face, four: &Four, time: f32, down: bool) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = Quat::from_rotation_y(yaw_of(face.front));
        let s = four.body(time);
        // In steps of a foot, which are two holds
        let left = (s - face.count as f32) * 0.5;
        let hold = |k: usize, i: f32| {
            at(&face.holds[k], i, |a, b, x| Hold {
                place: a.place.lerp(b.place, x),
                normal: a.normal.lerp(b.normal, x).normalize_or(-face.front),
            })
        };
        let middle_at = |s: f32| {
            let push = at(&face.push, s, lerp);
            at(&face.middle, s, Vec3::lerp) - face.front * (0.33 * scale + push)
        };
        let middle = middle_at(s);
        // Around an edge a foot goes out, up and in again.
        let wait = if face.outline.is_empty() { 0.0 } else { 0.22 };
        let feet_at = |time: f32| {
            [0, 1].map(|side| {
                let (i, up) = four.tracks[side].goes(time, wait);
                let h = hold(side, i);
                // On what is level the whole foot, and else the toes
                let level = ease((h.normal.y - 0.45) / 0.35);
                // To the middle of what is round
                let into = face.front * 0.4 - h.normal.with_y(0.0);
                let into = into.normalize_or(face.front);
                let toes = h.place - into * (l.ball + 0.045 * scale) + Vec3::Y * (l.ankle.y + 0.01);
                let whole = h.place + Vec3::Y * l.ankle.y - face.front * l.ankle.z.abs();
                let away = (h.normal.with_y(0.0) * 0.12 + Vec3::Y * 0.05) * up * scale;
                let mut end = toes.lerp(whole, level) + away;
                if up > 0.0 && !face.outline.is_empty() {
                    end += Vec3::Y * 0.06 * up * scale;
                }
                let end = face.around(end, l.ball + 0.05 * scale, l.ankle.y, 2.5 * up);
                Limb {
                    end,
                    joint: Vec3::ZERO,
                    turn: world
                        * Quat::from_rotation_y(
                            turned(yaw_of(face.front), yaw_of(into)) * (1.0 - level),
                        )
                        * Quat::from_rotation_x((-0.25 + 0.4 * up) * (1.0 - level)),
                    bend: 0.0,
                }
            })
        };
        let mut feet = feet_at(time);
        // As high as the lower leg lets it. A foot that goes around an edge does not pull at once.
        let mut high = 0.0;
        for k in -6..=6 {
            let time = time + k as f32 * 0.03;
            let middle = middle_at(four.body(time));
            let mut own = middle.y + l.ankle.y + 0.78 * l.leg();
            for foot in &feet_at(time) {
                let far = (foot.end - middle).with_y(0.0).length().min(0.7 * l.leg());
                let most = foot.end.y + ((0.985 * l.leg()).powi(2) - far * far).sqrt();
                own = lower(own, most, 0.03 * scale);
            }
            high += own / 13.0;
        }
        // Into a low room on hands and knees
        let creeps = if face.low {
            ease((left + 1.6) / 1.5)
        } else {
            0.0
        };
        let knees = face.middle[face.count].y + 0.42 * l.leg();
        high = lerp(high, high.min(knees), creeps);
        let hips = middle.with_y(high) - Vec3::Y * l.joint.y;
        // At the edge the body bends over it.
        let over = ease((left + 2.4) / 1.4) * (1.0 - ease((left + 0.8) / 0.8));
        let over = over.max(1.5 * creeps);
        let sway = (four.tracks[0].at(time).1 - four.tracks[1].at(time).1) * -0.08;
        let turn = |part: f32| {
            world
                * Quat::from_rotation_z(sway * part)
                * Quat::from_rotation_x(0.12 + 0.55 * over * part)
        };
        let chest = turn(1.0);
        let shoulder = self.build.shoulder;
        let hands = [0, 1].map(|side| {
            let (i, up) = four.tracks[2 + side].at(time);
            let h = hold(2 + side, i);
            let own = hips + chest * (shoulder * vec3(sign(side), 1.0, 1.0));
            // Fingers go up, and around what is round.
            let around = -h.normal.dot(world * Vec3::X) * sign(side);
            let inward = world * Vec3::NEG_X * sign(side);
            let flat = ease((h.normal.y - 0.45) / 0.35);
            let way = (Vec3::Y + inward * (0.25 + 0.9 * around.abs())).lerp(face.front, flat);
            let x = (way - h.normal * h.normal.dot(way)).normalize_or(Vec3::Y) * sign(side);
            let turn = axes(x, h.normal);
            let palm = vec3(sign(side) * 0.07, -0.03, 0.0) * scale;
            let end = h.place - turn * palm + (h.normal * 0.1 + Vec3::NEG_Y * 0.02) * up * scale;
            Limb {
                end: face.around(end, 0.06 * scale, -0.03, 24.0 * up),
                joint: own + world * vec3(sign(side) * 0.55, -0.35, -0.3) * scale,
                turn,
                bend: 0.22 + 0.15 * (1.0 - flat),
            }
        });
        for (side, foot) in feet.iter_mut().enumerate() {
            // A foot below a ledge lets go when the body is above it, and the knee goes to the side.
            let hip = hips + world * (l.joint * vec3(sign(side), 1.0, 1.0));
            let out = face.clear(hip, foot.end, 0.07 * scale);
            foot.end -= face.front * out;
            let free = ease(out / (0.2 * scale));
            let hangs = world * Quat::from_rotation_x(0.7);
            foot.turn = foot.turn.slerp(hangs, free);
            let middle = hip.lerp(foot.end, 0.5);
            let way = (foot.end - hip).normalize_or(Vec3::NEG_Y);
            let bend = (l.thigh.powi(2) - 0.25 * hip.distance_squared(foot.end)).max(1e-4);
            // The knee bends to the front as far as there is room, and else to the side.
            let front = face.front.reject_from_normalized(way);
            let front = front.normalize_or(face.front);
            let aside = world * Vec3::X * sign(side);
            let knee = middle + front * 0.5 * bend.sqrt();
            let room = face.room(knee, 0.08 * scale) + 0.5 * bend.sqrt();
            let most = lerp(0.635, -0.3, free);
            let ahead = lower(most, room / bend.sqrt(), 0.1).max(-0.8);
            let knee = front * ahead + aside * (1.0 - ahead * ahead).sqrt();
            foot.joint = middle + (knee + Vec3::Y * 0.1) * 0.8 * scale;
        }
        let look = if down {
            0.5
        } else {
            -0.35 + 0.6 * ease(left * 0.5 + 1.0)
        };
        let aside = 0.25 * (time * TAU * 0.21).sin() + if down { 0.6 } else { 0.0 };
        Frame {
            hips,
            turns: [
                turn(0.3),
                turn(0.7),
                chest,
                world * Quat::from_rotation_y(aside) * Quat::from_rotation_x(look),
            ],
            hands,
            feet,
        }
    }
}

/// The way to the foot of a climb, around what stands below `top`.
fn around(start: Vec3, foot: Vec3, top: Vec3) -> Vec<Vec3> {
    let (a, b) = ((start - top).with_y(0.0), (foot - top).with_y(0.0));
    let by = turned(yaw_of(a), yaw_of(b));
    let count = (by.abs() / 0.8) as usize;
    let far = b.length() + 0.25;
    let mut all: Vec<Vec3> = (1..=count)
        .map(|i| {
            let yaw = yaw_of(a) + by * i as f32 / (count + 1) as f32;
            top.with_y(foot.y) + Quat::from_rotation_y(yaw) * Vec3::Z * far
        })
        .collect();
    all.push(foot);
    all
}

impl Play {
    /// Jumps with both feet to a place: over a puddle, onto a box of up to 0.6 m, down from a wall, or on
    /// the spot for joy. More than 1.5 m needs a run-up, see [`Play::leap`].
    pub fn jump(&mut self, role: Role, time: f32, to: Vec3) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role);
        let far = (to - start.at).with_y(0.0).length();
        let time = if far > 0.1 {
            self.actor(role).way.turn(time, yaw_of(to - start.at))
        } else {
            time
        };
        let from = self.mark(role);
        let feet = |play: &Self| [0, 1].map(|s| play.actors[role.0].way.foot(s, f32::MAX).ankle);
        let before = feet(self);
        let to = to.with_y(
            self.ground
                .between(to, to.y - 0.3, to.y + 0.3)
                .unwrap_or(to.y),
        );
        let rise = to.y - from.at.y;
        let leg = self.actors[role.0].leg();
        let high = (0.2f32).max(rise + 0.14) + 0.07 * far;
        let mut flight = self.flight(role, from, to, high, rise);
        let land = time + flight.hits();
        let there = Spot { at: to, ..from };
        self.actor(role)
            .way
            .carried(&[(land - 0.03, from), (land, there)]);
        flight.feet = [before, feet(self)];
        let fall = flight.falls().y.abs();
        flight.deep[1] = (0.05 * fall).clamp(0.1, 0.42) * leg;
        flight.times[3] = (2.6 * flight.deep[1] / fall.max(0.5)).clamp(0.1, 0.35);
        self.bangs.push((land, (0.12 * fall).min(0.9)));
        let end = time + flight.long();
        let bout = Bout::new(time, end, (0.0, 0.12), Kind::Flight(Arc::new(flight)));
        self.begin_bout(role, bout);
        self.actor(role).way.rest(end);
        end
    }

    fn flight(&self, role: Role, from: Spot, to: Vec3, high: f32, rise: f32) -> Flight {
        let l = &self.actors[role.0].build.legs;
        let stand = |at: Vec3| at + Vec3::Y * (l.hips - 0.012 * l.leg());
        let deep = 0.27 * l.leg();
        let tip = 0.75 * l.ball;
        let up = (2.0 * G * high).sqrt();
        let air = (up + (up * up - 2.0 * G * (rise - tip)).max(0.0).sqrt()) / G;
        let push = 1.9 * (deep + tip) / up;
        let way = (to - from.at).with_y(0.0);
        // It is on its way already while it pushes, and still after it is down.
        let level = way / (air + 0.5 * push + 0.09);
        let leaves = stand(from.at) + level * 0.5 * push + Vec3::Y * tip;
        let speed = level + Vec3::Y * up;
        let lands = leaves + speed * air - Vec3::Y * 0.5 * G * air * air;
        Flight {
            from: stand(from.at),
            to: stand(to),
            leaves,
            lands,
            speed,
            deep: [deep, deep],
            times: [0.42, push, air, 0.18],
            yaw: from.yaw,
            feet: [[Vec3::ZERO; 2]; 2],
            water: None,
            dives: false,
        }
    }

    /// Runs to `edge` and leaps with one long step to `to`: over a brook, a ditch or a gap between roofs, up
    /// to about 3.5 m. It runs on for some steps there, so leave 1.5 m behind `to`.
    pub fn leap(&mut self, role: Role, time: f32, edge: Vec3, to: Vec3) -> f32 {
        let time = self.stand(role, time);
        let height = |play: &Self, p: Vec3| {
            p.with_y(play.ground.between(p, p.y - 0.4, p.y + 0.4).unwrap_or(p.y))
        };
        let (edge, to) = (height(self, edge), height(self, to));
        let front = (to - edge).with_y(0.0).normalize_or(Vec3::Z);
        let (leaves, lands, first) = self.actor(role).way.leap(time, edge, to);
        let far = (to - edge).with_y(0.0).length();
        // As high as the time in the air asks for
        let high = (G * (lands - leaves).powi(2) / 8.0).min(0.2 + 0.12 * far);
        let step = Leap {
            front,
            first,
            high,
            from: edge.y,
            lands: to.y,
        };
        let bout = Bout::new(leaves, lands, (0.0, 0.0), Kind::Leap(step));
        self.begin_bout(role, bout);
        self.bangs.push((lands, 0.35));
        let on = to + front * 1.5;
        let on = height(self, on);
        self.actor(role).way.run_out(lands, on)
    }

    /// Jumps into the water, feet first. `place` is on its surface, 0.8 to 2 m before the edge where someone
    /// stands. It comes up and stays there as after [`Play::swim`].
    pub fn jump_in(&mut self, role: Role, time: f32, place: Vec3) -> f32 {
        self.plunge(role, time, place, false)
    }

    /// Dives into the water, hands first, 1.5 to 3 m before the edge, and comes up further on. The water has
    /// to be 1.5 m deep. [`Play::swim`] goes on from there.
    pub fn dive(&mut self, role: Role, time: f32, place: Vec3) -> f32 {
        self.plunge(role, time, place, true)
    }

    fn plunge(&mut self, role: Role, time: f32, place: Vec3, dives: bool) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role);
        let time = self.actor(role).way.turn(time, yaw_of(place - start.at));
        let from = self.mark(role);
        let before = [0, 1].map(|s| self.actors[role.0].way.foot(s, f32::MAX).ankle);
        let (leg, tall) = {
            let a = &self.actors[role.0];
            (a.leg(), a.tall())
        };
        // For the hips: a dive is over when they get to the water.
        let sinks = if dives { 0.0 } else { -0.55 * leg };
        let goal = place - Vec3::Y * (self.actors[role.0].build.legs.hips + sinks);
        let high = if dives { 0.3 } else { 0.28 };
        let mut flight = self.flight(role, from, goal, high, goal.y - from.at.y);
        flight.dives = dives;
        flight.feet = [before; 2];
        let v = flight.falls();
        let floor = self.ground.between(place, f32::MIN, place.y);
        let depth = floor.map_or(9.0, |y| place.y - y);
        let room = if dives {
            depth - 0.75
        } else {
            depth - leg - 0.1
        };
        // It goes down by speed * soft / e.
        let soft = (room.clamp(0.25, 1.3) * std::f32::consts::E / v.y.abs().max(1.0)).min(0.55);
        flight.water = Some((place.y, soft));
        flight.times[3] = soft;
        let wet = time + flight.hits();
        let ends = place + v.with_y(0.0) * soft * 0.97;
        let long = flight.long();
        let y = floor.map_or(place.y - tall, |y| y.max(place.y - tall));
        let spot = |at: Vec3| Spot {
            at: at.with_y(y),
            ..from
        };
        self.actor(role).way.carried(&[
            (wet - 0.03, from),
            (wet, spot(place)),
            (time + long, spot(ends)),
        ]);
        let begin = wet + soft * 1.7;
        self.begin_bout(
            role,
            Bout::new(
                time,
                time + long,
                (0.0, 0.0),
                Kind::Flight(Arc::new(flight)),
            ),
        );
        self.tread(role, begin, ends.with_y(place.y), from.yaw);
        self.actor(role).way.rest(begin + 1.3);
        begin + 1.3
    }

    /// Climbs a tree, a rock or a wall without a ladder: from where someone is to `top`, a place to stand on
    /// above, or down from there when `top` is below. Hands and feet find the surface of the set, also around
    /// a roof that sticks out up to half a meter. When a trunk goes on above, it climbs beside it. Where the
    /// room above is too low to stand it ends on its knees, and can [`Play::crawl`] on. `top` is 0.3 to
    /// 0.6 m behind the upper edge.
    pub fn scramble(&mut self, role: Role, time: f32, top: Vec3) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role);
        let down = top.y < start.at.y;
        let way = (top - start.at).with_y(0.0).normalize_or(start.front());
        let (low, high) = if down {
            (top, start.at)
        } else {
            (start.at, top)
        };
        let Some(face) = self.way_up(role, low, high, if down { -way } else { way }) else {
            // Nothing to hold: around it
            return self.actor(role).way.walk(time, &[top], 1.0);
        };
        let front = face.front;
        let foot = face.middle[0] - front * 0.42 * self.actors[role.0].scale();
        let foot = foot.with_y(low.y);
        let edge = high;
        let (from, to) = if down { (edge, foot) } else { (foot, edge) };
        let time = if (start.at - from).with_y(0.0).length() > 0.04 {
            let around = if down {
                vec![from]
            } else {
                around(start.at, from, high)
            };
            self.actor(role).way.walk(time, &around, 1.0)
        } else {
            time
        };
        let time = self.actor(role).way.turn(time, yaw_of(front));
        let four = Four::new(face.count as f32, 2.0, 0.7, true);
        let stays_low = face.low && !down;
        let (take, leave) = (1.0, if stays_low { 1.4 } else { 1.0 });
        let end = time + take + four.long + leave;
        if stays_low {
            let begin = time + take + four.long - 0.8;
            let kneels = (begin, begin + 0.7, Posture::Kneel(0.0));
            self.actor(role).postures.push(kneels);
        }
        let spot = |at: Vec3| Spot {
            at,
            yaw: yaw_of(front),
        };
        let long = four.long;
        self.actor(role)
            .way
            .carried(&[(time + take, spot(from)), (time + take + long, spot(to))]);
        let kind = Kind::Scale(Arc::new(face), four, down);
        self.begin_bout(role, Bout::new(time, end, (take, leave), kind));
        self.actor(role).way.rest(end);
        end
    }

    /// The holds on the side that is nearest to `front` and free above: around a trunk that goes on, for
    /// example.
    fn way_up(&self, role: Role, low: Vec3, high: Vec3, front: Vec3) -> Option<Face> {
        let scale = self.actors[role.0].scale();
        let is_free = |front: Vec3| {
            let side = Vec3::Y.cross(front) * 0.17 * scale;
            [0.35, 0.8, 1.3].iter().all(|y| {
                [-1.0, 0.0, 1.0].iter().all(|x| {
                    let from = high + side * *x - front * 0.9 + Vec3::Y * *y * scale;
                    self.ground.wall(from, front * 0.95).is_none()
                })
            })
        };
        let ways = (0..19).map(|i| {
            let by = ((i + 1) / 2) as f32 * if i % 2 == 0 { -1.0 } else { 1.0 };
            Quat::from_rotation_y(by * 20f32.to_radians()) * front
        });
        ways.filter(|f| is_free(*f))
            .find_map(|f| self.face(role, low, high, f))
            .or_else(|| self.face(role, low, high, front))
    }

    /// The holds between two heights, for someone who looks to `front`.
    fn face(&self, role: Role, low: Vec3, high: Vec3, front: Vec3) -> Option<Face> {
        let build = &self.actors[role.0].build;
        let (l, scale) = (&build.legs, build.scale);
        let tall = high.y - low.y;
        if tall < 0.3 {
            return None;
        }
        let side = Quat::from_rotation_y(yaw_of(front)) * Vec3::X;
        // Seen from before the wall, along a level line through `high`
        let far = (high - low).with_y(0.0).dot(front).max(0.0) + 0.6;
        let look = |x: f32, y: f32| {
            let from = high.with_y(y) + side * x - front * far;
            self.ground.wall(from, front * (far + 0.8))
        };
        let see = |x: f32, y: f32| {
            let middle = look(0.0, y);
            // Around a trunk that is thinner than the shoulders
            (0..12)
                .filter_map(|i| look(x * (1.0 - 0.08 * i as f32), y))
                .find(|(p, _)| middle.is_none_or(|m| (*p - m.0).dot(front) < 0.2))
        };
        // Two holds for each step
        let count = 2 * (tall / (0.33 * scale)).round().max(1.0) as usize;
        let step = tall / count as f32;
        let edge = (0..60)
            .map(|i| high.y - 0.02 - 0.02 * i as f32)
            .find_map(|y| look(0.0, y))?;
        let top = |x: f32, deep: f32| {
            let at = edge.0 + side * x + front * deep;
            let y = self.ground.between(at, high.y - 0.25, high.y + 0.25);
            Hold {
                place: at.with_y(y.unwrap_or(high.y)),
                normal: Vec3::Y,
            }
        };
        let hold = |x: f32, y: f32, deep: f32| {
            if y > high.y - 0.03 {
                return top(x, deep);
            }
            see(x, y).map_or_else(
                || Hold {
                    place: (edge.0 + side * x).with_y(y),
                    normal: -front,
                },
                |(place, normal)| Hold { place, normal },
            )
        };
        let reach = l.hips + build.shoulder.y + 0.32 * scale;
        // What sticks out above, up to half a meter
        let lines = (tall / FINE) as usize;
        let line: Vec<f32> = (0..=lines)
            .map(|i| {
                let y = low.y + i as f32 * FINE;
                look(0.0, y.max(low.y + 0.02).min(high.y - 0.02))
                    .map_or(edge.0.dot(front), |p| p.0.dot(front))
            })
            .collect();
        let out_to = |from: f32, to: f32| {
            let i = |y: f32| ((y - low.y) / FINE).clamp(0.0, lines as f32) as usize;
            line[i(from)..=i(to)]
                .iter()
                .copied()
                .fold(f32::MAX, f32::min)
        };
        let surface = |y: f32| out_to(y, y);
        let push: Vec<f32> = (0..=count)
            .map(|i| {
                let y = low.y + i as f32 * step;
                if i == count {
                    return 0.0;
                }
                let out = surface(y + 0.02) - out_to(y + 0.25 * scale, y + 1.75 * scale);
                (out - 0.1 * scale).clamp(0.0, 0.5 * scale)
            })
            .collect();
        let sticks_out = push.iter().any(|p| *p > 0.02);
        // Right below what sticks out there is no room for a foot.
        let foot_at = |y: f32| {
            let is_free = |y: &f32| surface(*y) - out_to(*y, *y + l.ankle.y + 0.07) < 0.08 * scale;
            (0..8)
                .map(|k| y - k as f32 * FINE)
                .find(|y| *y > high.y - 0.03 || is_free(y))
                .unwrap_or(y)
        };
        // Hands take the edge of a roof when the wall below it is too far.
        let hand_at = |i: usize, y: f32| {
            let near = surface((i as f32).mul_add(step, low.y) + 0.02) - push[i] - 0.1 * scale;
            let own = (i as f32).mul_add(step, low.y) + l.hips + build.shoulder.y - 0.25 * scale;
            if push[i] > 0.12 && y > high.y - 0.03 && own < high.y + 0.1 * scale {
                // The top is out of reach from out there.
                return high.y - 0.07;
            }
            if push[i] < 0.12 || y > high.y - 0.03 || surface(y) - near < 0.2 * scale {
                return y;
            }
            (0..18)
                .map(|k| y + k as f32 * FINE)
                .take_while(|y| *y < high.y + FINE)
                .find(|y| *y > high.y - 0.03 || surface(*y) - near < 0.12 * scale)
                .map_or(y, |y| y + 0.03)
        };
        let outline: Vec<f32> = if sticks_out {
            let wide: Vec<f32> = (0..=lines)
                .map(|i| {
                    let y = low.y + i as f32 * FINE;
                    out_to(y - 0.16, y + 0.12)
                })
                .collect();
            (0..=lines)
                .map(|i| {
                    let part = &wide[i.saturating_sub(3)..=(i + 3).min(lines)];
                    part.iter().sum::<f32>() / part.len() as f32
                })
                .collect()
        } else {
            Vec::new()
        };
        let roof = (self.ground).between(
            high,
            high.y + 0.4,
            high.y + self.actors[role.0].tall() + 0.15,
        );
        let mut holds: [Vec<Hold>; 4] = Default::default();
        for i in 0..=count {
            let y = low.y + i as f32 * step;
            for (k, hold_of) in holds.iter_mut().enumerate() {
                let x = sign(k % 2);
                hold_of.push(if k > 1 {
                    // No two holds are at the same height.
                    let own = 0.04 * ((i * 7 + k * 5) % 5) as f32 - 0.08;
                    hold(
                        x * 0.2 * scale,
                        hand_at(i, y + reach + own),
                        0.1 + 0.02 * k as f32,
                    )
                } else if i == 0 {
                    let place = edge.0.with_y(low.y) + side * x * 0.09 * scale - front * 0.02;
                    let near = see(x * 0.09 * scale, low.y + 0.15).map_or(place, |h| h.0);
                    Hold {
                        place: near.with_y(low.y) - front * 0.33 * scale,
                        normal: Vec3::Y,
                    }
                } else {
                    hold(x * 0.13 * scale, foot_at(y), 0.12)
                });
            }
        }
        let middle = (0..=count)
            .map(|i| hold(0.0, low.y + i as f32 * step + 0.02, 0.1).place)
            .enumerate()
            .map(|(i, p)| p.with_y(low.y + i as f32 * step))
            .collect();
        Some(Face {
            holds,
            middle,
            front,
            count,
            push,
            outline,
            low: roof.is_some(),
        })
    }
}
