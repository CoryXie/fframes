//! Someone who is lifted up, swung around, or thrown into the air and caught.

use std::f32::consts::PI;
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use super::G;
use crate::play::actor::{Actor, Build};
use crate::play::gait::{Spot, ease, turned};
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, sign};
use crate::play::{Look, Play, Role};

/// What [`Play::lift`] does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lift {
    /// Up on straight arms for so many seconds.
    High(f32),
    /// Up to the breast and so many times around, with flying legs.
    Around(usize),
    /// Up, and so many times into the air: about 40 cm, and into the hands again.
    Toss(usize),
}

/// The moments of a lift, from its start.
#[derive(Debug, Clone, Copy)]
struct Key {
    time: f32,
    /// The hips of the one above over the ground, and how fast they go up
    high: f32,
    speed: f32,
    /// How far the hips are in front of the other one
    out: f32,
    /// How deep the knees of the one below bend
    dip: f32,
    /// How far the arms of the one above are spread, and the legs go to the back
    spread: f32,
    fold: f32,
}

/// Two people in a lift.
#[derive(Debug, Clone)]
pub(in crate::play) struct Lifted {
    start: f32,
    keys: Vec<Key>,
    /// Where the one below stands, 30 times in a second
    spots: Vec<Spot>,
    /// Of the one below and of the one above
    builds: [Build; 2],
    /// As high as the hands get
    top: f32,
}

const RATE: f32 = 30.0;
/// How long the bodies take to begin and to end.
const FADE: f32 = 0.5;

impl Lifted {
    fn spot(&self, time: f32) -> Spot {
        let at = ((time - self.start) * RATE).clamp(0.0, (self.spots.len() - 1) as f32);
        let (a, b) = (
            self.spots[at as usize],
            self.spots[(at as usize + 1).min(self.spots.len() - 1)],
        );
        Spot {
            at: a.at.lerp(b.at, at.fract()),
            yaw: a.yaw + turned(a.yaw, b.yaw) * at.fract(),
        }
    }

    fn key(&self, time: f32) -> Key {
        let t = time - self.start;
        let keys = &self.keys;
        let i = keys.partition_point(|k| k.time <= t);
        if i == 0 {
            return keys[0];
        }
        if i == keys.len() {
            return keys[i - 1];
        }
        let (a, b) = (keys[i - 1], keys[i]);
        let long = b.time - a.time;
        let x = (t - a.time) / long;
        let (x2, x3) = (x * x, x * x * x);
        let soft = |u: f32, v: f32| u + (v - u) * ease(x);
        Key {
            time: t,
            high: a.high * (2.0 * x3 - 3.0 * x2 + 1.0)
                + a.speed * long * (x3 - 2.0 * x2 + x)
                + b.high * (3.0 * x2 - 2.0 * x3)
                + b.speed * long * (x3 - x2),
            speed: 0.0,
            out: soft(a.out, b.out),
            dip: soft(a.dip, b.dip),
            spread: soft(a.spread, b.spread),
            fold: soft(a.fold, b.fold),
        }
    }

    /// The hips and the turn of the one above, and where its waist is held.
    fn above(&self, time: f32) -> (Vec3, Quat, [Vec3; 2]) {
        let (spot, key) = (self.spot(time), self.key(time));
        let b = &self.builds[1];
        let hips = spot.at + spot.front() * key.out + Vec3::Y * key.high;
        let turn = spot.turn() * Quat::from_rotation_y(PI) * Quat::from_rotation_x(0.16 * key.fold);
        let waist = [0, 1].map(|side| {
            // The left hand of the one below is at the right side.
            let wide = b.legs.joint.x.abs() + 0.075 * b.scale;
            hips + turn * vec3(-sign(side) * wide, 0.11 * b.scale, 0.02 * b.scale)
        });
        (hips, turn, waist)
    }

    /// The hips, the turn of the breast and the left and the right shoulder of the one below.
    fn below(&self, time: f32) -> (Vec3, Quat, [Vec3; 2]) {
        let (spot, key) = (self.spot(time), self.key(time));
        let a = &self.builds[0];
        let lean = 1.6 * key.dip - 0.1 * key.fold;
        let back = 0.25 * key.dip + 0.05 * lean;
        let hips = spot.at + Vec3::Y * (a.legs.hips - key.dip - 0.012 * a.legs.leg())
            - spot.front() * back;
        let chest = spot.turn() * Quat::from_rotation_x(lean);
        let shoulders = [0, 1].map(|s| hips + chest * (a.shoulder * vec3(sign(s), 1.0, 1.0)));
        (hips, chest, shoulders)
    }
}

impl Actor {
    /// The one below, over how the feet step.
    pub(in crate::play) fn lifts(&self, base: &Frame, plan: &Lifted, time: f32) -> Frame {
        let scale = self.build.scale;
        let world = plan.spot(time).turn();
        let (hips, chest, shoulders) = plan.below(time);
        let (_, over, waist) = plan.above(time);
        let mut to = *base;
        to.hips = hips;
        let high = plan.key(time).fold;
        let low = world.slerp(chest, 0.4);
        to.turns = [
            low,
            world.slerp(chest, 0.7),
            chest,
            world * Quat::from_rotation_x(0.08 - 0.5 * high),
        ];
        for side in 0..2 {
            let x = sign(side);
            to.feet[side].joint =
                hips.lerp(to.feet[side].end, 0.5) + world * vec3(0.3 * x, 0.0, 0.6) * scale;
            // Hands wait where they let go.
            let over_it = (waist[side].y - plan.top).max(0.0);
            let free = ease(over_it / 0.12);
            let end = waist[side].with_y(waist[side].y - over_it)
                + world * Vec3::X * x * 0.05 * free * scale;
            let fingers = over * vec3(0.0, 0.25, -1.0).normalize();
            let out = world * Vec3::X * x;
            let held = axes(fingers * x, out.reject_from_normalized(fingers).normalize());
            let open = axes(
                world * vec3(0.0, 0.8, 0.6) * x,
                world * vec3(x * 0.8, -0.36, 0.48).normalize(),
            );
            to.hands[side] = Limb {
                end,
                joint: shoulders[side] + world * vec3(x * 0.5, -0.5, 0.0) * scale,
                turn: held.slerp(open, free),
                bend: 0.3,
            };
        }
        to
    }

    /// The one above.
    pub(in crate::play) fn lifted(&self, plan: &Lifted, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let key = plan.key(time);
        let (hips, turn, _) = plan.above(time);
        let (_, below, shoulders) = plan.below(time);
        let spot = plan.spot(time);
        let level = spot.turn() * Quat::from_rotation_y(PI);
        let floor = spot.at + spot.front() * key.out;
        let chest = turn * Quat::from_rotation_x(0.06 * key.fold);
        let hands = [0, 1].map(|side| {
            let x = sign(side);
            let own = hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            // On the shoulders of the other one: the left hand on the right one
            let on = shoulders[1 - side] + below * vec3(0.0, 0.055, 0.05) * scale;
            let far = (on - own).length();
            let most = 0.97 * self.build.arm;
            let on = own + (on - own) * (most / far).min(1.0);
            // Up there they are out of reach.
            let spread = key.spread.max(ease((far / most - 1.0) / 0.45));
            let fingers = level * vec3(-x * 0.15, 0.0, 1.0).normalize();
            let hold = Limb {
                end: on,
                joint: own + level * vec3(x * 0.6, -0.1, -0.1) * scale,
                turn: axes(fingers * x, Vec3::Y),
                bend: 0.25,
            };
            let way = vec3(x * 0.9, 0.4, 0.12).normalize();
            let free = Limb {
                end: own + chest * way * most,
                joint: own + chest * vec3(x * 0.5, 0.0, -0.3) * scale,
                turn: chest * axes(way * x, vec3(-x * 0.4, 0.9, 0.0).normalize()),
                bend: 0.08,
            };
            hold.mix(free, spread)
        });
        let feet = [0, 1].map(|side| {
            let x = sign(side);
            let root = hips + turn * (l.joint * vec3(x, 1.0, 1.0));
            let ground = floor + level * (l.ankle * vec3(x, 1.0, 1.0));
            let ground = ground.with_y(spot.at.y + l.ankle.y);
            // One leg goes up more than the other one.
            let fold = key.fold * if side == 0 { 1.0 } else { 0.72 };
            let way = |angle: f32| turn * vec3(x * 0.05, -angle.cos(), -angle.sin()).normalize();
            let knee = root + way(0.18 * fold) * l.thigh;
            let hangs = knee + way(0.18 * fold + 1.05 * fold) * l.shin * 0.995;
            let free = ease((key.high - l.hips + 0.01) / (0.16 * scale));
            let end = ground.lerp(hangs, free);
            let long = Quat::from_rotation_x(0.9 * free + 1.1 * fold * free);
            Limb {
                end,
                joint: root.lerp(end, 0.5) + level * vec3(x * 0.25, 0.0, 0.6) * scale,
                turn: level * long,
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [
                turn,
                turn.slerp(chest, 0.5),
                chest,
                level * Quat::from_rotation_x(0.1 + 0.3 * key.fold),
            ],
            hands,
            feet,
        }
    }
}

impl Play {
    /// `a` goes to `b`, takes them at the waist and lifts them up. Then `b` stands before `a` again. `a`
    /// should be as tall as `b` or taller, and needs 1 m of free room around, and 2.8 m above for a
    /// [`Lift::Toss`].
    pub fn lift(&mut self, a: Role, b: Role, time: f32, lift: Lift) -> f32 {
        let builds = [a, b].map(|r| self.actors[r.0].build.clone());
        let size = builds[0].scale.max(builds[1].scale);
        let apart = 0.44 * size;
        let (there, _) = self.meet(a, b, time, apart, 1.0);
        let start = there + 0.1;
        let stands = builds[1].legs.hips - 0.012 * builds[1].legs.leg();
        let shoulder = builds[0].legs.hips + builds[0].shoulder.y;
        let waist = 0.11 * builds[1].scale;
        let near = 0.31 * size;
        let arms = ((0.95 * builds[0].arm).powi(2) - near * near)
            .max(0.0)
            .sqrt();
        let high = match lift {
            Lift::Around(_) => shoulder - 0.14 * size - waist,
            _ => shoulder + arms - waist,
        };
        let high = high.max(stands + 0.16 * size);
        let first = Key {
            time: 0.0,
            high: stands,
            speed: 0.0,
            out: apart,
            dip: 0.0,
            spread: 0.0,
            fold: 0.0,
        };
        let mut keys = vec![first];
        let mut add = |long: f32, change: &dyn Fn(&mut Key)| {
            let mut key = keys[keys.len() - 1];
            key.time += long;
            key.speed = 0.0;
            change(&mut key);
            keys.push(key);
            key.time
        };
        add(0.5, &|_| ());
        let leg = builds[0].legs.leg();
        add(0.45, &|k| {
            (k.high, k.dip) = (stands - 0.09 * builds[1].scale, 0.15 * leg);
        });
        let is_high = !matches!(lift, Lift::Around(_));
        let up = add(if is_high { 0.85 } else { 0.6 }, &|k| {
            (k.high, k.dip, k.out) = (high, 0.0, near);
            (k.fold, k.spread) = (1.0, 0.0);
        });
        let mut turns = None;
        match lift {
            Lift::High(seconds) => {
                add(0.5, &|k| k.spread = 1.0);
                add((seconds - 1.0).max(0.1), &|_| ());
                add(0.5, &|k| k.spread = 0.0);
            }
            Lift::Around(count) => {
                // One step for each 50 degrees
                let count = count.max(1) * 7;
                let begins = up - 0.25;
                let yaw = self.mark(a).yaw;
                let spot = self.mark(a);
                let spots: Vec<Spot> = (1..=count)
                    .map(|i| Spot {
                        yaw: yaw + 2.0 * PI * i as f32 / 7.0,
                        ..spot
                    })
                    .collect();
                let end = self.actor(a).way.steps(start + begins, &spots, 0.34, 0);
                let long = (end - start - up - 0.15).max(0.2);
                add(0.35, &|k| k.fold = 1.25);
                add((long - 0.7).max(0.1), &|_| ());
                add(0.35, &|k| k.fold = 1.0);
                turns = Some(end);
            }
            Lift::Toss(count) => {
                let speed = 2.8f32;
                let flight = 2.0 * speed / G;
                add(0.3, &|k| k.spread = 1.0);
                for _ in 0..count.max(1) {
                    add(0.34, &|k| {
                        (k.high, k.dip) = (high - 0.27 * size, 0.1 * leg);
                    });
                    add(0.2, &|k| {
                        (k.high, k.speed, k.dip) = (high, speed, 0.0);
                    });
                    add(flight * 0.5, &|k| {
                        k.high = high + speed * speed / (2.0 * G);
                        k.fold = 0.6;
                    });
                    add(flight * 0.5, &|k| {
                        (k.high, k.speed) = (high, -speed);
                        k.fold = 1.0;
                    });
                    add(0.2, &|k| {
                        (k.high, k.dip) = (high - 0.27 * size, 0.1 * leg);
                    });
                }
                add(0.45, &|k| (k.high, k.dip) = (high, 0.0));
            }
        }
        add(0.8, &|k| {
            (k.high, k.dip, k.out) = (stands - 0.05 * builds[1].scale, 0.13 * leg, apart);
            (k.fold, k.spread) = (0.0, 0.0);
        });
        add(0.4, &|k| (k.high, k.dip) = (stands, 0.0));
        let end = start + add(FADE, &|_| ());
        let end = end.max(turns.unwrap_or(end));
        let count = ((end - start) * RATE).ceil() as usize + 1;
        let spots: Vec<Spot> = (0..count)
            .map(|i| {
                let t = start + i as f32 / RATE;
                self.actors[a.0].way.middle(t).spot
            })
            .collect();
        let before = |s: &Spot| Spot {
            at: s.at + s.front() * apart,
            yaw: s.yaw + PI,
        };
        let along: Vec<(f32, Spot)> = (spots.iter().enumerate())
            .filter(|(i, _)| *i as f32 / RATE > 1.0)
            .step_by(3)
            .map(|(i, s)| (start + i as f32 / RATE, before(s)))
            .collect();
        if turns.is_some() {
            self.actor(b).way.carried(&along);
        }
        // Hands let go of what flies.
        let top = high + waist + spots[0].at.y;
        let plan = Arc::new(Lifted {
            start,
            keys,
            spots,
            builds,
            top,
        });
        let fades = (FADE, FADE);
        let bout = Bout::new(start, end, fades, Kind::Lifts(plan.clone()));
        self.begin_bout(a, bout);
        self.begin_bout(b, Bout::new(start, end, fades, Kind::Lifted(a, plan)));
        for (one, other) in [(a, b), (b, a)] {
            self.actor(one).way.rest(end);
            self.look(one, there, Look::Role(other));
            self.actor(one)
                .touches
                .push((there - 1.5, end + 0.5, other));
        }
        end
    }
}
