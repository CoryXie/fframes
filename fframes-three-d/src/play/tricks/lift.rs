//! Someone who is lifted up, swung around, or thrown into the air and caught.

use std::f32::consts::PI;
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use super::G;
use crate::play::actor::{Actor, Build};
use crate::play::gait::{Spot, ease, turned};
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, flat, sign};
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
    /// Up into the air, where the other one does a somersault to the back and lands on both feet. It needs
    /// 2.9 m of height and 1.5 m of free room behind the other one.
    Flip,
}

/// The moments of a lift, from its start.
#[derive(Debug, Clone, Copy)]
struct Key {
    time: f32,
    /// The hips of the one above over the ground, and how fast they go up
    high: f32,
    speed: f32,
    /// How far the hips are in front of the one who lifts, and how fast they go there
    out: f32,
    slide: f32,
    /// How deep the knees of those below bend
    dips: [f32; 2],
    /// How far the arms of the one above are spread, and the legs go to the back
    spread: f32,
    fold: f32,
    /// How far it has turned over to the back, and how small it makes itself
    turn: f32,
    tuck: f32,
}

/// The one who catches.
#[derive(Debug, Clone)]
struct Catcher {
    build: Build,
    spot: Spot,
    /// When the first one lets go, and when this one has the other
    times: [f32; 2],
}

/// Two people in a lift, or three.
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
    catcher: Option<Catcher>,
    /// When nobody has it any more
    leaves: Option<f32>,
    /// Who lifts and who catches
    holders: Vec<Role>,
}

const RATE: f32 = 30.0;
/// How long the bodies take to begin and to end.
const FADE: f32 = 0.5;

impl Lifted {
    pub(in crate::play) fn is_held_by(&self, role: Role) -> bool {
        self.holders.contains(&role)
    }

    /// Where the first one stands, or the second one.
    fn stands(&self, who: usize, time: f32) -> Spot {
        match &self.catcher {
            Some(c) if who == 1 => c.spot,
            _ => self.spot(time),
        }
    }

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
        let curve = |p: f32, u: f32, q: f32, v: f32| {
            p * (2.0 * x3 - 3.0 * x2 + 1.0)
                + u * long * (x3 - 2.0 * x2 + x)
                + q * (3.0 * x2 - 2.0 * x3)
                + v * long * (x3 - x2)
        };
        Key {
            time: t,
            high: curve(a.high, a.speed, b.high, b.speed),
            speed: 0.0,
            out: curve(a.out, a.slide, b.out, b.slide),
            slide: 0.0,
            dips: [0, 1].map(|i| soft(a.dips[i], b.dips[i])),
            spread: soft(a.spread, b.spread),
            fold: soft(a.fold, b.fold),
            turn: a.turn + (b.turn - a.turn) * x,
            tuck: soft(a.tuck, b.tuck),
        }
    }

    /// The hips and the turn of the one above, and where its waist is held.
    fn above(&self, time: f32) -> (Vec3, Quat, [Vec3; 2]) {
        let (spot, key) = (self.spot(time), self.key(time));
        let b = &self.builds[1];
        let hips = spot.at + spot.front() * key.out + Vec3::Y * key.high;
        let turn = spot.turn()
            * Quat::from_rotation_y(PI)
            * Quat::from_rotation_x(0.16 * key.fold.max(0.0) - key.turn);
        let waist = [0, 1].map(|side| {
            // The left hand of the one below is at the right side.
            let wide = b.legs.joint.x.abs() + 0.075 * b.scale;
            hips + turn * vec3(-sign(side) * wide, 0.11 * b.scale, 0.02 * b.scale)
        });
        (hips, turn, waist)
    }

    /// The hips, the turn of the breast and the left and the right shoulder of one below.
    fn below(&self, who: usize, time: f32) -> (Vec3, Quat, [Vec3; 2]) {
        let (spot, key) = (self.stands(who, time), self.key(time));
        let a = match &self.catcher {
            Some(c) if who == 1 => &c.build,
            _ => &self.builds[0],
        };
        let dip = key.dips[who];
        let lean = 1.6 * dip - 0.1 * key.fold.max(0.0) * self.holds(who, time);
        let back = 0.25 * dip + 0.05 * lean;
        let hips =
            spot.at + Vec3::Y * (a.legs.hips - dip - 0.012 * a.legs.leg()) - spot.front() * back;
        let chest = spot.turn() * Quat::from_rotation_x(lean);
        let shoulders = [0, 1].map(|s| hips + chest * (a.shoulder * vec3(sign(s), 1.0, 1.0)));
        (hips, chest, shoulders)
    }
}

impl Lifted {
    /// Whether the hands of someone have the one above, `0..1`.
    fn holds(&self, who: usize, time: f32) -> f32 {
        match &self.catcher {
            None => (self.leaves).map_or(1.0, |t| 1.0 - ease((time - t) / 0.25)),
            Some(c) if who == 0 => 1.0 - ease((time - c.times[0]) / 0.25),
            Some(c) => ease((time - c.times[1]) / 0.12 + 1.0),
        }
    }
}

impl Actor {
    /// The one below, over how the feet step.
    pub(in crate::play) fn lifts(
        &self,
        base: &Frame,
        plan: &Lifted,
        who: usize,
        time: f32,
    ) -> Frame {
        let scale = self.build.scale;
        let world = plan.stands(who, time).turn();
        let (hips, chest, shoulders) = plan.below(who, time);
        let (above, over, mut waist) = plan.above(time);
        let holds = plan.holds(who, time);
        if let Some(c) = plan.catcher.as_ref().filter(|_| who == 1) {
            // From behind, and there before the other one comes
            waist = plan.above(time.max(c.times[1])).2;
            waist.swap(0, 1);
        }
        let mut to = *base;
        to.hips = hips;
        let eyes = hips + Vec3::Y * self.build.head;
        let way = above + Vec3::Y * 0.3 * scale - eyes;
        let high = (way.y / way.with_y(0.0).length().max(0.2)).atan();
        let low = world.slerp(chest, 0.4);
        to.turns = [
            low,
            world.slerp(chest, 0.7),
            chest,
            world * Quat::from_rotation_x(-high.clamp(-0.12, 0.45)),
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
            let along = if who == 1 { 1.0 } else { -1.0 };
            let fingers = over * vec3(0.0, 0.25, along).normalize();
            let out = world * Vec3::X * x;
            let held = axes(fingers * x, out.reject_from_normalized(fingers).normalize());
            let open = axes(
                world * vec3(0.0, 0.8, 0.6) * x,
                world * vec3(x * 0.8, -0.36, 0.48).normalize(),
            );
            let has = Limb {
                end,
                joint: shoulders[side] + world * vec3(x * 0.5, -0.5, 0.0) * scale,
                turn: held.slerp(open, free),
                bend: 0.3,
            };
            // Before it catches and after it has thrown
            let ready = if plan.leaves.is_some() {
                // Out of the way of the head
                vec3(x * 0.03, -0.3, 0.22)
            } else if who == 0 {
                vec3(x * 0.04, 0.12, 0.36)
            } else {
                vec3(x * 0.06, 0.16, 0.36)
            };
            let waits = Limb {
                end: shoulders[side] + world * ready * scale,
                turn: open,
                bend: 0.15,
                ..has
            };
            to.hands[side] = waits.mix(has, holds);
        }
        to
    }

    /// The one above.
    pub(in crate::play) fn lifted(&self, plan: &Lifted, time: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let key = plan.key(time);
        let (hips, turn, _) = plan.above(time);
        let (_, below, shoulders) = plan.below(0, time);
        let spot = plan.spot(time);
        let level = spot.turn() * Quat::from_rotation_y(PI);
        let own_level = level * Quat::from_rotation_x(-key.turn);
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
            // At the shins
            let small = Limb {
                end: own + chest * vec3(-x * 0.02, -0.62, 0.62).normalize() * 0.8 * most,
                joint: own + chest * vec3(x * 0.6, -0.3, 0.2) * scale,
                turn: chest * Quat::from_rotation_x(0.9) * flat(side),
                bend: 0.5,
            };
            hold.mix(free, spread).mix(small, key.tuck)
        });
        let feet = [0, 1].map(|side| {
            let x = sign(side);
            let root = hips + turn * (l.joint * vec3(x, 1.0, 1.0));
            let ground = floor + level * (l.ankle * vec3(x, 1.0, 1.0));
            let ground = ground.with_y(spot.at.y + l.ankle.y);
            // One leg goes up more than the other one.
            let other = 0.72 + 0.28 * key.tuck;
            let fold = key.fold * if side == 0 { 1.0 } else { other };
            let way = |angle: f32| turn * vec3(x * 0.05, -angle.cos(), -angle.sin()).normalize();
            // To the back, or the knees to the front
            let (thigh, shin) = if fold < 0.0 {
                (fold, (0.3 - 0.95 * key.tuck) * fold)
            } else {
                (0.18 * fold, 1.23 * fold)
            };
            let knee = root + way(thigh) * l.thigh;
            let hangs = knee + way(shin) * l.shin * 0.995;
            let free = ease((key.high - l.hips + 0.01) / (0.16 * scale));
            let end = ground.lerp(hangs, free);
            let long = Quat::from_rotation_x(0.9 * free + 1.1 * fold.max(0.0) * free);
            Limb {
                end,
                joint: root.lerp(end, 0.5) + own_level * vec3(x * 0.25, 0.0, 0.6) * scale,
                turn: own_level * long,
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [
                turn,
                turn.slerp(chest, 0.5),
                chest,
                own_level * Quat::from_rotation_x(0.1 + 0.3 * key.fold.max(0.0)),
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
        self.raise(a, b, None, time, lift)
    }

    /// `a` lifts `b` and throws them to `c`, who catches them from behind, 1.7 m away. `b` stands before `c`
    /// at the end. It needs 2.6 m of height.
    pub fn throw_to(&mut self, a: Role, b: Role, c: Role, time: f32) -> f32 {
        self.raise(a, b, Some(c), time, Lift::Toss(1))
    }

    /// [`Play::throw_to`] with a somersault to the back on the way. It needs 2.9 m of height.
    pub fn flip_to(&mut self, a: Role, b: Role, c: Role, time: f32) -> f32 {
        self.raise(a, b, Some(c), time, Lift::Flip)
    }

    /// How high a body can go over a place, 9 m without a roof.
    fn roof(&self, at: Vec3) -> f32 {
        let hit = self.ground.roof(at + Vec3::Y * 0.5);
        hit.map_or(9.0, |y| y - at.y)
    }

    fn raise(&mut self, a: Role, b: Role, to: Option<Role>, time: f32, lift: Lift) -> f32 {
        let builds = [a, b].map(|r| self.actors[r.0].build.clone());
        let size = builds[0].scale.max(builds[1].scale);
        let apart = 0.44 * size;
        let (there, _) = self.meet(a, b, time, apart, 1.0);
        let far = 1.7 * size;
        let (there, other) = if let Some(c) = to {
            let spot = self.mark(a);
            let own = Spot {
                at: spot.at + spot.front() * far,
                yaw: spot.yaw + PI,
            };
            let time = self.stand(c, time);
            // Not through the two
            let from = self.mark(c).at - spot.at;
            let side = spot.turn() * Vec3::X;
            let mut places = vec![own.at];
            if from.dot(spot.front()) < far - 0.3 {
                let side = side * if from.dot(side) < 0.0 { -1.0 } else { 1.0 };
                places.insert(0, spot.at + spot.front() * 0.6 * far + side * 0.8 * size);
            }
            let comes = self.goes(c, time, &places, 1.0);
            let comes = self.actor(c).way.turn(comes, own.yaw);
            (there.max(comes - 1.0), Some((c, self.mark(c))))
        } else {
            (there, None)
        };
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
        // The head stays below the roof.
        let above = self.actors[b.0].tall() - builds[1].legs.hips + 0.06;
        let room = self.roof(self.mark(b).at) - above;
        let high = high.min(room).max(stands + 0.16 * size);
        let first = Key {
            time: 0.0,
            high: stands,
            speed: 0.0,
            out: apart,
            slide: 0.0,
            dips: [0.0; 2],
            spread: 0.0,
            fold: 0.0,
            turn: 0.0,
            tuck: 0.0,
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
            (k.high, k.dips[0]) = (stands - 0.09 * builds[1].scale, 0.15 * leg);
        });
        let is_high = !matches!(lift, Lift::Around(_));
        let up = add(if is_high { 0.85 } else { 0.6 }, &|k| {
            (k.high, k.dips[0], k.out) = (high, 0.0, near);
            (k.fold, k.spread) = (1.0, 0.0);
        });
        let mut turns = None;
        let mut caught = None;
        let mut lands = None;
        match lift {
            _ if other.is_some() => {
                let flips = lift == Lift::Flip;
                let rise = if flips {
                    (room - high).clamp(0.3, 0.6)
                } else {
                    (room - high).clamp(0.06, 0.34)
                };
                let speed = (2.0 * G * rise).sqrt();
                let flight = 2.0 * speed / G;
                let (leaves, comes) = (near + 0.1 * size, far - near - 0.1 * size);
                let slide = (comes - leaves) / flight;
                add(0.3, &|k| k.spread = 1.0);
                add(0.36, &|k| {
                    (k.high, k.dips[0]) = (high - 0.27 * size, 0.1 * leg);
                    k.fold = 0.6;
                });
                let lets_go = add(0.2, &|k| {
                    (k.high, k.speed, k.dips[0]) = (high, speed, 0.0);
                    (k.out, k.slide, k.fold) = (leaves, slide, 0.3);
                });
                let over = [
                    (0.14, 0.45, 0.2, -0.6),
                    (0.34, 2.0, 1.0, -1.9),
                    (0.66, 4.6, 1.0, -1.9),
                    (0.86, 5.85, 0.2, -0.9),
                ];
                let over = if flips {
                    &over[..]
                } else {
                    &[(0.5, 0.0, 0.0, -0.3)]
                };
                let mut last = 0.0;
                for (x, turn, tuck, fold) in over {
                    let t = x * flight;
                    add(t - last, &|k| {
                        k.high = high + speed * t - 0.5 * G * t * t;
                        (k.speed, k.out, k.slide) = (speed - G * t, leaves + slide * t, slide);
                        (k.turn, k.tuck, k.fold) = (*turn, *tuck, *fold);
                    });
                    last = t;
                }
                let has = add(flight - last, &|k| {
                    (k.high, k.speed) = (high, -speed);
                    (k.out, k.slide, k.fold) = (comes, slide, -0.7);
                    (k.turn, k.tuck) = (if flips { 2.0 * PI } else { 0.0 }, 0.0);
                });
                add(0.24, &|k| {
                    k.high = high - 0.26 * size;
                    (k.out, k.dips[1]) = (far - near, 0.13 * leg);
                });
                add(0.4, &|k| {
                    k.high = high - 0.3 * size;
                    k.dips[1] = 0.03 * leg;
                });
                caught = Some([start + lets_go, start + has]);
            }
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
            Lift::Flip => {
                let rise = (room - high).clamp(0.16, 0.42);
                let high = high - 0.04 * size;
                let speed = (2.0 * G * rise).sqrt();
                let fall = (2.0 * G * (high + rise - stands)).sqrt();
                let (rises, falls) = (speed / G, fall / G);
                let flight = rises + falls;
                let (leaves, comes) = (near + 0.1 * size, near + 1.3 * size);
                let slide = (comes - leaves) / flight;
                add(0.3, &|k| k.spread = 1.0);
                add(0.36, &|k| {
                    (k.high, k.dips[0]) = (high - 0.29 * size, 0.12 * leg);
                    k.fold = 0.5;
                });
                let lets_go = add(0.2, &|k| {
                    (k.high, k.speed, k.dips[0]) = (high, speed, 0.0);
                    (k.out, k.slide, k.fold) = (leaves, slide, -0.1);
                });
                // Over in the middle of the flight
                let part = |x: f32| {
                    let t = x * flight;
                    let y = high + speed * t - 0.5 * G * t * t;
                    (y, speed - G * t, leaves + slide * t)
                };
                let mut last = 0.0;
                for (x, turn, tuck, fold) in [
                    (0.14, 0.3, 0.1, -0.5),
                    (0.34, 1.9, 1.0, -1.9),
                    (0.66, 5.0, 1.0, -1.9),
                    (0.84, 5.95, 0.15, -0.6),
                    (1.0, 2.0 * PI - 0.08, 0.0, -0.15),
                ] {
                    add((x - last) * flight, &|k| {
                        (k.high, k.speed, k.out) = part(x);
                        (k.slide, k.turn, k.tuck, k.fold) = (slide, turn, tuck, fold);
                    });
                    last = x;
                }
                let has = lets_go + flight;
                let deep = 0.3 * builds[1].legs.leg();
                add(2.2 * deep / fall, &|k| {
                    k.high = stands - deep;
                    (k.turn, k.fold, k.slide) = (2.0 * PI, 0.0, 0.0);
                    k.out = comes + 0.03 * size;
                });
                lands = Some([start + lets_go, start + has]);
            }
            Lift::Toss(count) => {
                let rise = (room - high).clamp(0.02, 0.4);
                let speed = (2.0 * G * rise).sqrt();
                let flight = 2.0 * speed / G;
                add(0.3, &|k| k.spread = 1.0);
                for _ in 0..count.max(1) {
                    add(0.34, &|k| {
                        (k.high, k.dips[0]) = (high - 0.27 * size, 0.1 * leg);
                    });
                    add(0.2, &|k| {
                        (k.high, k.speed, k.dips[0]) = (high, speed, 0.0);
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
                        (k.high, k.dips[0]) = (high - 0.27 * size, 0.1 * leg);
                    });
                }
                add(0.45, &|k| (k.high, k.dips[0]) = (high, 0.0));
            }
        }
        let (holder, ends, spread) = if other.is_some() {
            (1, far - apart, 1.0)
        } else {
            (0, apart, 0.0)
        };
        let ends = if lands.is_some() {
            near + 1.33 * size
        } else {
            add(0.8, &|k| {
                (k.high, k.out) = (stands - 0.05 * builds[1].scale, ends);
                k.dips[holder] = 0.13 * leg;
                (k.fold, k.spread) = (0.0, spread);
            });
            ends
        };
        add(if lands.is_some() { 0.6 } else { 0.4 }, &|k| {
            (k.high, k.dips[holder]) = (stands, 0.0);
        });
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
        if let Some([lets_go, has]) = caught.or(lands) {
            let from = self.mark(b);
            let at = spots[0].at + spots[0].front() * ends;
            let to = Spot { at, ..from };
            self.actor(b).way.carried(&[(lets_go, from), (has, to)]);
        }
        // Hands let go of what flies.
        let top = high + waist + spots[0].at.y;
        let mut holders = vec![a];
        holders.extend(other.map(|o| o.0));
        let catcher = other.zip(caught).map(|((c, spot), times)| Catcher {
            build: self.actors[c.0].build.clone(),
            spot,
            times,
        });
        let plan = Arc::new(Lifted {
            start,
            keys,
            spots,
            builds,
            top,
            catcher,
            leaves: lands.map(|t| t[0]),
            holders,
        });
        let fades = (FADE, FADE);
        let bout = Bout::new(start, end, fades, Kind::Lifts(0, plan.clone()));
        self.begin_bout(a, bout);
        if let Some((c, _)) = other {
            let begins = start + 1.1;
            let bout = Bout::new(begins, end, fades, Kind::Lifts(1, plan.clone()));
            self.begin_bout(c, bout);
            self.actor(c).way.rest(end);
            self.look(c, begins, Look::Role(b));
            for (one, other) in [(c, b), (b, c), (a, c), (c, a)] {
                let touch = (start, end + 0.5, other);
                self.actor(one).touches.push(touch);
            }
        }
        self.begin_bout(b, Bout::new(start, end, fades, Kind::Lifted(plan)));
        for (one, other) in [(a, b), (b, a)] {
            self.actor(one).way.rest(end);
            self.look(one, there, Look::Role(other));
            self.actor(one)
                .touches
                .push((there - 1.5, end + 0.5, other));
        }
        // Who has caught the other one gives room.
        other.map_or(end, |(c, spot)| {
            let back = spot.at - spot.front() * 0.3 * size;
            self.actor(c).way.shift(end, back, spot.yaw, 0.5)
        })
    }
}
