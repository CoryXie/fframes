//! People on hands and knees on each other's backs.

use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use crate::play::actor::Actor;
use crate::play::gait::{ease, yaw_of};
use crate::play::whole::{Bout, Frame, Kind, Limb, axes, flat, sign};
use crate::play::{Play, Role};

/// The way of one of them up and down.
#[derive(Debug, Clone)]
pub(in crate::play) struct Stack {
    keys: Vec<(f32, Frame)>,
    /// All who are in it
    pub members: Vec<Role>,
}

impl Stack {
    pub fn at(&self, time: f32) -> Frame {
        let i = self.keys.partition_point(|k| k.0 <= time);
        if i == 0 {
            return self.keys[0].1;
        }
        if i == self.keys.len() {
            return self.keys[i - 1].1;
        }
        let ((from, a), (to, b)) = (self.keys[i - 1], self.keys[i]);
        let x = (time - from) / (to - from);
        let mut now = a.mix(b, ease(x));
        // Hands and feet go up on their way.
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
}

/// What the knees and the hands of someone are on.
#[derive(Debug, Clone, Copy)]
struct Rest {
    knees: [Vec3; 2],
    hands: [Vec3; 2],
}

impl Actor {
    /// On hands and knees.
    fn fours(&self, rest: &Rest, yaw: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = Quat::from_rotation_y(yaw);
        let knees = rest.knees.map(|k| k + Vec3::Y * 0.055 * scale);
        let middle = (knees[0] + knees[1]) * 0.5;
        let wide = 0.5 * knees[0].distance(knees[1]) - l.joint.x.abs();
        let high = middle.y + (l.thigh.powi(2) - wide * wide).max(0.01).sqrt() * 0.985;
        let shoulder = self.build.shoulder;
        let long = shoulder.y;
        let hands = (rest.hands[0] + rest.hands[1]) * 0.5;
        let out = 0.5 * rest.hands[0].distance(rest.hands[1]) - shoulder.x.abs();
        let arm = ((0.96 * self.build.arm).powi(2) - out * out)
            .max(0.01)
            .sqrt();
        let up = ((hands.y + 0.05 * scale + arm - high) / long).clamp(-0.35, 0.6);
        let pitch = FRAC_PI_2 - up.asin();
        let trunk = world * Quat::from_rotation_x(pitch);
        let hips_turn = world * Quat::from_rotation_x(pitch - 0.1);
        let hips = middle.with_y(high) - hips_turn * l.joint.with_x(0.0);
        let hands = [0, 1].map(|side| {
            let x = sign(side);
            let own = hips + trunk * (shoulder * vec3(x, 1.0, 1.0));
            Limb {
                end: rest.hands[side] + Vec3::Y * 0.045 * scale,
                joint: own + world * vec3(x * 0.3, -0.2, -0.45) * scale,
                turn: world * Quat::from_rotation_y(x * 0.12) * flat(side),
                bend: 0.1,
            }
        });
        let feet = [0, 1].map(|side| {
            let knee = knees[side];
            let ankle = knee - world * Vec3::Z * l.shin * 0.99;
            Limb {
                end: ankle,
                joint: knee + (knee - (hips + ankle) * 0.5) * 0.5,
                turn: world * Quat::from_rotation_x(PI * 0.97),
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [
                hips_turn,
                trunk,
                world * Quat::from_rotation_x(pitch + 0.05),
                world * Quat::from_rotation_x(0.25),
            ],
            hands,
            feet,
        }
    }

    /// Upright on the knees, with the arms up.
    fn cheers(&self, fours: &Frame, yaw: f32) -> Frame {
        let scale = self.build.scale;
        let world = Quat::from_rotation_y(yaw);
        let mut to = *fours;
        to.hips.y += 0.01 * scale;
        to.turns = [world, world, world * Quat::from_rotation_x(-0.06), world];
        to.hands = [0, 1].map(|side| {
            let x = sign(side);
            let own = to.hips + world * (self.build.shoulder * vec3(x, 1.0, 1.0));
            let way = world * vec3(x * 0.55, 0.85, 0.08).normalize();
            let back = world * vec3(-x * 0.1, 0.0, -1.0);
            Limb {
                end: own + way * 0.96 * self.build.arm,
                joint: own + world * vec3(x * 0.5, 0.1, -0.2) * scale,
                turn: axes(way * x, back.reject_from_normalized(way).normalize()),
                bend: 0.05,
            }
        });
        to
    }

    /// Bent, with the feet on one height and the hands on another one.
    fn leans(&self, feet: [Vec3; 2], hands: [Vec3; 2], yaw: f32, low: f32) -> Frame {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let world = Quat::from_rotation_y(yaw);
        let middle = (feet[0] + feet[1]) * 0.5;
        let hips = middle + Vec3::Y * (l.hips - low * l.leg()) - world * Vec3::Z * 0.06 * scale;
        let to = (hands[0] + hands[1]) * 0.5 - hips;
        let (out, down) = (to.dot(world * Vec3::Z), to.y);
        // As far as the arms need it
        let far = self.build.arm * 0.94;
        let fits = |lean: f32| {
            let own = vec3(
                0.0,
                self.build.shoulder.y * lean.cos(),
                self.build.shoulder.y * lean.sin(),
            );
            (own - vec3(0.0, down, out)).length() - far
        };
        let lean = (0..30)
            .map(|i| 0.1 + i as f32 * 0.045)
            .find(|lean| fits(*lean) < 0.0)
            .unwrap_or(1.2);
        let chest = world * Quat::from_rotation_x(lean);
        let hands = [0, 1].map(|side| {
            let x = sign(side);
            let own = hips + chest * (self.build.shoulder * vec3(x, 1.0, 1.0));
            Limb {
                end: hands[side] + Vec3::Y * 0.045 * scale,
                joint: own + world * vec3(x * 0.5, -0.1, -0.3) * scale,
                turn: world * flat(side),
                bend: 0.1,
            }
        });
        let feet = [0, 1].map(|side| {
            let end = feet[side] + Vec3::Y * l.ankle.y;
            Limb {
                end,
                joint: hips.lerp(end, 0.5) + world * vec3(sign(side) * 0.15, 0.0, 0.6) * scale,
                turn: world,
                bend: 0.0,
            }
        });
        Frame {
            hips,
            turns: [
                world * Quat::from_rotation_x(0.6 * lean),
                world * Quat::from_rotation_x(0.8 * lean),
                chest,
                world * Quat::from_rotation_x(0.3),
            ],
            hands,
            feet,
        }
    }
}

impl Play {
    /// Builds a pyramid: the first row goes on hands and knees beside each other at `place`, and each other
    /// row has one less and climbs on their backs from behind. Who is alone at the top holds up the arms. It
    /// stands for `seconds`, then they climb down. All look to `toward`. They should be about as tall as
    /// each other, without bags, and have 2 m of free room behind.
    pub fn pyramid(
        &mut self,
        rows: &[&[Role]],
        time: f32,
        place: Vec3,
        toward: Vec3,
        seconds: f32,
    ) -> f32 {
        let Some(first) = rows.first().filter(|r| !r.is_empty()) else {
            return time;
        };
        let count = first.len();
        // A row that does not have one less than the one below ends it.
        let rows: Vec<&[Role]> = (rows.iter().enumerate())
            .take_while(|(i, r)| r.len() + i == count && !r.is_empty())
            .map(|(_, r)| *r)
            .collect();
        let members: Vec<Role> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        let size = (members.iter())
            .map(|r| self.actors[r.0].scale())
            .fold(0.0, f32::max);
        let front = (toward - place).with_y(0.0).normalize_or(Vec3::Z);
        let yaw = yaw_of(front);
        let side = Quat::from_rotation_y(yaw) * Vec3::X;
        let wide = 0.53 * size;
        let x_of = |row: usize, i: usize| {
            let middle = (count - row) as f32 * 0.5 - 0.5;
            (i as f32 - middle) * wide
        };
        let ground = self.ground.between(place, place.y - 0.3, place.y + 0.3);
        let place = place.with_y(ground.unwrap_or(place.y));

        // Where the knees and hands of each one are, and how high its back is at the hips and the shoulders
        let mut rests: Vec<Vec<Rest>> = Vec::new();
        let mut backs: Vec<Vec<[Vec3; 2]>> = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            let (mut own, mut tops) = (Vec::new(), Vec::new());
            for (i, role) in row.iter().enumerate() {
                let actor = &self.actors[role.0];
                let b = &actor.build;
                let rest = if r == 0 {
                    let at = |x: f32, z: f32| {
                        let p = place + side * (x_of(0, i) + x) + front * z;
                        let y = self.ground.between(p, p.y - 0.2, p.y + 0.2);
                        p.with_y(y.unwrap_or(p.y))
                    };
                    let (k, h) = (b.legs.joint.x.abs() * 1.15, b.shoulder.x.abs());
                    Rest {
                        knees: [at(k, 0.0), at(-k, 0.0)],
                        hands: [at(h, b.shoulder.y), at(-h, b.shoulder.y)],
                    }
                } else {
                    // The left one is the next one in the row below.
                    let (left, right): (&[Vec3; 2], &[Vec3; 2]) =
                        (&backs[r - 1][i + 1], &backs[r - 1][i]);
                    let inward = side * 0.05 * size;
                    Rest {
                        knees: [left[0] - inward, right[0] + inward],
                        hands: [left[1] - inward, right[1] + inward],
                    }
                };
                let frame = actor.fours(&rest, yaw);
                let shoulder = frame.hips + frame.turns[2] * b.shoulder.with_x(0.0);
                let thick = 0.1 * b.scale;
                tops.push([
                    frame.hips + Vec3::Y * thick + front * 0.03 * size,
                    shoulder + Vec3::Y * thick - front * 0.03 * size,
                ]);
                own.push(rest);
            }
            rests.push(own);
            backs.push(tops);
        }

        // All go to where they begin: the others wait behind.
        let mut ready = time;
        for (r, row) in rows.iter().enumerate() {
            for (i, role) in row.iter().enumerate() {
                let now = self.stand(*role, time);
                let b = &self.actors[role.0].build;
                let knee = b.legs.ankle.z + 2.0 * b.legs.ball + b.legs.shin * 0.99;
                let back = if r == 0 {
                    knee
                } else {
                    0.8 * size + 0.45 * size * r as f32
                };
                let goal = place + side * x_of(r, i) - front * back;
                let there = self.actor(*role).way.walk(now, &[goal], 1.0);
                ready = ready.max(self.actor(*role).way.turn(there, yaw));
            }
        }
        let mut now = ready + 0.1;
        let mut up = Vec::new();
        let mut kneels = now;
        for role in rows[0] {
            kneels = kneels.max(self.kneel_here(*role, now));
        }
        for (i, role) in rows[0].iter().enumerate() {
            let frame = self.actors[role.0].fours(&rests[0][i], yaw);
            up.push((*role, vec![(kneels, frame)], 0.8));
        }
        now = kneels + 0.9;
        for r in 1..rows.len() {
            let mut done = now;
            for (i, role) in rows[r].iter().enumerate() {
                let actor = &self.actors[role.0];
                let scale = actor.scale();
                let rest = rests[r][i];
                let begins = now + 0.25 * i as f32;
                // Between the legs of those below
                let at = place + side * x_of(r, i) - front * 0.36 * size;
                let walked = self.actor(*role).way.walk(begins, &[at], 0.8);
                let walked = self.actor(*role).way.turn(walked, yaw);
                let actor = &self.actors[role.0];
                let pair = |p: Vec3, x: f32| [p + side * x * scale, p - side * x * scale];
                let hands = [rest.knees[0], rest.knees[1]].map(|k| k + front * 0.06 * scale);
                let mut keys = Vec::new();
                let mut t = walked + 0.1;
                let mut feet = pair(at, 0.07);
                keys.push((t, actor.leans(feet, hands, yaw, 0.1)));
                // Higher rows step on the backs of those that are lower.
                for q in 1..r {
                    let high = backs[q - 1].iter().map(|b| b[0].y).sum::<f32>()
                        / backs[q - 1].len() as f32;
                    let step = (place + side * x_of(r, i) - front * 0.03 * size).with_y(high);
                    for k in 0..2 {
                        feet[k] = pair(step, 0.06)[k];
                        t += 0.75;
                        keys.push((t, actor.leans(feet, hands, yaw, 0.12)));
                    }
                }
                let last = actor.fours(&rest, yaw);
                let mut half = actor.leans(feet, hands, yaw, 0.0);
                half.hips = half.hips.lerp(last.hips, 0.55);
                half.feet[0] = last.feet[0];
                t += 0.8;
                keys.push((t, half));
                t += 0.8;
                keys.push((t, last));
                if rows[r].len() == 1 {
                    keys.push((t + 0.3, last));
                    t += 1.1;
                    keys.push((t, actor.cheers(&last, yaw)));
                }
                done = done.max(t);
                up.push((*role, keys, 0.55));
            }
            now = done + 0.1;
        }
        // Down again, the top first
        let stands = now + seconds.max(0.2);
        let mut free = stands;
        let mut end = stands;
        let levels: Vec<usize> = (rows.iter().enumerate())
            .flat_map(|(r, row)| vec![r; row.len()])
            .collect();
        let list: Vec<_> = (up.into_iter().zip(levels))
            .map(|((role, keys, fade), r)| (role, keys, fade, r))
            .collect();
        for r in (1..rows.len()).rev() {
            let begins = free;
            for (role, keys, fade, _) in list.iter().filter(|l| l.3 == r) {
                let mut all = keys.clone();
                let (last, top) = all[all.len() - 1];
                all.push((begins.max(last + 0.01), top));
                let mut t = begins;
                for i in (0..keys.len() - 1).rev() {
                    t += 0.8 * (keys[i + 1].0 - keys[i].0);
                    all.push((t, keys[i].1));
                }
                let start = keys[0].0 - fade;
                let stop = t + fade;
                let stack = Stack {
                    keys: all,
                    members: members.clone(),
                };
                let bout = Bout::new(start, stop, (*fade, *fade), Kind::Stacks(Arc::new(stack)));
                self.begin_bout(*role, bout);
                self.actor(*role).way.rest(stop);
                let back = self.mark(*role).at - front * (0.5 + 0.4 * r as f32) * size;
                let away = self.actor(*role).way.shift(stop - 0.1, back, yaw, 0.5);
                free = free.max(stop);
                end = end.max(away);
            }
        }
        for (role, keys, fade, _) in list.iter().filter(|l| l.3 == 0) {
            let stack = Stack {
                keys: keys.clone(),
                members: members.clone(),
            };
            let stop = free + 0.9;
            let bout = Bout::new(
                keys[0].0,
                stop,
                (*fade, *fade),
                Kind::Stacks(Arc::new(stack)),
            );
            self.begin_bout(*role, bout);
            self.actor(*role).way.rest(stop);
            end = end.max(self.stand(*role, stop));
        }
        for a in &members {
            for b in members.iter().filter(|b| *b != a) {
                self.actor(*a).touches.push((ready, end, *b));
            }
        }

        end
    }
}
