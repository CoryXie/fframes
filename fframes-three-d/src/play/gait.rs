//! Where the body and the feet are at each moment. Steps are planned first and the body follows, so
//! a foot that stands never slides.

use glam::{Quat, Vec3};
use std::f32::consts::PI;

/// The sizes of a character at rest, looking to +Z with its left side at +X, in meters.
#[derive(Debug, Clone)]
pub(super) struct Sizes {
    /// The bone of the hips above the ground.
    pub hips: f32,
    /// The left hip joint from the bone of the hips.
    pub joint: Vec3,
    pub thigh: f32,
    pub shin: f32,
    /// The left ankle above the ground, and its distance from the middle.
    pub ankle: Vec3,
    /// The ball of the foot in front of the ankle.
    pub ball: f32,
}

impl Sizes {
    pub fn leg(&self) -> f32 {
        self.thigh + self.shin
    }

    /// The length of a step of a calm walk.
    pub fn step(&self) -> f32 {
        self.leg() * 0.72
    }
}

/// A place to stand, and where to look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Spot {
    pub at: Vec3,
    /// The angle around Y from +Z to +X.
    pub yaw: f32,
}

impl Spot {
    pub fn turn(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }

    pub fn front(&self) -> Vec3 {
        self.turn() * Vec3::Z
    }
}

/// The angle that looks along `way`.
pub(super) fn yaw_of(way: Vec3) -> f32 {
    way.x.atan2(way.z)
}

/// The angle from `a` to `b`, the short way.
pub(super) fn turned(a: f32, b: f32) -> f32 {
    (b - a + PI).rem_euclid(2.0 * PI) - PI
}

/// From 0 to 1, slow at both ends.
pub(super) fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// A foot that leaves one spot of the body and comes down at another.
#[derive(Debug, Clone, Copy)]
struct Step {
    /// 0 is left, 1 is right.
    side: usize,
    start: f32,
    end: f32,
    from: Spot,
    to: Spot,
}

/// Where a foot is.
#[derive(Debug, Clone, Copy)]
pub(super) struct Foot {
    pub ankle: Vec3,
    pub yaw: f32,
    /// How far the heel is up, in radians. Below 0 the toes are up.
    pub pitch: f32,
    /// How much weight is on it, `0..1`.
    pub stands: f32,
}

/// The body between its feet.
#[derive(Debug, Clone, Copy)]
pub(super) struct Middle {
    pub spot: Spot,
    /// In m/s.
    pub speed: f32,
}

/// The way of an actor through the film.
#[derive(Debug, Clone)]
pub(super) struct Way {
    sizes: Sizes,
    steps: Vec<Step>,
    /// The times and places of the body, with angles that go on over a full turn.
    keys: Vec<(f32, Spot)>,
    /// Where the feet are after all steps.
    last: [Spot; 2],
}

/// The part of a step in which both feet stand.
const BOTH: f32 = 0.16;

impl Way {
    pub fn new(sizes: Sizes, start: Spot) -> Self {
        Self {
            sizes,
            steps: Vec::new(),
            keys: vec![(0.0, start)],
            last: [start; 2],
        }
    }

    pub fn end(&self) -> (f32, Spot) {
        self.keys[self.keys.len() - 1]
    }

    /// Stands still until `time`, and says when the next step can begin.
    fn wait(&mut self, time: f32) -> f32 {
        let (end, spot) = self.end();
        if time > end + 1e-3 {
            self.keys.push((time, spot));
            time
        } else {
            end
        }
    }

    /// Goes over `spots`, one step for each, and brings the feet together at the last one.
    fn go(&mut self, time: f32, spots: &[Spot], seconds: f32, first: usize) -> f32 {
        let mut now = self.wait(time);
        let mut side = first;
        let Some(end) = spots.last() else { return now };
        for spot in spots.iter().chain([end]) {
            let from = self.last[side];
            self.steps.push(Step {
                side,
                start: now,
                end: now + seconds,
                from,
                to: *spot,
            });
            self.last[side] = *spot;
            now += seconds;
            let [a, b] = self.last;
            let before = self.end().1.yaw;
            let yaw = before + turned(before, a.yaw + 0.5 * turned(a.yaw, b.yaw));
            let at = (a.at + b.at) * 0.5;
            self.keys.push((now, Spot { at, yaw }));
            side = 1 - side;
        }
        now
    }

    /// Turns on the spot.
    pub fn turn(&mut self, time: f32, yaw: f32) -> f32 {
        let (end, spot) = self.end();
        let angle = turned(spot.yaw, yaw);
        if angle.abs() < 0.03 {
            return time.max(end);
        }
        let count = (angle.abs() / 0.9).ceil();
        let spots: Vec<Spot> = (1..=count as usize)
            .map(|i| Spot {
                at: spot.at,
                yaw: spot.yaw + angle * i as f32 / count,
            })
            .collect();
        self.go(time, &spots, 0.42, usize::from(angle < 0.0))
    }

    /// Walks over `points` with round corners, and stops at the last one. `speed` is 1 for a calm
    /// walk.
    pub fn walk(&mut self, time: f32, points: &[Vec3], speed: f32) -> f32 {
        let start = self.end().1;
        let line = rounded(start.at, points);
        let lengths: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        if length < 0.02 {
            return self.wait(time);
        }
        let at = |mut s: f32| {
            for (w, l) in line.windows(2).zip(&lengths) {
                if s <= *l {
                    let way = w[1] - w[0];
                    return (w[0] + way * (s / l.max(1e-6)), yaw_of(way));
                }
                s -= l;
            }
            let [a, b] = [line[line.len() - 2], line[line.len() - 1]];
            (b, yaw_of(b - a))
        };
        let time = {
            // Away from something, it turns first. Otherwise it turns while it walks.
            let ahead = at((length * 0.5).min(0.3)).1;
            if turned(start.yaw, ahead).abs() > 1.0 {
                self.turn(time, ahead)
            } else {
                time
            }
        };
        let speed = speed.clamp(0.4, 1.8);
        // A fast walk has longer steps and more of them.
        let step = self.sizes.step() * speed.sqrt();
        let count = (length / step - 0.15).ceil().max(1.0);
        let mut yaw = self.end().1.yaw;
        let spots: Vec<Spot> = (1..=count as usize)
            .map(|i| {
                let (at, ahead) = at(length * i as f32 / count);
                // Feet do not turn further than this in a step.
                yaw += turned(yaw, ahead).clamp(-0.8, 0.8);
                Spot { at, yaw }
            })
            .collect();
        let angle = turned(self.end().1.yaw, spots[0].yaw);
        let first = usize::from(angle < 0.0);
        let end = self.go(time, &spots, 0.56 / speed.sqrt(), first);
        let ahead = at(length).1;
        if turned(yaw, ahead).abs() > 0.05 {
            return self.turn(end, ahead);
        }
        end
    }

    /// The start and the end of each step.
    pub fn moves(&self) -> Vec<(f32, f32)> {
        self.steps.iter().map(|s| (s.start, s.end)).collect()
    }

    /// The body at a time, without corners in its speed.
    pub fn middle(&self, time: f32) -> Middle {
        let keys = &self.keys;
        let i = keys.partition_point(|(t, _)| *t <= time);
        if i == 0 || i == keys.len() {
            let spot = if i == 0 { keys[0].1 } else { self.end().1 };
            return Middle { spot, speed: 0.0 };
        }
        // The speed at a key, 0 where it stands before or after
        let slope = |k: usize| {
            if k == 0 || k + 1 == keys.len() {
                return (Vec3::ZERO, 0.0);
            }
            let part = |a: usize, b: usize| {
                let ((t0, p), (t1, q)) = (keys[a], keys[b]);
                let t = (t1 - t0).max(1e-3);
                ((q.at - p.at) / t, (q.yaw - p.yaw) / t)
            };
            let ((v0, w0), (v1, w1)) = (part(k - 1, k), part(k, k + 1));
            let still = |v: Vec3, w: f32| v.length() < 1e-3 && w.abs() < 1e-3;
            if still(v0, w0) || still(v1, w1) {
                return (Vec3::ZERO, 0.0);
            }
            let w = if w0 * w1 > 0.0 {
                f32::midpoint(w0, w1)
            } else {
                0.0
            };
            ((v0 + v1) * 0.5, w)
        };
        let ((t0, p), (t1, q)) = (keys[i - 1], keys[i]);
        let ((v0, w0), (v1, w1)) = (slope(i - 1), slope(i));
        let long = t1 - t0;
        let x = (time - t0) / long;
        let (x2, x3) = (x * x, x * x * x);
        let [a, b, c, d] = [
            2.0 * x3 - 3.0 * x2 + 1.0,
            x3 - 2.0 * x2 + x,
            3.0 * x2 - 2.0 * x3,
            x3 - x2,
        ];
        let at = p.at * a + v0 * (b * long) + q.at * c + v1 * (d * long);
        let yaw = p.yaw * a + w0 * b * long + q.yaw * c + w1 * d * long;
        let [a, b, c] = [
            6.0 * x2 - 6.0 * x,
            3.0 * x2 - 4.0 * x + 1.0,
            3.0 * x2 - 2.0 * x,
        ];
        let speed = (p.at * a - q.at * a) / long + v0 * b + v1 * c;
        Middle {
            spot: Spot { at, yaw },
            speed: speed.with_y(0.0).length(),
        }
    }

    /// The left ankle in its spot, with the sole on the ground, mirrored for the right one.
    fn ankle(&self, side: usize) -> Vec3 {
        let a = self.sizes.ankle;
        if side == 0 {
            a
        } else {
            a * Vec3::new(-1.0, 1.0, 1.0)
        }
    }

    /// A foot that stands on a spot and rolls over its ball or its heel.
    fn rolled(&self, side: usize, spot: Spot, pitch: f32) -> Vec3 {
        let ankle = self.ankle(side);
        let z = if pitch > 0.0 {
            self.sizes.ball
        } else {
            self.sizes.ball * -0.35
        };
        let pivot = Vec3::new(ankle.x, 0.0, ankle.z + z);
        spot.at + spot.turn() * (pivot + Quat::from_rotation_x(pitch) * (ankle - pivot))
    }

    pub fn foot(&self, side: usize, time: f32) -> Foot {
        let own = || self.steps.iter().filter(move |s| s.side == side);
        let stand = |spot: Spot, pitch: f32| Foot {
            ankle: self.rolled(side, spot, pitch),
            yaw: spot.yaw,
            pitch,
            stands: 1.0,
        };
        // How far it goes, which says how much it rolls.
        let reach = |s: &Step| (s.from.at.distance(s.to.at) / (2.0 * self.sizes.step())).min(1.2);
        let up = |s: &Step| 0.12 + 0.55 * reach(s);
        let down = |s: &Step| -0.32 * reach(s);
        let next = own().find(|s| s.end > time);
        let before = own().rev().find(|s| s.end <= time);
        if let Some(s) = next {
            let long = s.end - s.start;
            let leaves = s.start + BOTH * long;
            let rises = s.start - BOTH * long;
            if time >= leaves {
                let x = (time - leaves) / (s.end - leaves);
                let from = self.rolled(side, s.from, up(s));
                let to = self.rolled(side, s.to, down(s));
                let far = reach(s);
                let lift = (0.025 + 0.05 * far) * self.sizes.leg() / 0.8;
                let height = (x * PI).sin().powi(2) * lift;
                // The foot moves fast in the middle and lands without a hit.
                let way = ease(x);
                let yaw = s.from.yaw + turned(s.from.yaw, s.to.yaw) * way;
                let pitch = up(s) + (down(s) - up(s)) * ease(x * 1.1);
                return Foot {
                    ankle: from.lerp(to, way) + Vec3::Y * height,
                    yaw,
                    pitch,
                    stands: 0.0,
                };
            }
            if time > rises {
                let x = (time - rises) / (leaves - rises);
                let mut foot = stand(s.from, up(s) * x * x);
                foot.stands = 1.0 - ease(x);
                return foot;
            }
        }
        if let Some(s) = before {
            let x = (time - s.end) / (BOTH * (s.end - s.start));
            let mut foot = stand(
                s.to,
                if x < 1.0 {
                    down(s) * (1.0 - ease(x))
                } else {
                    0.0
                },
            );
            foot.stands = ease(x);
            return foot;
        }
        stand(next.map_or(self.last[side], |s| s.from), 0.0)
    }

    /// How far the left foot is ahead of the right one, in steps, for the arms.
    pub fn stride(&self, time: f32) -> f32 {
        let front = self.middle(time).spot.front();
        let way = self.foot(0, time).ankle - self.foot(1, time).ankle;
        (way.dot(front) / self.sizes.step()).clamp(-1.3, 1.3)
    }
}

/// A line over points whose corners are round, as people walk.
fn rounded(start: Vec3, points: &[Vec3]) -> Vec<Vec3> {
    let mut all = vec![start];
    for p in points {
        if all[all.len() - 1].distance(*p) > 1e-3 {
            all.push(*p);
        }
    }
    let mut line = vec![start];
    for w in all.windows(3) {
        let [a, b, c] = [w[0], w[1], w[2]];
        let round = 0.45f32.min(a.distance(b) * 0.5).min(b.distance(c) * 0.5);
        let from = b + (a - b).normalize_or_zero() * round;
        let to = b + (c - b).normalize_or_zero() * round;
        line.extend((0..=8).map(|i| {
            let x = i as f32 / 8.0;
            from.lerp(b, x).lerp(b.lerp(to, x), x)
        }));
    }
    line.push(all[all.len() - 1]);
    line.dedup_by(|a, b| a.distance(*b) < 1e-4);
    if line.len() < 2 {
        line.push(all[all.len() - 1]);
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::vec3;

    fn way() -> Way {
        let sizes = Sizes {
            hips: 0.88,
            joint: vec3(0.08, -0.03, 0.0),
            thigh: 0.4,
            shin: 0.38,
            ankle: vec3(0.09, 0.07, 0.0),
            ball: 0.12,
        };
        let start = Spot {
            at: Vec3::ZERO,
            yaw: 0.0,
        };
        Way::new(sizes, start)
    }

    #[test]
    fn a_walk_ends_where_it_should_and_looks_ahead() {
        let mut w = way();
        let end = w.walk(1.0, &[vec3(0.0, 0.0, 2.0), vec3(2.0, 0.0, 2.0)], 1.0);
        assert!((4.0..7.5).contains(&end), "{end}");
        let m = w.middle(end);
        assert!(m.spot.at.distance(vec3(2.0, 0.0, 2.0)) < 1e-3);
        assert!(turned(m.spot.yaw, PI / 2.0).abs() < 0.06, "{}", m.spot.yaw);
        for side in 0..2 {
            let foot = w.foot(side, end + 1.0);
            assert!((foot.ankle.y - 0.07).abs() < 1e-4 && foot.pitch.abs() < 1e-4);
        }
        // It turns around when it has to go back.
        let end = w.walk(end, &[vec3(-1.0, 0.0, 2.0)], 1.0);
        assert!(turned(w.middle(end).spot.yaw, -PI / 2.0).abs() < 0.06);
    }

    #[test]
    fn feet_that_stand_stay_and_nothing_jumps() {
        let mut w = way();
        let end = w.walk(0.5, &[vec3(0.5, 0.0, 2.0), vec3(3.0, 0.0, 1.0)], 1.0);
        let end = w.turn(end + 0.3, 0.0);
        let ball = |f: &Foot| {
            let turn = Quat::from_rotation_y(f.yaw) * Quat::from_rotation_x(f.pitch);
            f.ankle + turn * vec3(0.0, -0.07, 0.12)
        };
        let dt = 1.0 / 240.0;
        for i in 0..((end + 0.5) / dt) as usize {
            let t = i as f32 * dt;
            let [a, b] = [w.middle(t), w.middle(t + dt)];
            let speed = a.spot.at.distance(b.spot.at) / dt;
            assert!(speed < 1.7, "the body jumps at {t}: {speed} m/s");
            assert!((speed - a.speed).abs() < 0.1, "{speed} {}", a.speed);
            assert!(turned(a.spot.yaw, b.spot.yaw).abs() / dt < 4.5, "{t}");
            let mut standing = 0;
            for side in 0..2 {
                let [f, g] = [w.foot(side, t), w.foot(side, t + dt)];
                let speed = f.ankle.distance(g.ankle) / dt;
                assert!(speed < 5.0, "foot {side} jumps at {t}: {speed} m/s");
                assert!(ball(&f).y > -0.004, "{} at {t}", ball(&f).y);
                if f.stands > 0.0 && g.stands > 0.0 {
                    standing += 1;
                    if f.pitch >= 0.0 && g.pitch >= 0.0 {
                        let slide = ball(&f).distance(ball(&g));
                        assert!(slide < 1e-4, "foot {side} slides at {t}: {slide}");
                    }
                }
            }
            assert!(standing > 0, "it flies at {t}");
        }
    }
}
