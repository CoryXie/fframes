//! Where the body and the feet are at each moment. Steps are planned first and the body follows, so
//! a foot that stands never slides.

use super::ground::{Ground, Sole};
use super::tricks::{around, stagger, to_line};
use glam::{Quat, Vec3};
use std::f32::consts::PI;
use std::sync::Arc;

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
    /// How high the joint of the toes is over the ground.
    pub toes: f32,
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
    from: Sole,
    to: Sole,
    /// How far it is raised on its way, in meters.
    lift: f32,
    is_run: bool,
    /// Where the ankle is in the middle of a kick
    apex: Option<Vec3>,
}

/// Where the body goes with a step.
#[derive(Debug, Clone, Copy)]
struct Goes {
    spot: Spot,
    seconds: f32,
}

/// Where a foot is.
#[derive(Debug, Clone, Copy)]
pub(super) struct Foot {
    pub ankle: Vec3,
    pub yaw: f32,
    /// From level ground to the slope that it stands on, in the world.
    pub tilt: Quat,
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
    /// How fast it goes up, in m/s.
    pub climb: f32,
}

/// The way of an actor through the film.
#[derive(Debug, Clone)]
pub(super) struct Way {
    sizes: Sizes,
    steps: Vec<Step>,
    /// The times and places of the body, with angles that go on over a full turn.
    keys: Vec<(f32, Spot)>,
    /// Where the feet are after all steps.
    last: [Sole; 2],
    /// When it runs, and the time of a step
    runs: Vec<(f32, f32, f32, f32)>,
    /// The foot that has to go on, when it did not stop
    next: Option<usize>,
    /// A beam on which both feet are on one line: a place on it and its direction
    pub line: Option<(Vec3, Vec3)>,
    /// From when to when it walks or runs alone to a place
    pub walks: Vec<(f32, f32)>,
    ground: Arc<Ground>,
}

/// The part of a step in which both feet stand.
const BOTH: f32 = 0.16;

impl Way {
    pub fn new(sizes: Sizes, start: Spot, ground: Arc<Ground>) -> Self {
        let last = [0, 1].map(|side| ground.sole(start, side, &sizes));
        let at = (last[0].spot.at + last[1].spot.at) * 0.5;
        Self {
            sizes,
            steps: Vec::new(),
            keys: vec![(0.0, Spot { at, ..start })],
            last,
            runs: Vec::new(),
            next: None,
            line: None,
            walks: Vec::new(),
            ground,
        }
    }

    /// Moves a part of the way to the side: how far at a time, and by which angle it turns more.
    pub fn bend(&mut self, by: impl Fn(f32) -> (Vec3, f32)) {
        let mut landed = [(Vec3::ZERO, 0.0); 2];
        let shift = |sole: &mut Sole, (off, angle): (Vec3, f32)| {
            sole.spot.at += off;
            sole.spot.yaw += angle;
        };
        for step in &mut self.steps {
            shift(&mut step.from, landed[step.side]);
            landed[step.side] = by(step.end);
            shift(&mut step.to, landed[step.side]);
        }
        // The body is between the feet that are down.
        for (time, spot) in &mut self.keys {
            for side in 0..2 {
                let last = (self.steps.iter().rev())
                    .find(|s| s.side == side && s.end <= *time + 1e-3)
                    .map_or((Vec3::ZERO, 0.0), |s| by(s.end));
                spot.at += last.0 * 0.5;
                spot.yaw += last.1 * 0.5;
            }
        }
    }

    /// The height of the ground at a place that is near.
    pub fn ground_at(&self, at: Vec3) -> f32 {
        let high = self.end().1.at.y;
        self.ground.height(at.with_y(high)).unwrap_or(high)
    }

    /// The ground near the height of a place, for hands and knees.
    pub fn near(&self, at: Vec3) -> f32 {
        self.ground
            .between(at, at.y - 1.0, at.y + 0.35)
            .unwrap_or(at.y)
    }

    /// [`Way::sole`] for who stands still: on a beam one foot is so many steps before the middle.
    fn stands_on(&self, spot: Spot, side: usize, steps: f32) -> Sole {
        let mut sole = self.sole(spot, side);
        if let Some((_, along)) = self.line {
            let front = spot.front();
            sole.spot.at += along * along.dot(front) * steps * stagger(&self.sizes);
        }
        sole
    }

    /// Where a foot is for a body at a spot.
    fn sole(&self, spot: Spot, side: usize) -> Sole {
        let Some(line) = self.line else {
            return self.ground.sole(spot, side, &self.sizes);
        };
        let middle = self.ankle(side) + Vec3::Z * 0.4 * self.sizes.ball;
        let off = to_line(spot.at + spot.turn() * middle, line);
        Sole::flat(Spot {
            at: (spot.at + off).with_y(line.0.y),
            ..spot
        })
    }

    /// Something else than the feet brings the body along these spots. At the end the feet are there.
    pub fn carried(&mut self, keys: &[(f32, Spot)]) {
        for (time, spot) in keys {
            let now = self.end().0;
            let before = self.end().1.yaw;
            let yaw = before + turned(before, spot.yaw);
            self.keys
                .push(((*time).max(now + 1e-3), Spot { yaw, ..*spot }));
        }
        let (time, spot) = self.end();
        for side in 0..2 {
            let to = self.stands_on(spot, side, if side == 0 { 1.0 } else { -1.0 });
            self.steps.push(Step {
                side,
                start: time - 0.02,
                end: time,
                from: self.last[side],
                to,
                lift: 0.0,
                is_run: false,
                apex: None,
            });
            self.last[side] = to;
        }
        self.next = None;
    }

    /// Runs to an edge and flies on to a place in one step. Returns when it leaves the ground and when it
    /// is down, and the foot that lands.
    pub fn leap(&mut self, time: f32, edge: Vec3, to: Vec3) -> (f32, f32, usize) {
        let front = (to - edge).with_y(0.0).normalize_or(Vec3::Z);
        // The body is a bit behind the foot at the edge.
        let near = (edge - self.end().1.at).with_y(0.0).length();
        let now = if near > 0.3 {
            self.run_on(time, &[edge], 1.15, false)
        } else {
            self.wait(time)
        };
        let side = self.next.take().unwrap_or(0);
        let far = (to - self.end().1.at).with_y(0.0).length();
        let long = (0.3 + 0.1 * far).clamp(0.42, 0.68);
        let lands = now + long;
        let yaw = self.end().1.yaw + turned(self.end().1.yaw, yaw_of(front));
        let sole = self.sole(Spot { at: to, yaw }, side);
        self.steps.push(Step {
            side,
            start: now - 0.2,
            end: lands,
            from: self.last[side],
            to: sole,
            lift: 0.25 * self.sizes.leg(),
            is_run: true,
            apex: None,
        });
        self.last[side] = sole;
        let body = to - front * 0.25 * self.sizes.leg();
        self.keys.push((lands, Spot { at: body, yaw }));
        self.runs.push((now, lands, long, 0.55));
        self.next = Some(1 - side);
        (now + 0.04, lands, side)
    }

    /// Runs on to a place and stops there.
    pub fn run_out(&mut self, time: f32, to: Vec3) -> f32 {
        self.run_on(time, &[to], 1.0, true)
    }

    /// Nothing else begins before this time.
    pub fn rest(&mut self, time: f32) {
        self.wait(time);
    }

    /// Begins somewhere else.
    pub fn starts(&mut self, spot: Spot) {
        *self = Self::new(self.sizes.clone(), spot, self.ground.clone());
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
    fn go(&mut self, time: f32, spots: &[Goes], first: usize) -> f32 {
        self.go_on(time, spots, first, true)
    }

    /// [`Way::go`], and stops there or goes on.
    fn go_on(&mut self, time: f32, spots: &[Goes], first: usize, stops: bool) -> f32 {
        let mut now = self.wait(time);
        let mut side = first;
        let Some(end) = spots.last() else { return now };
        // Out of a run the foot behind has left the ground before the other one landed.
        let mut early = match (self.steps.last(), self.runs.last()) {
            (Some(step), Some(run)) if step.is_run && run.1 >= now - 1e-3 => 0.72 * run.2,
            _ => 0.0,
        };
        for (i, spot) in spots.iter().chain(stops.then_some(end)).enumerate() {
            let from = self.last[side];
            // The last foot stays behind the other one.
            let steps = if i == spots.len() { -2.0 } else { 0.0 };
            let to = self.stands_on(spot.spot, side, steps);
            let mut step = Step {
                side,
                start: now - early,
                end: now + spot.seconds,
                from,
                to,
                lift: 0.0,
                is_run: false,
                apex: None,
            };
            step.lift = self.lift(&step) + 0.3 * early * self.sizes.leg();
            early = 0.0;
            self.steps.push(step);
            self.last[side] = to;
            now += spot.seconds;
            self.push_middle(now);
            side = 1 - side;
        }
        self.next = (!stops).then_some(side);
        now
    }

    /// One step of one foot, for dances. The body goes to the middle between the feet.
    pub fn one(&mut self, time: f32, side: usize, spot: Spot, seconds: f32) -> f32 {
        let now = self.wait(time);
        let to = self.sole(spot, side);
        self.put(now, side, to, seconds, None)
    }

    /// Kicks with a foot, whose ankle gets to `apex`, and puts it back.
    pub fn kick(&mut self, time: f32, side: usize, apex: Vec3, seconds: f32) -> f32 {
        let now = self.wait(time);
        self.put(now, side, self.last[side], seconds, Some(apex))
    }

    fn put(&mut self, now: f32, side: usize, to: Sole, long: f32, apex: Option<Vec3>) -> f32 {
        let mut step = Step {
            side,
            start: now,
            end: now + long,
            from: self.last[side],
            to,
            lift: 0.0,
            is_run: false,
            apex,
        };
        step.lift = self.lift(&step);
        self.steps.push(step);
        self.last[side] = to;
        self.push_middle(now + long);
        now + long
    }

    fn push_middle(&mut self, time: f32) {
        let [a, b] = self.last.map(|s| s.spot);
        let before = self.end().1.yaw;
        let yaw = before + turned(before, a.yaw + 0.5 * turned(a.yaw, b.yaw));
        let at = (a.at + b.at) * 0.5;
        self.keys.push((time, Spot { at, yaw }));
    }

    /// Runs over `points` with round corners. There are moments in which no foot is on the ground.
    /// `speed` is 1 for about 3 m/s. Over stairs it walks fast, and runs on after them.
    pub fn run(&mut self, time: f32, points: &[Vec3], speed: f32) -> f32 {
        let start = self.end().1;
        let line = rounded(start.at, points);
        let lengths: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        let ground = Profile::new(&self.ground, start.at.y, length, |s| {
            along(&line, &lengths, s).0
        });
        let (Some(first), Some(last)) = (ground.risers.first(), ground.risers.last()) else {
            return self.run_on(time, points, speed, true);
        };
        // The way before the steps, over them, and after them
        let (before, after) = (first - 0.45, last + 0.3);
        let least = 2.2 * self.sizes.leg();
        let part = |a: f32, b: f32| -> Vec<Vec3> {
            let mut s = 0.0;
            let mut all = Vec::new();
            for (p, l) in line.iter().skip(1).zip(&lengths) {
                s += l;
                if s > a + 0.05 && s < b - 0.05 {
                    all.push(*p);
                }
            }
            all.push(along(&line, &lengths, b).0);
            all
        };
        let mut now = time;
        let mut at = 0.0;
        if before > least {
            now = self.run_on(now, &part(0.0, before), speed, false);
            at = before;
        }
        if length - after <= least {
            return self.walk_on(now, &part(at, length), 1.7, true);
        }
        now = self.walk_on(now, &part(at, after), 1.7, false);
        self.run_on(now, &part(after, length), speed, true)
    }

    /// A run over level ground that stops at the end or goes on.
    fn run_on(&mut self, time: f32, points: &[Vec3], speed: f32, stops: bool) -> f32 {
        let start = self.end().1;
        let line = rounded(start.at, points);
        let lengths: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        let at = |s: f32| along(&line, &lengths, s);
        let speed = speed.clamp(0.6, 1.8);
        let stride = self.sizes.leg() * 1.2 * speed.sqrt();
        let ground = Profile::new(&self.ground, start.at.y, length, |s| at(s).0);
        if length < stride * 1.6 {
            return self.walk_on(time, points, 1.7, stops);
        }
        let ahead = at(0.4).1;
        let time = if turned(start.yaw, ahead).abs() > 0.8 {
            self.turn(time, ahead)
        } else {
            time
        };
        let now = self.wait(time);
        let count = (length / stride).round().max(2.0);
        let beat = 0.33 / speed.sqrt();
        let (air, before) = (1.36 * beat, 0.36 * beat);
        let goes_on = self.next.take();
        let mut side = goes_on.unwrap_or(usize::from(turned(self.end().1.yaw, ahead) < 0.0));
        let mut lands = now;
        // Out of a run or a leap the foot behind has left the ground already.
        let early = if goes_on.is_some() && self.steps.last().is_some_and(|s| s.is_run) {
            0.72 * beat
        } else {
            0.0
        };
        for i in 1..=count as usize {
            let i = i as f32;
            // It starts with a slower step.
            lands += if i < 2.0 && goes_on.is_none() {
                beat * 1.5
            } else {
                beat
            };
            let s = length * i / count;
            let (mut place, yaw) = at(s);
            place.y = ground.height(s);
            let to = self.sole(Spot { at: place, yaw }, side);
            let mut step = Step {
                side,
                start: (lands - air - before).max(now - early),
                end: lands,
                from: self.last[side],
                to,
                lift: 0.0,
                is_run: true,
                apex: None,
            };
            step.lift = self.lift(&step) + 0.2 * self.sizes.leg();
            self.steps.push(step);
            self.last[side] = to;
            // A foot lands in front of the body, not far.
            let front = 0.27 * self.sizes.leg() * speed.sqrt();
            let own = (s - if i < count || !stops {
                front
            } else {
                0.5 * front
            })
            .max(0.0);
            let (mut body, _) = at(own);
            body.y = ground.height(own);
            let before = self.end().1.yaw;
            let yaw = before + turned(before, yaw);
            self.keys.push((lands, Spot { at: body, yaw }));
            side = 1 - side;
        }
        self.runs
            .push((now, lands, beat, if stops { 0.3 } else { 0.55 }));
        if !stops {
            self.next = Some(side);
            return lands;
        }
        // The other foot comes along.
        let (mut place, yaw) = at(length);
        place.y = ground.height(length);
        let to = self.sole(Spot { at: place, yaw }, side);
        let end = lands + 0.3;
        // It has left the ground before the last foot lands.
        let mut step = Step {
            side,
            start: lands - 0.3 * beat - before,
            end,
            from: self.last[side],
            to,
            lift: 0.0,
            is_run: false,
            apex: None,
        };
        step.lift = self.lift(&step) + 0.1 * self.sizes.leg();
        self.steps.push(step);
        self.last[side] = to;
        self.push_middle(end);
        end
    }

    /// How much it runs at a time, `0..1`, and where in its step it is: 0 when a foot lands.
    pub fn runs(&self, time: f32) -> (f32, f32) {
        let now = self.runs.iter().find(|r| (r.0..r.1 + r.3).contains(&time));
        now.map_or((0.0, 0.0), |(start, end, beat, tail)| {
            let part = ease((time - start) / 0.35) * ease((end + tail - time) / 0.45);
            (part, ((time - end) / beat).rem_euclid(1.0))
        })
    }

    /// Turns on the spot.
    pub fn turn(&mut self, time: f32, yaw: f32) -> f32 {
        let (end, spot) = self.end();
        let angle = turned(spot.yaw, yaw);
        if angle.abs() < 0.03 {
            return time.max(end);
        }
        let count = (angle.abs() / 0.9).ceil();
        let spots: Vec<Goes> = (1..=count as usize)
            .map(|i| Goes {
                spot: Spot {
                    at: spot.at,
                    yaw: spot.yaw + angle * i as f32 / count,
                },
                seconds: 0.42,
            })
            .collect();
        self.go(time, &spots, usize::from(angle < 0.0))
    }

    /// Steps to a place without turning to it: to the back, or to a side.
    pub fn shift(&mut self, time: f32, to: Vec3, yaw: f32, seconds: f32) -> f32 {
        let (_, start) = self.end();
        let way = (to - start.at).with_y(0.0);
        let angle = turned(start.yaw, yaw);
        let count = (way.length() / 0.36).max(angle.abs() / 0.9).ceil().max(1.0);
        let spots: Vec<Goes> = (1..=count as usize)
            .map(|i| {
                let part = i as f32 / count;
                Goes {
                    spot: Spot {
                        at: start.at + way * part,
                        yaw: start.yaw + angle * part,
                    },
                    seconds,
                }
            })
            .collect();
        let first = usize::from((start.turn() * Vec3::X).dot(way) < 0.0);
        self.go(time, &spots, first)
    }

    /// One step for each spot, for dances. `first` is the foot that begins.
    pub fn steps(&mut self, time: f32, spots: &[Spot], seconds: f32, first: usize) -> f32 {
        let spots: Vec<Goes> = (spots.iter())
            .map(|spot| Goes {
                spot: *spot,
                seconds,
            })
            .collect();
        self.go(time, &spots, first)
    }

    /// Walks over `points` with round corners, and stops at the last one. `speed` is 1 for a calm
    /// walk.
    pub fn walk(&mut self, time: f32, points: &[Vec3], speed: f32) -> f32 {
        self.walk_on(time, points, speed, true)
    }

    fn walk_on(&mut self, time: f32, points: &[Vec3], speed: f32, stops: bool) -> f32 {
        let start = self.end().1;
        let line = rounded(start.at, points);
        let lengths: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
        let length: f32 = lengths.iter().sum();
        if length < 0.02 {
            return self.wait(time);
        }
        let at = |s: f32| along(&line, &lengths, s);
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
        let ground = Profile::new(&self.ground, start.at.y, length, |s| at(s).0);
        let places = ground.places(step, &self.sizes);
        let mut yaw = self.end().1.yaw;
        let spots: Vec<Goes> = (places.iter())
            .map(|s| {
                let (mut at, ahead) = at(*s);
                at.y = ground.height(*s);
                // Feet do not turn further than this in a step.
                yaw += turned(yaw, ahead).clamp(-0.8, 0.8);
                Goes {
                    spot: Spot { at, yaw },
                    // The treads give the length of a step on stairs: who is fast has more of them.
                    seconds: if ground.risers.is_empty() {
                        0.56 / speed.sqrt()
                    } else {
                        0.64 / speed
                    },
                }
            })
            .collect();
        let angle = turned(self.end().1.yaw, spots[0].spot.yaw);
        let first = self.next.take().unwrap_or(usize::from(angle < 0.0));
        let end = self.go_on(time, &spots, first, stops);
        if !stops {
            return end;
        }
        let ahead = at(length).1;
        if turned(yaw, ahead).abs() > 0.05 {
            return self.turn(end, ahead);
        }
        end
    }

    /// The start and the end of each step.
    pub fn moves(&self) -> Vec<(f32, f32)> {
        let is_long = |s: &&Step| s.end - s.start > 0.05;
        let steps = self.steps.iter().filter(is_long);
        steps.map(|s| (s.start, s.end)).collect()
    }

    /// The body at a time, without corners in its speed.
    pub fn middle(&self, time: f32) -> Middle {
        let keys = &self.keys;
        let i = keys.partition_point(|(t, _)| *t <= time);
        if i == 0 || i == keys.len() {
            let spot = if i == 0 { keys[0].1 } else { self.end().1 };
            return Middle {
                spot,
                speed: 0.0,
                climb: 0.0,
            };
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
            climb: speed.y,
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
    fn rolled(&self, side: usize, sole: Sole, pitch: f32) -> Vec3 {
        let ankle = self.ankle(side);
        let z = if pitch > 0.0 {
            self.sizes.ball
        } else {
            self.sizes.ball * -0.35
        };
        let pivot = Vec3::new(ankle.x, 0.0, ankle.z + z);
        let turn = Quat::from_rotation_arc(Vec3::Y, sole.up) * sole.spot.turn();
        sole.spot.at + turn * (pivot + Quat::from_rotation_x(pitch) * (ankle - pivot))
    }

    /// The part of the full stride that a step goes.
    fn reach(&self, s: &Step) -> f32 {
        let way = (s.to.spot.at - s.from.spot.at).with_y(0.0).length();
        (way / (2.0 * self.sizes.step())).min(1.2)
    }

    /// How far the foot is rolled when it leaves and when it lands.
    fn pitches(&self, s: &Step) -> (f32, f32) {
        if s.is_run {
            return (0.95, -0.12);
        }
        let (far, rise) = (self.reach(s), s.to.spot.at.y - s.from.spot.at.y);
        // Down a stair the toes come first, and up a stair the whole foot.
        let lands = if s.to.up == Vec3::Y && rise < -0.08 {
            0.3
        } else if s.to.up == Vec3::Y && rise > 0.08 {
            0.0
        } else {
            -0.32 * far
        };
        (0.12 + 0.55 * far, lands)
    }

    /// A foot on its way, `x` from 0 to 1.
    fn flies(&self, s: &Step, x: f32) -> Foot {
        if let Some(apex) = s.apex {
            let from = self.rolled(s.side, s.from, 0.1);
            // Fast to the front, and calm back
            let far = if x < 0.4 {
                ease(x / 0.4)
            } else {
                1.0 - ease((x - 0.4) / 0.6)
            };
            let bent = Vec3::Y * 0.18 * self.sizes.leg() * (far * PI).sin();
            return Foot {
                ankle: from.lerp(apex, far) + bent,
                yaw: s.from.spot.yaw,
                tilt: Quat::IDENTITY,
                pitch: 0.1 - 0.55 * far,
                stands: 0.0,
            };
        }
        let (up, down) = self.pitches(s);
        let from = self.rolled(s.side, s.from, up);
        let to = self.rolled(s.side, s.to, down);
        // Up it goes before it goes to the front, and down after that.
        let rise = to.y - from.y;
        let steep = (rise.abs() / 0.12).min(1.0);
        let (late, fast) = (1.0 - 0.2 * steep, 1.0 + steep);
        // It moves fast in the middle and lands without a hit.
        let (way, high) = if rise > 0.0 {
            (ease((x - 1.0 + late) / late), ease(x * fast))
        } else {
            (ease(x / late), 1.0 - ease((1.0 - x) * fast))
        };
        // A runner pulls the heel up behind, early.
        let raised = if s.is_run {
            (x.powf(0.75) * PI).sin().powi(2)
        } else {
            (x * PI).sin().powi(2)
        };
        let height = from.y + rise * high + raised * s.lift;
        let tilt = |sole: Sole| Quat::from_rotation_arc(Vec3::Y, sole.up);
        // One foot before the other one goes around it.
        let aside = if self
            .line
            .is_some_and(|l| (l.0.y - s.to.spot.at.y).abs() < 1e-4)
        {
            let out = if s.side == 0 { Vec3::X } else { Vec3::NEG_X };
            s.from.spot.turn() * out * around(x) * 0.11 * self.sizes.leg()
        } else {
            Vec3::ZERO
        };
        Foot {
            ankle: from.lerp(to, way).with_y(height) + aside,
            yaw: s.from.spot.yaw + turned(s.from.spot.yaw, s.to.spot.yaw) * way,
            tilt: tilt(s.from).slerp(tilt(s.to), way),
            pitch: up + (down - up) * ease(x * 1.1),
            stands: 0.0,
        }
    }

    /// How far a foot has to be raised, so that it gets over edges.
    fn lift(&self, step: &Step) -> f32 {
        let calm = (0.025 + 0.05 * self.reach(step)) * self.sizes.leg() / 0.8;
        let mut step = *step;
        step.lift = calm;
        let (a, b) = (step.from.spot.at.y, step.to.spot.at.y);
        if (a - b).abs() < 0.04 && step.from.up == Vec3::Y && step.to.up == Vec3::Y {
            let middle = step.from.spot.at.lerp(step.to.spot.at, 0.5);
            let under = self.ground.between(middle, a.min(b) - 0.3, a.max(b) + 0.2);
            if under.is_none_or(|y| y < a.max(b) + 0.01) {
                return calm;
            }
        }
        let k = self.sizes.leg() / 0.8;
        let mut more = 0.0f32;
        for i in 6..=42 {
            let x = i as f32 / 48.0;
            let foot = self.flies(&step, x);
            let turn =
                foot.tilt * Quat::from_rotation_y(foot.yaw) * Quat::from_rotation_x(foot.pitch);
            let ball = self.sizes.ball;
            let at = |z: f32| foot.ankle + turn * Vec3::new(0.0, -self.sizes.ankle.y, z);
            // The toes stay level when the heel is up.
            let toes = at(ball) + Quat::from_rotation_y(foot.yaw) * Vec3::Z * 0.05 * k;
            for p in [at(-0.35 * ball), at(ball), toes] {
                if let Some(y) = self.ground.between(p, a.min(b) - 0.3, a.max(b) + 0.2) {
                    more = more.max((y + 0.015 - p.y) / (x * PI).sin().powi(2));
                }
            }
        }
        calm + more.min(0.3)
    }

    pub fn foot(&self, side: usize, time: f32) -> Foot {
        let own = || self.steps.iter().filter(move |s| s.side == side);
        let stand = |sole: Sole, pitch: f32| Foot {
            ankle: self.rolled(side, sole, pitch),
            yaw: sole.spot.yaw,
            tilt: Quat::from_rotation_arc(Vec3::Y, sole.up),
            pitch,
            stands: 1.0,
        };
        let up = |s: &Step| self.pitches(s).0;
        let down = |s: &Step| self.pitches(s).1;
        let next = own().find(|s| s.end > time);
        let before = own().rev().find(|s| s.end <= time);
        if let Some(s) = next {
            let long = s.end - s.start;
            let leaves = s.start + BOTH * long;
            let rises = s.start - BOTH * long;
            if time >= leaves {
                return self.flies(s, (time - leaves) / (s.end - leaves));
            }
            if time > rises {
                let x = (time - rises) / (leaves - rises);
                // It may have come down only just now.
                let landed =
                    before.map_or(1.0, |b| ease((time - b.end) / (BOTH * (b.end - b.start))));
                let heel = before.map_or(0.0, |b| down(b) * (1.0 - landed));
                let mut foot = stand(s.from, up(s) * x * x + heel);
                foot.stands = (1.0 - ease(x)) * landed;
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

    /// How far a foot that stands is above the ground, `None` when there is no ground at all.
    pub fn floats(&self, side: usize, time: f32) -> Option<f32> {
        let foot = self.foot(side, time);
        if foot.stands < 0.5 || foot.pitch.abs() > 0.02 {
            return None;
        }
        let sole = foot.ankle - foot.tilt * Vec3::Y * self.sizes.ankle.y;
        let front = Quat::from_rotation_y(foot.yaw) * Vec3::Z;
        // One of its ends is enough on a stair.
        let ends = [-0.3 * self.sizes.ball, self.sizes.ball].map(|z| sole + front * z);
        let by = ends.map(|p| self.ground.floats(p));
        by.into_iter().flatten().reduce(f32::min)
    }

    /// How far the left foot is ahead of the right one, in steps, for the arms.
    pub fn stride(&self, time: f32) -> f32 {
        let front = self.middle(time).spot.front();
        let way = self.foot(0, time).ankle - self.foot(1, time).ankle;
        (way.dot(front) / self.sizes.step()).clamp(-1.3, 1.3)
    }
}

/// A place on a line at a distance from its start, and the angle there.
pub(super) fn along(line: &[Vec3], lengths: &[f32], mut s: f32) -> (Vec3, f32) {
    for (w, l) in line.windows(2).zip(lengths) {
        if s <= *l {
            let way = w[1] - w[0];
            return (w[0] + way * (s / l.max(1e-6)), yaw_of(way));
        }
        s -= l;
    }
    let [a, b] = [line[line.len() - 2], line[line.len() - 1]];
    (b, yaw_of(b - a))
}

/// The ground along a way.
struct Profile {
    /// The height for each `PART`
    heights: Vec<f32>,
    length: f32,
    /// Where a stair goes up or down
    risers: Vec<f32>,
}

const PART: f32 = 0.01;

impl Profile {
    fn new(ground: &Ground, start: f32, length: f32, at: impl Fn(f32) -> Vec3) -> Self {
        let mut now = start;
        let mut heights: Vec<f32> = Vec::new();
        let mut risers = Vec::new();
        for i in 0..=(length / PART).ceil() as usize {
            let place = at((i as f32 * PART).min(length));
            let y = ground.height(place.with_y(now)).unwrap_or(place.y);
            if i > 0 && (y - now).abs() > 0.035 {
                risers.push((i as f32 - 0.5) * PART);
            }
            now = y;
            heights.push(y);
        }
        Self {
            heights,
            length,
            risers,
        }
    }

    fn height(&self, s: f32) -> f32 {
        let i = (s / PART).round() as usize;
        self.heights[i.min(self.heights.len() - 1)]
    }

    /// Where the feet go, one after the other. On stairs one step for each tread, with the whole foot
    /// on it.
    fn places(&self, step: f32, sizes: &Sizes) -> Vec<f32> {
        if self.risers.is_empty() {
            let count = (self.length / step - 0.15).ceil().max(1.0);
            return (1..=count as usize)
                .map(|i| self.length * i as f32 / count)
                .collect();
        }
        let k = sizes.leg() / 0.8;
        // The riser is known to half a centimeter.
        let spare = 0.05 * k + 0.6 * PART;
        let (heel, toe) = (spare - sizes.ankle.z, sizes.ankle.z + sizes.ball + spare);
        let crossed = |a: f32, b: f32| self.risers.iter().filter(|r| **r > a && **r <= b).count();
        let mut all = Vec::new();
        let mut now = 0.0;
        while self.length - now > 0.02 {
            let rest = self.length - now;
            if rest <= step * 1.1 && crossed(now, self.length) <= 1 {
                all.push(self.length);
                break;
            }
            let fits = |s: f32| crossed(s - heel, s + toe) == 0;
            let steps = (1..=((step.min(rest) - 0.1) / PART).max(1.0) as usize).rev();
            let mut places = steps.map(|i| now + 0.1 + i as f32 * PART);
            let next = (places.clone().find(|s| crossed(now, *s) <= 1 && fits(*s)))
                // The treads are shorter than a foot: the ball has to be on them.
                .or_else(|| {
                    places.find(|s| crossed(now, *s) == 1 && crossed(*s, s + toe * 0.6) == 0)
                })
                .unwrap_or(now + (0.28f32).min(rest));
            all.push(next);
            now = next;
        }
        if all.is_empty() {
            all.push(self.length);
        }
        all
    }
}

/// A line over points whose corners are round, as people walk.
pub(super) fn rounded(start: Vec3, points: &[Vec3]) -> Vec<Vec3> {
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
            toes: 0.03,
        };
        let start = Spot {
            at: Vec3::ZERO,
            yaw: 0.0,
        };
        Way::new(sizes, start, Arc::default())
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
