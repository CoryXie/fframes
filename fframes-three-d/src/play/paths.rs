//! Ways around people who are there, or who go across at that time.

use glam::{Vec3, vec3};

use super::{Play, Role};

/// People who walk keep the middles of their bodies so far from each other, and go around by this.
const NEAR: f32 = 0.46;
const AROUND: f32 = 0.66;
/// The speed of a calm walk, in m/s
const WALK: f32 = 1.03;
pub(super) const RUN: f32 = 2.9;

impl Play {
    /// Walks over these places, and around who is in the way.
    pub(super) fn goes(&mut self, role: Role, time: f32, places: &[Vec3], speed: f32) -> f32 {
        let (time, places) = self.around(role, time, places, WALK * speed);
        self.actor(role).way.walk(time, &places, speed)
    }

    /// When to go, and these places with others between them, so that the way goes around people. When there is
    /// no free way yet, it waits up to 2.1 s. It knows what is planned so far. At the start and at the end
    /// someone may be near.
    pub(super) fn around(
        &self,
        role: Role,
        time: f32,
        places: &[Vec3],
        speed: f32,
    ) -> (f32, Vec<Vec3>) {
        let start = self.mark(role).at;
        let all: Vec<Vec3> = std::iter::once(start)
            .chain(places.iter().copied())
            .collect();
        let straight: f32 = all.windows(2).map(|w| w[0].distance(w[1])).sum();
        let mut best = (f32::MAX, time, Vec::new());
        for waits in [0.0, 0.7, 1.4, 2.1] {
            let (length, way) = self.best(role, time + waits, all.clone(), speed, 4);
            if length + waits < best.0 {
                best = (length + waits, time + waits, way);
            }
            if best.0 < straight + 1.0 {
                break;
            }
        }
        best.2.remove(0);
        (best.1, best.2)
    }

    /// The shortest way around people with so many new places, and its length. To go through someone counts
    /// as 4 m.
    fn best(
        &self,
        role: Role,
        time: f32,
        all: Vec<Vec3>,
        speed: f32,
        depth: usize,
    ) -> (f32, Vec<Vec3>) {
        let length: f32 = all.windows(2).map(|w| w[0].distance(w[1])).sum();
        let Some((i, places)) = self.detour(role, time, &all, speed) else {
            return (length, all);
        };
        let mut best = (length + 4.0, all.clone());
        for place in places.into_iter().filter(|_| depth > 0) {
            let mut other = all.clone();
            other.insert(i, place);
            let other = self.best(role, time, other, speed, depth - 1);
            if other.0 < best.0 - 1e-3 {
                best = other;
            }
        }
        best
    }

    /// Where a way first comes to someone, and the free places on both sides of them.
    fn detour(
        &self,
        role: Role,
        time: f32,
        all: &[Vec3],
        speed: f32,
    ) -> Option<(usize, Vec<Vec3>)> {
        let flat = |v: Vec3| v.with_y(0.0);
        let length: f32 = all.windows(2).map(|w| flat(w[1] - w[0]).length()).sum();
        let own = self.actors[role.0].scale();
        let mut gone = 0.0;
        for (i, w) in all.windows(2).enumerate() {
            let way = flat(w[1] - w[0]);
            let long = way.length();
            let ahead = way.normalize_or(Vec3::Z);
            let steps = (long / 0.08).ceil() as usize;
            for k in 0..steps {
                let s = long * k as f32 / steps as f32;
                let at = w[0].lerp(w[1], k as f32 / steps as f32);
                let far = gone + s;
                // Who it goes to is at the end.
                if length - far < 0.6 {
                    return None;
                }
                let now = time + far / speed;
                for (k, other) in self.actors.iter().enumerate() {
                    let size = f32::midpoint(own, other.scale());
                    let place = |t: f32| other.way.middle(t).spot.at;
                    let hits = |t: f32| {
                        let off = place(t) - at;
                        off.y.abs() < 0.6 && flat(off).length() < NEAR * size
                    };
                    // Nobody knows exactly when they meet.
                    let when = [now, now - 0.3, now + 0.3].into_iter().find(|t| hits(*t));
                    let Some(when) = when.filter(|_| k != role.0) else {
                        continue;
                    };
                    let there = place(when);
                    // Away from who was near at the start
                    if flat(there - w[0]).dot(ahead) < 0.12 * size
                        || flat(there - all[0]).length() < 0.3 * size
                    {
                        continue;
                    }
                    let side = vec3(ahead.z, 0.0, -ahead.x);
                    let moves = flat(place(when + 0.3) - place(when - 0.3)).dot(side);
                    // Behind who goes across, or where there is more room
                    let first = if moves.abs() > 0.1 {
                        -moves.signum()
                    } else if flat(at - there).dot(side) < -0.02 {
                        -1.0
                    } else {
                        1.0
                    };
                    let places = [first, -first].map(|x| {
                        let place = there + side * x * AROUND * size;
                        place.with_y(at.y)
                    });
                    let free = places.into_iter();
                    let free = free.filter(|p| self.is_free(role, when, at, *p));
                    return Some((i + 1, free.collect()));
                }
            }
            gone += long;
        }
        None
    }

    /// Whether someone can go to a place beside the way: the ground goes on, and there is no wall and nobody.
    fn is_free(&self, role: Role, time: f32, from: Vec3, to: Vec3) -> bool {
        let ground = |p: Vec3| self.ground.between(p, p.y - 0.06, p.y + 0.06).is_some();
        let way = to - from;
        let beyond = to + way.normalize_or(Vec3::X) * 0.2;
        let wall = [0.3, 1.0].iter().any(|y| {
            let from = from + Vec3::Y * *y;
            self.ground.wall(from, beyond - to + way).is_some()
        });
        let is_taken = (self.actors.iter().enumerate()).any(|(k, other)| {
            let off = other.way.middle(time).spot.at - to;
            k != role.0 && off.y.abs() < 0.6 && off.with_y(0.0).length() < 0.4 * other.scale()
        });
        ground(to) && ground(beyond) && ground(from.lerp(to, 0.5)) && !wall && !is_taken
    }
}
