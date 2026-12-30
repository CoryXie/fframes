//! How light goes through [`Smoke`]. Where it meets something is found by trying: light goes as if
//! a block of the grid were as thick as its thickest place, and at each stop a dice tells whether
//! something is there (Woodcock 1965).

use std::cell::Cell;
use std::f32::consts::PI;

use glam::{Mat4, Vec2, Vec3, vec3};

use super::sampler::hash;
use super::thin_film;
use crate::Smoke;
use crate::smoke::{BLOCK, Grid};

/// How many places of a fire a ray looks at when all of the box is as hot as can be.
const LOOKS: f32 = 24.0;

/// Random numbers for the many stops in smoke. A long way leaves nothing of an even spread of
/// samples, so plain ones do.
pub(crate) struct Dice(Cell<u32>);

impl Dice {
    pub fn new(pixel: u32, sample: u32) -> Self {
        Self(Cell::new(hash(hash(pixel ^ 0x6d2b_79f5) ^ sample)))
    }

    fn roll(&self) -> Vec2 {
        let a = hash(self.0.get());
        let b = hash(a + 1);
        self.0.set(b);
        Vec2::new((a >> 8) as f32, (b >> 8) as f32) / 16_777_216.0
    }
}

/// A box with smoke, ready to trace.
pub(crate) struct Volume<'s> {
    pub smoke: &'s Smoke,
    pub grid: &'s Grid,
    /// From the world to cells.
    pub to_cells: Mat4,
    /// How often a ray looks at a fire for each meter and unit of heat.
    pub looks: f32,
}

/// The parts of a ray in the blocks of a grid.
struct March<'g> {
    grid: &'g Grid,
    origin: Vec3,
    direction: Vec3,
    at: f32,
    end: f32,
}

impl<'g> March<'g> {
    /// `None` when the ray misses the box before `end`.
    fn new(volume: &'g Volume, origin: Vec3, direction: Vec3, end: f32) -> Option<Self> {
        let grid = volume.grid;
        let origin = volume.to_cells.transform_point3(origin);
        let direction = volume.to_cells.transform_vector3(direction);
        let [x, y, z] = grid.size.map(|n| n as f32);
        let inverse = direction.recip();
        let a = -origin * inverse;
        let b = (vec3(x, y, z) - origin) * inverse;
        let near = a.min(b).max_element().max(0.0);
        let far = a.max(b).min_element().min(end);
        (near < far).then_some(Self {
            grid,
            origin,
            direction,
            at: near,
            end: far,
        })
    }

    /// The next part of the ray, and the largest density and heat there.
    fn next(&mut self) -> Option<(f32, f32, Vec2)> {
        if self.at >= self.end {
            return None;
        }
        let side = BLOCK as f32;
        let last = vec3(
            self.grid.blocks[0] as f32,
            self.grid.blocks[1] as f32,
            self.grid.blocks[2] as f32,
        ) - 1.0;
        // A little ahead, so that the ray is in the next block after it reached its side.
        let ahead = self.at + 1e-3 / self.direction.length();
        let block = ((self.origin + self.direction * ahead) / side)
            .floor()
            .clamp(Vec3::ZERO, last);
        let sides = (block + self.direction.cmpgt(Vec3::ZERO).select_one()) * side;
        let ways = (sides - self.origin) / self.direction;
        let way = |x: f32, d: f32| if d == 0.0 { f32::INFINITY } else { x };
        let out = way(ways.x, self.direction.x)
            .min(way(ways.y, self.direction.y))
            .min(way(ways.z, self.direction.z));
        let from = self.at;
        self.at = out.max(ahead).min(self.end);
        let [w, h, _] = self.grid.blocks;
        let index = (block.z as usize * h + block.y as usize) * w + block.x as usize;
        Some((from, self.at, self.grid.most[index]))
    }

    fn sample(&self, t: f32) -> Vec2 {
        self.grid.sample(self.origin + self.direction * t)
    }
}

trait SelectOne {
    fn select_one(self) -> Vec3;
}

impl SelectOne for glam::BVec3 {
    /// 1 where it is true.
    fn select_one(self) -> Vec3 {
        Vec3::select(self, Vec3::ONE, Vec3::ZERO)
    }
}

impl<'s> Volume<'s> {
    pub fn new(smoke: &'s Smoke) -> Option<Self> {
        let grid = &*smoke.grid;
        let to_unit = smoke.transform.inverse();
        let cells = vec3(
            grid.size[0] as f32,
            grid.size[1] as f32,
            grid.size[2] as f32,
        );
        let diagonal = smoke.transform.transform_vector3(Vec3::ONE).length();
        let fits = to_unit.is_finite() && diagonal > 0.0;
        fits.then(|| Self {
            smoke,
            grid,
            to_cells: Mat4::from_scale(cells) * to_unit,
            looks: LOOKS / diagonal,
        })
    }

    pub fn burns(&self) -> bool {
        !self.smoke.glow.is_empty()
    }

    /// Where light meets something before `end`. `u` is the random number for the first try.
    pub fn meet(&self, from: Vec3, to: Vec3, end: f32, u: f32, dice: &Dice) -> Option<f32> {
        let mut march = March::new(self, from, to, end)?;
        let mut left = -(1.0 - u).ln();
        while let Some((mut a, b, most)) = march.next() {
            let most = most.x * self.smoke.density;
            if most <= 0.0 {
                continue;
            }
            loop {
                let way = left / most;
                if a + way >= b {
                    left -= (b - a) * most;
                    break;
                }
                a += way;
                let u = dice.roll();
                if u.x * most < march.sample(a).x * self.smoke.density {
                    return Some(a);
                }
                left = -(1.0 - u.y).ln();
            }
        }
        None
    }

    /// The part of the light that gets through before `end`, right in the mean.
    pub fn clearness(&self, from: Vec3, to: Vec3, end: f32, dice: &Dice) -> f32 {
        let Some(mut march) = March::new(self, from, to, end) else {
            return 1.0;
        };
        let mut clear = 1.0;
        let mut left = -(1.0 - dice.roll().x).ln();
        while let Some((mut a, b, most)) = march.next() {
            let most = most.x * self.smoke.density;
            if most <= 0.0 {
                continue;
            }
            loop {
                let way = left / most;
                if a + way >= b {
                    left -= (b - a) * most;
                    break;
                }
                a += way;
                clear *= 1.0 - march.sample(a).x * self.smoke.density / most;
                let u = dice.roll();
                if clear < 0.1 {
                    // Half of what is nearly dark is dark, and the other half stands for it.
                    if u.x < 0.5 {
                        return 0.0;
                    }
                    clear *= 2.0;
                }
                left = -(1.0 - u.y).ln();
            }
        }
        clear
    }

    /// The light of the fire on the ray before `end`, right in the mean.
    pub fn glow(&self, from: Vec3, to: Vec3, end: f32, dice: &Dice) -> Vec3 {
        let mut light = Vec3::ZERO;
        if !self.burns() {
            return light;
        }
        let Some(mut march) = March::new(self, from, to, end) else {
            return light;
        };
        let mut left = -(1.0 - dice.roll().x).ln();
        while let Some((mut a, b, most)) = march.next() {
            let often = most.y * self.looks;
            if often <= 0.0 {
                continue;
            }
            loop {
                let way = left / often;
                if a + way >= b {
                    left -= (b - a) * often;
                    break;
                }
                a += way;
                light += self.color(march.sample(a).y) / often;
                left = -(1.0 - dice.roll().x).ln();
            }
        }
        light
    }

    fn color(&self, heat: f32) -> Vec3 {
        let last = self.smoke.glow.len() - 1;
        let x = heat.clamp(0.0, 1.0) * last as f32;
        let i = (x as usize).min(last.saturating_sub(1));
        let next = (i + 1).min(last);
        self.smoke.glow[i]
            .0
            .lerp(self.smoke.glow[next].0, x - i as f32)
    }

    /// The colors of the fire for the GPU.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn ramp(&self) -> [Vec3; crate::smoke::RAMP] {
        std::array::from_fn(|i| {
            if self.burns() {
                self.color(i as f32 / (crate::smoke::RAMP - 1) as f32)
            } else {
                Vec3::ZERO
            }
        })
    }
}

/// The part of the light that goes on at an angle with the cosine `cos`, for `forward`.
pub(crate) fn phase(forward: f32, cos: f32) -> f32 {
    let g = forward.clamp(-0.99, 0.99);
    let d = (1.0 + g * g - 2.0 * g * cos).max(1e-6);
    (1.0 - g * g) / (4.0 * PI * d * d.sqrt())
}

/// The color of something that glows because it is hot, with the brightness 1.
pub(crate) fn blackbody(kelvin: f32) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for i in 0..=80 {
        let w = 380.0 + 5.0 * i as f32;
        let light = (560.0 / w).powi(5) / ((1.4388e7 / (w * kelvin)).min(80.0).exp() - 1.0);
        sum += thin_film::matching(w) * light;
    }
    // `matching` makes daylight white. A black body is seen with the plain colors of the screen.
    let sum = sum / vec3(0.460_2, 0.487_2, 0.463_3);
    // Deep red is outside of what a screen shows, so it has a little less than no blue.
    sum / sum.dot(vec3(0.2126, 0.7152, 0.0722)).max(1e-30)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke that gets thicker along X, which a ray crosses at an angle.
    fn ramp() -> Smoke {
        Smoke::with_heat([40, 24, 24], Vec3::splat(-1.0), vec3(3.0, 1.0, 1.0), |p| {
            (1.0 + 0.5 * p.x, 0.5)
        })
    }

    #[test]
    fn light_gets_through_as_beer_says() {
        let smoke = ramp();
        let volume = Volume::new(&smoke).unwrap();
        let (from, to) = (vec3(-3.0, -0.4, 0.2), vec3(1.0, 0.1, 0.0).normalize());
        // From -1 to 3 along X.
        let depth = (0.5 * 4.0 + 0.25 * 16.0) / to.x;
        let expected = (-depth).exp();
        let count = 200_000;
        let (mut clear, mut met) = (0.0, 0.0);
        for i in 0..count {
            let dice = Dice::new(1, i);
            clear += volume.clearness(from, to, 1e30, &dice);
            let u = dice.roll().x;
            met += f32::from(volume.meet(from, to, 1e30, u, &dice).is_none());
        }
        let count = count as f32;
        assert!(
            (clear / count / expected - 1.0).abs() < 0.05,
            "{} {expected}",
            clear / count
        );
        assert!(
            (met / count - expected).abs() < 0.001,
            "{} {expected}",
            met / count
        );
        // Half of the way, and past the box.
        let half: f32 = (0..20_000)
            .map(|i| volume.clearness(from, to, 4.0 / to.x, &Dice::new(2, i)))
            .sum();
        let expected = (-(0.5 * 2.0 + 0.25 * 4.0) / to.x).exp();
        assert!((half / 20_000.0 / expected - 1.0).abs() < 0.02);
        assert_eq!(volume.clearness(from, -to, 1e30, &Dice::new(0, 0)), 1.0);
    }

    #[test]
    fn fire_shines_for_each_meter() {
        let mut smoke = ramp();
        smoke.glow = vec![crate::Rgb::BLACK, crate::Rgb::linear(2.0, 1.0, 0.5)];
        let volume = Volume::new(&smoke).unwrap();
        let from = vec3(-3.0, 0.3, 0.2);
        let sum: Vec3 = (0..20_000)
            .map(|i| volume.glow(from, Vec3::X, 1e30, &Dice::new(3, i)))
            .sum();
        // Four meters with half of the heat.
        let found = sum / 20_000.0;
        assert!(
            (found / vec3(4.0, 2.0, 1.0) - 1.0).abs().max_element() < 0.02,
            "{found}"
        );
    }

    #[test]
    fn hot_things_get_white() {
        let (candle, sun) = (blackbody(1900.0), blackbody(6504.0));
        assert!(
            candle.x > 2.0 * candle.y && candle.y > 3.0 * candle.z,
            "{candle}"
        );
        assert!((sun - 1.0).abs().max_element() < 0.08, "{sun}");
        // The table of Cycles at 2600 K.
        let bulb = blackbody(2600.0);
        assert!(
            (bulb - vec3(1.999, 0.787, 0.165)).abs().max_element() < 0.03,
            "{bulb}"
        );
        assert!(blackbody(100.0).is_finite() && blackbody(800.0).x > 3.0);
    }
}
