//! Smoke, clouds and fire: air whose density is different at each place.

use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3, ivec3, vec3};
use half::f16;
use rayon::prelude::*;

use crate::{Rgb, noise};

/// The side of the blocks of cells whose largest numbers are known.
pub(crate) const BLOCK: usize = 8;
/// The number of colors of the light of fire.
pub(crate) const RAMP: usize = 32;

/// The density and the heat of the cells of a box, X first, then Y, then Z.
#[derive(Debug)]
pub(crate) struct Grid {
    pub size: [usize; 3],
    pub cells: Vec<[f16; 2]>,
    /// The number of blocks along each side.
    pub blocks: [usize; 3],
    /// The largest density and heat in each block and in the cells beside it.
    pub most: Vec<Vec2>,
}

impl Grid {
    pub fn new(size: [usize; 3], cells: Vec<[f16; 2]>) -> Self {
        let blocks = size.map(|n| n.div_ceil(BLOCK));
        let most = (0..blocks.iter().product::<usize>())
            .into_par_iter()
            .map(|i| {
                let at = [
                    i % blocks[0],
                    i / blocks[0] % blocks[1],
                    i / blocks[0] / blocks[1],
                ];
                // Between two cells there is a bit of both, so the next cell counts too.
                let range = |k: usize| {
                    let first = at[k] * BLOCK;
                    first.saturating_sub(1)..(first + BLOCK + 1).min(size[k])
                };
                let mut most = Vec2::ZERO;
                for z in range(2) {
                    for y in range(1) {
                        for x in range(0) {
                            let cell = cells[(z * size[1] + y) * size[0] + x];
                            most = most.max(Vec2::new(cell[0].to_f32(), cell[1].to_f32()));
                        }
                    }
                }
                most
            })
            .collect();
        Self {
            size,
            cells,
            blocks,
            most,
        }
    }

    /// The density and the heat at a place in cells, a mean of the eight cells around it.
    pub fn sample(&self, p: Vec3) -> Vec2 {
        let p = p - 0.5;
        let low = p.floor();
        let f = p - low;
        let low = low.as_ivec3();
        let last = ivec3(
            self.size[0] as i32,
            self.size[1] as i32,
            self.size[2] as i32,
        ) - 1;
        let at = |x: i32, y: i32, z: i32| {
            let c = (low + ivec3(x, y, z))
                .clamp(glam::IVec3::ZERO, last)
                .as_uvec3();
            let i = (c.z as usize * self.size[1] + c.y as usize) * self.size[0] + c.x as usize;
            let cell = self.cells[i];
            Vec2::new(cell[0].to_f32(), cell[1].to_f32())
        };
        let row = |y: i32, z: i32| at(0, y, z).lerp(at(1, y, z), f.x);
        let plane = |z: i32| row(0, z).lerp(row(1, z), f.y);
        plane(0).lerp(plane(1), f.z)
    }
}

/// Smoke, a cloud or a fire in a box. [`Scene::smoke`](crate::Scene::smoke) puts it into the
/// scene. Only path tracing shows it.
///
/// Light scatters in it, so it throws shadows on the ground and on itself, and fire lights what
/// is near. For an even mist in a whole room [`Air`](crate::Air) is faster.
///
/// ```rust
/// use fframes::three_d::*;
///
/// // In render_frame: smoke that rises from a chimney.
/// let time = 2.5;
/// let smoke = Smoke::plume(vec3(-0.5, 0.0, -0.5), vec3(0.5, 3.0, 0.5), 96, time).color(0x888888);
/// // Any function of the place makes one too: a ball of fog.
/// let ball = Smoke::new([64; 3], Vec3::splat(-1.0), Vec3::splat(1.0), |p| {
///     (1.0 - p.length()).max(0.0) * 8.0
/// });
/// let scene = Scene::new().smoke(smoke).smoke(ball);
/// ```
#[derive(Debug, Clone)]
pub struct Smoke {
    pub(crate) grid: Arc<Grid>,
    /// From the cube with the corners 0 and 1 to the world. Change it to move, turn or stretch
    /// the smoke.
    pub transform: Mat4,
    /// Multiplies the density. Default 1.
    pub density: f32,
    /// The part of the light that goes on after it met something. Default white, as in clouds and
    /// steam. The smoke of a fire is darker.
    pub color: Rgb,
    /// Whether light goes on in about the same direction, `-1..1`. Default 0. Clouds have about
    /// 0.8, which makes their edges bright in front of the sun.
    pub forward: f32,
    /// The light that hot places send out for each meter, from no heat to the heat 1. Empty
    /// without fire. The first color is black.
    pub glow: Vec<Rgb>,
}

impl Smoke {
    /// Smoke between the corners `min` and `max` of a box with `size` cells along X, Y and Z.
    /// `density(place)` tells how often light meets something there, per meter: 1 is thin smoke,
    /// 10 is thick, 50 looks solid.
    pub fn new(
        size: [usize; 3],
        min: Vec3,
        max: Vec3,
        density: impl Fn(Vec3) -> f32 + Sync,
    ) -> Self {
        Self::with_heat(size, min, max, |p| (density(p), 0.0))
    }

    /// [`Smoke::new`] with a heat for each place, from 0 to 1. [`Smoke::burning`] gives it light.
    pub fn with_heat(
        size: [usize; 3],
        min: Vec3,
        max: Vec3,
        cell: impl Fn(Vec3) -> (f32, f32) + Sync,
    ) -> Self {
        let size = size.map(|n| n.clamp(1, 1024));
        let step = (max - min) / vec3(size[0] as f32, size[1] as f32, size[2] as f32);
        let cells = (0..size.iter().product::<usize>())
            .into_par_iter()
            .map(|i| {
                let at = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
                let place = min + (vec3(at[0] as f32, at[1] as f32, at[2] as f32) + 0.5) * step;
                let (density, heat) = cell(place);
                [
                    f16::from_f32(density.max(0.0)),
                    f16::from_f32(heat.clamp(0.0, 1.0)),
                ]
            })
            .collect();
        Self {
            grid: Arc::new(Grid::new(size, cells)),
            transform: Mat4::from_translation(min) * Mat4::from_scale(max - min),
            density: 1.0,
            color: Rgb::WHITE,
            forward: 0.0,
            glow: Vec::new(),
        }
    }

    /// The number of cells along X, Y and Z, and the density and the heat of each, X first. For
    /// other programs.
    pub fn cells(&self) -> ([usize; 3], impl Iterator<Item = Vec2> + '_) {
        let cells = self.grid.cells.iter();
        let numbers = cells.map(|c| Vec2::new(c[0].to_f32(), c[1].to_f32()));
        (self.grid.size, numbers)
    }

    /// Sets the color, see [`Smoke::color`].
    pub fn color(mut self, color: impl Into<Rgb>) -> Self {
        self.color = color.into();
        self
    }

    /// Makes the smoke thicker or thinner.
    pub fn density(mut self, factor: f32) -> Self {
        self.density = factor;
        self
    }

    /// Sets how much light keeps its direction, see [`Smoke::forward`].
    pub fn forward(mut self, forward: f32) -> Self {
        self.forward = forward;
        self
    }

    /// Lets hot places shine like real fire. The heat 1 has the temperature `kelvin`: 1200 is
    /// dark red, 1900 a candle, 6000 white. `strength` is the light that it sends out per meter.
    /// Cooler places are redder and much darker.
    pub fn burning(mut self, kelvin: f32, strength: f32) -> Self {
        self.glow = (0..RAMP)
            .map(|i| {
                let heat = i as f32 / (RAMP - 1) as f32;
                let color = crate::trace::blackbody((kelvin * heat).max(100.0));
                Rgb(color * strength * heat.powi(4))
            })
            .collect();
        self
    }

    /// The number of cells along each side for about `cells` along the longest one.
    fn size(min: Vec3, max: Vec3, cells: usize) -> [usize; 3] {
        let side = (max - min).abs();
        let step = side.max_element().max(1e-9) / cells.max(8) as f32;
        (side / step)
            .ceil()
            .as_uvec3()
            .max(glam::UVec3::splat(8))
            .to_array()
            .map(|n| n as usize)
    }

    /// A cumulus cloud that fills a box. `cells` is the number of cells along the longest side,
    /// 128 to 256 for a picture. Another `seed` makes another cloud. It is as thick as a real one
    /// of that shape would look, whatever its size.
    pub fn cloud(min: Vec3, max: Vec3, cells: usize, seed: u32) -> Self {
        let shift = vec3(seed as f32 * 17.31, seed as f32 * 5.7, seed as f32 * 11.9);
        let (middle, half) = ((min + max) * 0.5, (max - min) * 0.5);
        let round = half.max_element();
        let thick = 60.0 / round;
        let cloud = Self::new(Self::size(min, max, cells), min, max, |p| {
            // -1 to 1 in the box. The bottom is flat.
            let q = (p - middle) / half;
            let up = (q.y + 0.75) / 1.55;
            let away = q.x.hypot(q.z).hypot(((up - 0.25) * 1.25).max(0.0));
            let p = (p - middle) / round * 2.2 + shift;
            // Round heaps of all sizes, like cauliflower.
            let mut heaps = 0.0;
            for (size, weight) in [(1.0, 0.55), (2.3, 0.3), (5.1, 0.15)] {
                let bent = p * size + 0.25 * noise::noise(p * size * 1.7);
                heaps += (1.0 - noise::cells(bent).distance) * weight;
            }
            let wisps = noise::fbm(p * 6.0, 4) * 0.12;
            let body = 0.72 - away + (heaps - 0.45) * 0.9 + wisps;
            let base = (up * 12.0 + wisps * 4.0).clamp(0.0, 1.0);
            // Nothing at the sides of the box, where the cloud would be cut.
            let side = ((1.0 - q.abs().max_element()) * 6.0).clamp(0.0, 1.0);
            (body * 7.0).clamp(0.0, 1.0) * base * side * side * thick
        });
        cloud.forward(0.6)
    }

    /// Smoke that rises from the middle of the bottom of a box, at `time` in seconds. Make it
    /// again for each frame. It takes about 3 seconds to the top.
    pub fn plume(min: Vec3, max: Vec3, cells: usize, time: f32) -> Self {
        let side = max - min;
        let wide = side.x.min(side.z) * 0.5;
        let middle = (min + max) * 0.5;
        Self::new(Self::size(min, max, cells), min, max, |p| {
            let up = (p.y - min.y) / side.y;
            let q = vec3(p.x - middle.x, p.y - min.y, p.z - middle.z) / wide;
            // The whirls rise with the smoke, and grow on their way.
            let rise = vec3(0.0, time * side.y / wide / 3.0, 0.0);
            let slow = (q - rise) * 0.7;
            let sway =
                vec3(noise::fbm(slow, 3), 0.0, noise::fbm(slow + 31.7, 3)) * (0.9 * up.sqrt());
            let away = (q + sway).with_y(0.0).length();
            let reach = 0.12 + 0.55 * up.powf(0.8);
            let whirls = noise::fbm((q - rise) * 2.4 + sway, 5);
            let body = 1.0 - away / reach + 0.9 * whirls;
            let side = ((1.0 - q.with_y(0.0).abs().max_element()) * 6.0).clamp(0.0, 1.0);
            let fade = ((1.0 - up) * 3.0).min(1.0) * (up * 30.0).min(1.0) * side;
            body.clamp(0.0, 1.0) * fade * 0.55 / (wide * reach)
        })
    }

    /// A camp fire on the middle of the bottom of a box, at `time` in seconds, with thin dark
    /// smoke. Make it again for each frame. It lights what is near it.
    pub fn fire(min: Vec3, max: Vec3, cells: usize, time: f32) -> Self {
        let side = max - min;
        let wide = side.x.min(side.z) * 0.5;
        let middle = (min + max) * 0.5;
        let fire = Self::with_heat(Self::size(min, max, cells), min, max, |p| {
            let up = (p.y - min.y) / side.y;
            let q = vec3(p.x - middle.x, p.y - min.y, p.z - middle.z) / wide;
            // Flames are long and thin and rise fast.
            let rise = vec3(0.0, time * side.y / wide * 1.1, 0.0);
            let long = (q - rise) * vec3(1.5, 0.6, 1.5);
            let sway = vec3(noise::fbm(long, 3), 0.0, noise::fbm(long + 19.1, 3)) * (1.1 * up);
            let away = (q + sway).with_y(0.0).length();
            let tongues = noise::fbm((q - rise) * vec3(3.0, 1.1, 3.0) + sway, 4);
            // Wide near the ground, and a tip at the top.
            let reach = 0.62 * (1.0 - up).powf(0.8) * (up * 14.0 + 0.35).min(1.0);
            let body = reach - away + 0.42 * tongues * (0.35 + up);
            let heat = (body * 3.4).clamp(0.0, 1.0) * ((1.0 - up) * 4.0).min(1.0);
            let side =
                ((1.0 - up).min(1.0 - q.with_y(0.0).abs().max_element()) * 3.0).clamp(0.0, 1.0);
            let smoke = (0.4 + 0.5 * up - away * 1.7 + 1.3 * tongues).clamp(0.0, 1.0) * up * side;
            (smoke * 0.25 / wide + heat * 0.4 / wide, heat)
        });
        fire.color(0x302824).burning(1900.0, 5.0 / wide)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_keep_their_numbers_and_blocks_their_largest() {
        let f = |p: Vec3| p.x + 2.0 * p.y + 4.0 * p.z;
        let smoke = Smoke::with_heat([20, 9, 33], Vec3::ZERO, vec3(2.0, 0.9, 3.3), |p| {
            (f(p), p.x * 0.5)
        });
        let grid = &smoke.grid;
        for i in 0..2000 {
            let part = |k: u32| crate::trace::hash(i * 3 + k) as f32 / u32::MAX as f32;
            let p = vec3(part(0) * 20.0, part(1) * 9.0, part(2) * 33.0);
            let inside = p.clamp(Vec3::splat(0.5), vec3(19.5, 8.5, 32.5)) * 0.1;
            let found = grid.sample(p);
            assert!((found.x - f(inside)).abs() < 0.02, "{p}: {found}");
            assert!((found.y - inside.x * 0.5).abs() < 0.002, "{p}: {found}");
            let b = (p / BLOCK as f32).as_uvec3();
            let most = grid.most
                [((b.z * grid.blocks[1] as u32 + b.y) * grid.blocks[0] as u32 + b.x) as usize];
            assert!(found.cmple(most + 1e-4).all(), "{p}: {found} {most}");
        }
        // The middle of the first cell.
        let p = smoke
            .transform
            .inverse()
            .transform_point3(Vec3::splat(0.05));
        assert!((p * vec3(20.0, 9.0, 33.0) - 0.5).length() < 1e-5);
    }

    #[test]
    fn ready_made_smoke_stays_in_its_box() {
        let (min, max) = (vec3(-1.0, 0.0, -1.0), vec3(1.0, 2.5, 1.0));
        type Maker = fn(Vec3, Vec3, usize, f32) -> Smoke;
        let makers: [Maker; 3] = [
            |a, b, n, t| Smoke::cloud(a, b, n, t as u32),
            Smoke::plume,
            Smoke::fire,
        ];
        for (k, make) in makers.into_iter().enumerate() {
            for time in [0.0, 1.3] {
                let grid = make(min, max, 48, time).grid;
                let [w, h, d] = grid.size;
                let most = grid.most.iter().fold(0.0, |a: f32, b| a.max(b.x));
                let mut full = 0;
                for (i, cell) in grid.cells.iter().enumerate() {
                    let (x, y, z) = (i % w, i / w % h, i / w / h);
                    let density = cell[0].to_f32();
                    full += usize::from(density > 0.05);
                    let is_side = x == 0 || z == 0 || x == w - 1 || z == d - 1 || y == h - 1;
                    assert!(
                        !is_side || density < 0.05 * most,
                        "{k} at {time}: {x} {y} {z} {density}"
                    );
                }
                let part = full as f32 / grid.cells.len() as f32;
                assert!((0.03..0.8).contains(&part), "{k} at {time}: {part}");
            }
        }
    }
}
