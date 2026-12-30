//! Patterns in space: noise that looks like clouds, cells, wood and marble. Each is a function
//! of a place, so a pattern goes through an object as through a real block of wood. Put one on
//! the surface of a mesh with [`Texture::bake`](crate::Texture::bake), or into its shape with
//! [`Geometry::displace`](crate::Geometry::displace).
//!
//! ```rust
//! use fframes::three_d::*;
//!
//! let bowl = Geometry::sphere(0.5, 64, 32);
//! // Rings of the tree that are 4 cm wide.
//! let look = Texture::bake(&bowl, 1024, |p, _| noise::wood(p * 25.0));
//! let shine = Texture::bake_values(&bowl, 512, |p, _| 0.6 + 0.4 * noise::fbm(p * 40.0, 4));
//! let wood = Material::standard(Rgb::WHITE)
//!     .roughness(0.6)
//!     .map(look)
//!     .value_map(MaterialValue::Roughness, shine);
//! ```

use glam::{IVec3, Vec3, ivec3, vec3};

use crate::Rgb;
use crate::trace::hash;

fn hash_cell(cell: IVec3, seed: u32) -> u32 {
    hash(cell.x as u32 ^ hash(cell.y as u32 ^ hash(cell.z as u32 ^ seed)))
}

/// Smooth random hills and valleys about 1 wide, from -1 to 1 with the mean 0 (Perlin 2002).
pub fn noise(p: Vec3) -> f32 {
    let low = p.floor();
    let f = p - low;
    let cell = low.as_ivec3();
    let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let slope = |corner: IVec3| {
        // One of the twelve directions to the edges of a cube.
        let h = hash_cell(cell.wrapping_add(corner), 0) % 12;
        let sign = |bit: u32| if h & bit == 0 { 1.0 } else { -1.0 };
        let (a, b) = (sign(1), sign(2));
        let edge = match h / 4 {
            0 => vec3(a, b, 0.0),
            1 => vec3(a, 0.0, b),
            _ => vec3(0.0, a, b),
        };
        edge.dot(f - corner.as_vec3())
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: i32, z: i32| mix(slope(ivec3(0, y, z)), slope(ivec3(1, y, z)), s.x);
    let plane = |z: i32| mix(row(0, z), row(1, z), s.y);
    mix(plane(0), plane(1), s.z).clamp(-1.0, 1.0)
}

/// Noise on noise, each layer half as wide and half as strong as the one before: clouds, dirt,
/// rock. From -1 to 1. 4 to 8 `octaves` are usual.
pub fn fbm(p: Vec3, octaves: u32) -> f32 {
    let (mut sum, mut most, mut weight, mut p) = (0.0, 0.0, 1.0, p);
    for _ in 0..octaves.clamp(1, 16) {
        sum += noise(p) * weight;
        most += weight;
        weight *= 0.5;
        // Not quite twice, so that the zeros of the layers do not meet.
        p = p * 2.03 + vec3(17.3, 5.1, 9.7);
    }
    sum / most
}

/// Sharp crests as in mountains and veins, from 0 to 1.
pub fn ridges(p: Vec3, octaves: u32) -> f32 {
    let (mut sum, mut most, mut weight, mut p) = (0.0, 0.0, 1.0, p);
    for _ in 0..octaves.clamp(1, 16) {
        sum += (1.0 - noise(p).abs()).powi(2) * weight;
        most += weight;
        weight *= 0.5;
        p = p * 2.03 + vec3(17.3, 5.1, 9.7);
    }
    sum / most
}

/// The heights of skin, from 0 in a pore to 1: pores about 1 wide, and fine lines between them.
/// Skin of a face has about 5 of them for each centimeter, so give it places in units of 2 mm.
pub fn pores(p: Vec3) -> f32 {
    let bent = p + 0.3 * noise(p * 0.7);
    let cell = cells(bent);
    // Not every cell has a pore, and they differ in size.
    let size = 0.18 + 0.22 * cell.id;
    let pit = (1.0 - (cell.distance / size).powi(2)).max(0.0).powi(2);
    let line = (1.0 - cell.border / 0.12).max(0.0);
    (0.85 + 0.15 * fbm(p * 1.7, 3) - 0.75 * pit - 0.3 * line).clamp(0.0, 1.0)
}

/// A place among cells, as in stones, scales, foam and cracked mud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// The distance to the middle of the cell. Cells are about 1 wide.
    pub distance: f32,
    /// How far the next cell is. 0 is on the border.
    pub border: f32,
    /// A random number from 0 to 1 for each cell, for its color.
    pub id: f32,
}

/// The cell around `p` (Worley 1996).
pub fn cells(p: Vec3) -> Cell {
    let base = p.floor().as_ivec3();
    let (mut first, mut second) = ((f32::INFINITY, 0), f32::INFINITY);
    for i in 0..27 {
        let cell = base.wrapping_add(ivec3(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1));
        let id = hash_cell(cell, 1);
        let part = |shift: u32| ((id >> shift) & 1023) as f32 / 1024.0;
        let middle = cell.as_vec3() + vec3(part(0), part(10), part(20));
        let distance = p.distance(middle);
        if distance < first.0 {
            second = first.0;
            first = (distance, id);
        } else if distance < second {
            second = distance;
        }
    }
    Cell {
        distance: first.0,
        border: second - first.0,
        id: hash(first.1) as f32 / u32::MAX as f32,
    }
}

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    Rgb(a.0.lerp(b.0, t.clamp(0.0, 1.0)))
}

/// Oak whose trunk goes along Y, with a ring for each unit.
pub fn wood(p: Vec3) -> Rgb {
    // Rings that are not quite round, and fibers along the trunk.
    let bent = p + vec3(fbm(p * 0.3, 3), 0.0, fbm(p * 0.3 + 31.7, 3)) * 1.2;
    let rings = (bent.x * bent.x + bent.z * bent.z).sqrt() + 0.25 * noise(p * vec3(0.8, 0.1, 0.8));
    let ring = rings.fract();
    // Light wood of spring turns dark to the end of the year.
    let dark = ring.powi(3) * (1.0 - ((ring - 0.92) / 0.08).clamp(0.0, 1.0));
    let fibers = fbm(p * vec3(14.0, 0.5, 14.0), 3);
    mix(
        Rgb::linear(0.50, 0.29, 0.13),
        Rgb::linear(0.21, 0.095, 0.035),
        0.15 + 0.7 * dark + 0.35 * fibers,
    )
}

/// White marble with gray veins, about one for each unit.
pub fn marble(p: Vec3) -> Rgb {
    let bent = p + vec3(fbm(p, 5), fbm(p + 13.1, 5), fbm(p + 47.9, 5)) * 1.4;
    let vein = (1.0 - noise(bent * 0.8).abs()).powi(14);
    let thin = (1.0 - noise(bent * 2.1 + 5.0).abs()).powi(18);
    let cloud = 0.5 + 0.5 * fbm(p * 0.7, 4);
    mix(
        mix(
            Rgb::linear(0.86, 0.85, 0.83),
            Rgb::linear(0.68, 0.68, 0.69),
            cloud,
        ),
        Rgb::linear(0.13, 0.14, 0.17),
        0.75 * vein + 0.35 * thin,
    )
}

/// Polished granite with grains about 1 wide.
pub fn granite(p: Vec3) -> Rgb {
    let grain = cells(p + 0.35 * noise(p * 2.0));
    let shade = 0.85 + 0.3 * fbm(p * 5.0, 3);
    let color = match grain.id {
        x if x < 0.22 => Rgb::linear(0.03, 0.03, 0.035),
        x if x < 0.55 => Rgb::linear(0.42, 0.40, 0.38),
        x if x < 0.8 => Rgb::linear(0.62, 0.60, 0.57),
        _ => Rgb::linear(0.40, 0.27, 0.22),
    };
    color * shade
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places() -> impl Iterator<Item = Vec3> {
        (0..40_000).map(|i| {
            let part = |k: u32| hash(i * 3 + k) as f32 / u32::MAX as f32 * 200.0 - 100.0;
            vec3(part(0), part(1), part(2))
        })
    }

    #[test]
    fn noise_is_smooth_and_even() {
        let (mut sum, mut square, mut most) = (0.0, 0.0, 0f32);
        for p in places() {
            let n = noise(p);
            sum += n;
            square += n * n;
            most = most.max(n.abs());
            // No steps, also not between the cells.
            assert!((noise(p + 1e-3) - n).abs() < 0.01, "{p}");
        }
        let count = 40_000.0;
        assert!((sum / count).abs() < 0.01);
        assert!(
            (0.03..0.15).contains(&(square / count)),
            "{}",
            square / count
        );
        assert!(most > 0.7 && most <= 1.0, "{most}");
        // It is 0 at each corner of the grid, on both sides of 0.
        assert_eq!(noise(vec3(-3.0, 2.0, 7.0)), 0.0);
    }

    #[test]
    fn cells_have_borders_and_middles() {
        let mut seen = [0; 4];
        for p in places() {
            let cell = cells(p);
            assert!(cell.distance >= 0.0 && cell.border >= 0.0 && cell.distance < 1.8);
            seen[(cell.id * 3.999) as usize] += 1;
        }
        assert!(seen.iter().all(|n| (8_000..12_000).contains(n)), "{seen:?}");
    }

    #[test]
    fn patterns_are_colors_of_real_things() {
        let patterns: [fn(Vec3) -> Rgb; 3] = [wood, marble, granite];
        for (pattern, range) in patterns.into_iter().zip([0.1..0.4, 0.5..0.9, 0.2..0.6]) {
            let mut sum = Vec3::ZERO;
            for p in places() {
                let c = pattern(p).0;
                assert!(c.min_element() >= 0.0 && c.max_element() <= 1.0, "{c}");
                sum += c;
            }
            let mean = sum.element_sum() / 120_000.0;
            assert!(range.contains(&mean), "{mean}");
        }
    }
}
