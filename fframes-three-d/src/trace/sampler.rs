//! Random numbers and the mappings from the unit square.

#[cfg(test)]
use std::f32::consts::PI;
use std::f32::consts::TAU;

use glam::{Vec2, Vec3, vec3};

/// The PCG random number generator. Each pixel sample has its own stream, so a picture does
/// not depend on the order in which threads render it.
pub(crate) struct Rng(u32);

fn hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

impl Rng {
    pub fn new(pixel: u32, sample: u32, seed: u32) -> Self {
        Self(hash(pixel ^ hash(sample ^ hash(seed))))
    }

    /// Uniform in `0..1`, never 1.
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        let word = (word >> 22) ^ word;
        (word >> 8) as f32 / 16_777_216.0
    }

    pub fn next2(&mut self) -> Vec2 {
        Vec2::new(self.next(), self.next())
    }
}

/// Two unit vectors that form a right handed basis with the unit vector `n` (Duff 2017).
pub(crate) fn basis(n: Vec3) -> (Vec3, Vec3) {
    let sign = 1f32.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    (
        vec3(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
        vec3(b, sign + n.y * n.y * a, -n.y),
    )
}

/// A direction around +Z with the density `cos / π`.
pub(crate) fn cosine_hemisphere(u: Vec2) -> Vec3 {
    let r = u.x.sqrt();
    let (sin, cos) = (TAU * u.y).sin_cos();
    vec3(r * cos, r * sin, (1.0 - u.x).max(0.0).sqrt())
}

/// A direction around +Z, uniform in the cone with the cosine `cos_max`.
pub(crate) fn cone(u: Vec2, cos_max: f32) -> Vec3 {
    let cos = 1.0 - u.x * (1.0 - cos_max);
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let (s, c) = (TAU * u.y).sin_cos();
    vec3(sin * c, sin * s, cos)
}

/// A point on the unit sphere.
pub(crate) fn sphere(u: Vec2) -> Vec3 {
    cone(u, -1.0)
}

/// The barycentric weights of the second and third corner, uniform on the triangle.
pub(crate) fn triangle(u: Vec2) -> Vec2 {
    let r = u.x.sqrt();
    Vec2::new(r * (1.0 - u.y), r * u.y)
}

/// The weight of a sample with the density `a` when `b` is the density of the other
/// strategy (power heuristic).
pub(crate) fn mis(a: f32, b: f32) -> f32 {
    if !a.is_finite() {
        return 1.0;
    }
    let (a, b) = (a * a, b * b);
    if a + b > 0.0 { a / (a + b) } else { 0.0 }
}

#[cfg(test)]
pub(crate) const UNIFORM_SPHERE: f32 = 1.0 / (4.0 * PI);

/// Picks an index with a probability in proportion to its weight.
#[derive(Default)]
pub(crate) struct Distribution {
    /// The sums of the weights up to and with each index, divided by the total.
    cumulative: Vec<f32>,
    /// The probabilities. The differences of `cumulative` are too rough for many weights.
    probabilities: Vec<f32>,
    /// The sum of the weights.
    pub total: f32,
}

impl Distribution {
    pub fn new(weights: impl IntoIterator<Item = f32>) -> Self {
        let weights: Vec<f32> = weights.into_iter().map(|w| w.max(0.0)).collect();
        let total: f64 = weights.iter().map(|w| f64::from(*w)).sum();
        if total <= 0.0 || !total.is_finite() {
            return Self::default();
        }
        let mut sum = 0f64;
        Self {
            cumulative: weights
                .iter()
                .map(|w| {
                    sum += f64::from(*w);
                    (sum / total) as f32
                })
                .collect(),
            probabilities: weights
                .iter()
                .map(|w| (f64::from(*w) / total) as f32)
                .collect(),
            total: total as f32,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cumulative.is_empty()
    }

    /// The probability and the running sum of each index, zeros when all weights are 0.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn table(&self, len: usize) -> Vec<Vec2> {
        let at = |v: &[f32], i: usize| v.get(i).copied().unwrap_or(0.0);
        (0..len)
            .map(|i| Vec2::new(at(&self.probabilities, i), at(&self.cumulative, i)))
            .collect()
    }

    /// The probability of `index`.
    pub fn probability(&self, index: usize) -> f32 {
        self.probabilities[index]
    }

    /// The index for `u` in `0..1`, its probability, and where `u` lies inside its part.
    pub fn sample(&self, u: f32) -> (usize, f32, f32) {
        let mut index = self
            .cumulative
            .partition_point(|&c| c <= u)
            .min(self.cumulative.len() - 1);
        // Rounding can lead past the last weight above 0.
        while index > 0 && self.probabilities[index] <= 0.0 {
            index -= 1;
        }
        let below = index.checked_sub(1).map_or(0.0, |i| self.cumulative[i]);
        let part = (self.cumulative[index] - below).max(1e-20);
        let inside = ((u - below) / part).clamp(0.0, 0.999_999);
        (index, self.probabilities[index], inside)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_basis_is_orthonormal_everywhere() {
        let mut rng = Rng::new(1, 2, 3);
        for i in 0..1000 {
            let n = match i {
                0 => Vec3::NEG_Z,
                1 => Vec3::Z,
                _ => sphere(rng.next2()),
            };
            let (t, b) = basis(n);
            assert!((t.length() - 1.0).abs() < 1e-3 && (b.length() - 1.0).abs() < 1e-3);
            assert!(t.dot(n).abs() < 1e-3 && t.dot(b).abs() < 1e-3);
            assert!(t.cross(b).dot(n) > 0.99);
        }
    }

    #[test]
    fn indices_are_picked_by_weight() {
        let d = Distribution::new([1.0, 0.0, 3.0]);
        let mut rng = Rng::new(0, 0, 0);
        let mut counts = [0; 3];
        for _ in 0..40_000 {
            counts[d.sample(rng.next()).0] += 1;
        }
        assert_eq!(counts[1], 0);
        assert!((counts[0] as f32 / 40_000.0 - 0.25).abs() < 0.01);
        assert_eq!(d.probability(2), 0.75);
        assert!(Distribution::new([0.0, 0.0]).is_empty());
    }

    #[test]
    fn cone_samples_stay_in_the_cone() {
        let mut rng = Rng::new(7, 0, 0);
        assert!((0..1000).all(|_| cone(rng.next2(), 0.9).z >= 0.899));
    }
}
