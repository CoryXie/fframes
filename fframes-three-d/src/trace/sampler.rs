//! Random numbers and the mappings from the unit square.

#[cfg(test)]
use std::f32::consts::PI;
use std::f32::consts::TAU;

use glam::{Vec2, Vec3, vec3};

use super::smoke::Dice;

/// The numbers of one light path: points of the Sobol sequence with Owen scrambling (Burley
/// 2020, Ahmed 2024).
///
/// The samples of a pixel spread evenly over each decision of the path, so the grain fades
/// faster than with random numbers. Each pixel and each decision has its own scrambling.
/// Sample counts that are powers of two are the most even.
pub(crate) struct Rng {
    pixel: u32,
    sample: u32,
    /// Counts the decisions of the path.
    dimension: u32,
}

pub(crate) fn hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Flips each bit depending on the bits below it. On reversed bits this is an Owen scramble.
fn scramble(mut x: u32, seed: u32) -> u32 {
    x ^= x.wrapping_mul(0x3d20_adea);
    x = x.wrapping_add(seed);
    x = x.wrapping_mul((seed >> 16) | 1);
    x ^= x.wrapping_mul(0x0552_6c56);
    x ^ x.wrapping_mul(0x53a2_2864)
}

/// The second dimension of the Sobol sequence with its bits reversed. The first one with its
/// bits reversed is the index itself.
fn sobol(mut x: u32) -> u32 {
    x ^= x >> 16;
    x ^= (x >> 8) & 0x00ff_00ff;
    x ^= (x >> 4) & 0x0f0f_0f0f;
    x ^= (x >> 2) & 0x3333_3333;
    x ^ ((x >> 1) & 0x5555_5555)
}

/// Plain random numbers. A long walk leaves nothing of an even spread of samples, and these
/// are faster.
pub(crate) struct Quick(u32);

impl Quick {
    pub fn next2(&mut self) -> Vec2 {
        let a = hash(self.0);
        self.0 = hash(a.wrapping_add(1));
        Vec2::new((a >> 8) as f32, (self.0 >> 8) as f32) / 16_777_216.0
    }
}

impl Rng {
    /// The dice for smoke of this sample.
    pub fn dice(&self) -> Dice {
        Dice::new(self.pixel, self.sample)
    }

    pub fn quick(&self) -> Quick {
        Quick(hash(hash(self.pixel ^ self.dimension) ^ self.sample))
    }

    pub fn new(pixel: u32, sample: u32, seed: u32) -> Self {
        Self {
            pixel: hash(pixel ^ hash(seed)),
            sample,
            dimension: 0,
        }
    }

    /// Starts the decisions of a bounce. The samples of a pixel then use the same dimensions
    /// for it, also when they took different ways before.
    pub fn bounce(&mut self, bounce: u32) {
        self.dimension = (bounce + 1) << 16;
    }

    /// Uniform in `0..1`, never 1.
    pub fn next(&mut self) -> f32 {
        self.next2().x
    }

    pub fn next2(&mut self) -> Vec2 {
        let seed = hash(self.pixel ^ self.dimension);
        self.dimension += 1;
        let index = scramble(self.sample.reverse_bits(), seed).reverse_bits();
        let x = scramble(index, hash(seed ^ 1)).reverse_bits();
        let y = scramble(sobol(index), hash(seed ^ 2)).reverse_bits();
        Vec2::new((x >> 8) as f32, (y >> 8) as f32) / 16_777_216.0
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

/// A direction around +Z, uniform in the cone with the height `height`: 1 minus the cosine of
/// its angle, which stays exact for narrow cones.
pub(crate) fn cone(u: Vec2, height: f32) -> Vec3 {
    let z = u.x * height;
    let sin = (z * (2.0 - z)).max(0.0).sqrt();
    let (s, c) = (TAU * u.y).sin_cos();
    vec3(sin * c, sin * s, 1.0 - z)
}

/// A point on the unit sphere.
pub(crate) fn sphere(u: Vec2) -> Vec3 {
    cone(u, 2.0)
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
        for i in 0..1000 {
            let mut rng = Rng::new(1, i, 3);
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
    fn samples_fill_every_cell_of_every_grid_once() {
        for (pixel, bounce) in [(0, 0), (12345, 3)] {
            let points: Vec<Vec2> = (0..256)
                .map(|sample| {
                    let mut rng = Rng::new(pixel, sample, 9);
                    rng.bounce(bounce);
                    rng.next2()
                })
                .collect();
            for shift in 0..=8 {
                let (w, h) = (1usize << shift, 256usize >> shift);
                let mut cells = vec![0; 256];
                for p in &points {
                    cells[(p.y * h as f32) as usize * w + (p.x * w as f32) as usize] += 1;
                }
                assert!(cells.iter().all(|&n| n == 1), "{w} x {h}");
            }
        }
    }

    #[test]
    fn decisions_and_pixels_are_independent() {
        // The mean of a product is the product of the means only without a correlation.
        let mean = |f: &dyn Fn(u32) -> f32| (0..4096).map(f).sum::<f32>() / 4096.0;
        let across = mean(&|i| Rng::new(i, 0, 0).next() * Rng::new(i + 1, 0, 0).next());
        let along = mean(&|i| {
            let mut rng = Rng::new(5, i, 0);
            rng.next() * rng.next()
        });
        assert!((across - 0.25).abs() < 0.02, "{across}");
        assert!((along - 0.25).abs() < 0.01, "{along}");
    }

    #[test]
    fn indices_are_picked_by_weight() {
        let d = Distribution::new([1.0, 0.0, 3.0]);
        let mut counts = [0; 3];
        for i in 0..40_000 {
            let mut rng = Rng::new(0, i, 0);
            counts[d.sample(rng.next()).0] += 1;
        }
        assert_eq!(counts[1], 0);
        assert!((counts[0] as f32 / 40_000.0 - 0.25).abs() < 0.01);
        assert_eq!(d.probability(2), 0.75);
        assert!(Distribution::new([0.0, 0.0]).is_empty());
    }

    #[test]
    fn cone_samples_stay_in_the_cone() {
        assert!((0..1000).all(|i| cone(Rng::new(7, i, 0).next2(), 0.1).z >= 0.899));
    }
}
