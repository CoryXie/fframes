//! Light on a hair (Marschner 2003, Chiang 2016): some is reflected, some goes through, and some
//! comes back out with the color of the hair.

use std::f32::consts::{LN_2, PI, TAU};

use glam::{Vec2, Vec3};

use super::bsdf::fresnel;

/// The scales of a hair tilt by two degrees toward its root.
const TILT: f32 = 0.034_906_585;
const IOR: f32 = 1.55;

/// A hair where a path meets it.
pub(crate) struct Hair {
    /// Along the hair, toward the viewer, and across.
    along: Vec3,
    toward: Vec3,
    across: Vec3,
    sin_out: f32,
    cos_out: f32,
    /// How rough each way through the hair is along it, and all of them around it.
    along_variance: [f32; 4],
    around: f32,
    /// The light of each way: reflected, through, back out after one reflection, and the rest.
    light: [Vec3; 4],
    chance: [f32; 4],
    /// The angles at which light goes in, outside and inside.
    outside: f32,
    inside: f32,
}

/// The spread along the hair for a roughness `0..1`.
fn variance(roughness: f32) -> f32 {
    let r = roughness.clamp(0.05, 1.0);
    (0.726 * r + 0.812 * r * r + 3.7 * r.powi(20)).powi(2)
}

/// The spread around the hair for a roughness `0..1`.
fn spread(roughness: f32) -> f32 {
    let r = roughness.clamp(0.05, 1.0);
    (PI / 8.0).sqrt() * (0.265 * r + 1.194 * r * r + 5.372 * r.powi(22))
}

/// What a hair has to take away inside so that much hair together has the color `color`.
pub(crate) fn absorption(color: Vec3, roughness: f32) -> Vec3 {
    let r = roughness.clamp(0.05, 1.0);
    let d = 5.969 + r * (-0.215 + r * (2.532 + r * (-10.73 + r * (5.574 + r * 0.245))));
    let part = color.clamp(Vec3::splat(1e-3), Vec3::ONE).map(f32::ln) / d;
    part * part
}

fn bessel(x: f32) -> f32 {
    let q = x * x * 0.25;
    let (mut sum, mut term) = (1.0, 1.0);
    for i in 1..12 {
        term *= q / (i * i) as f32;
        sum += term;
    }
    sum
}

fn log_bessel(x: f32) -> f32 {
    if x > 12.0 {
        x + 0.5 * (1.0 / (8.0 * x) - TAU.ln() - x.ln())
    } else {
        bessel(x).ln()
    }
}

/// The spread along the hair, over the solid angle and without the part around it.
fn longitudinal(sin_in: f32, cos_in: f32, (sin_out, cos_out): (f32, f32), v: f32) -> f32 {
    let (a, b) = (cos_in * cos_out / v, sin_in * sin_out / v);
    if v <= 0.1 {
        (log_bessel(a) - b - 1.0 / v + LN_2 + (0.5 / v).ln()).exp()
    } else {
        (-b).exp() * bessel(a) / ((1.0 / v).sinh() * 2.0 * v)
    }
}

fn sum_up_to(x: f32, s: f32) -> f32 {
    1.0 / (1.0 + (-x / s).exp())
}

fn logistic(x: f32, s: f32) -> f32 {
    let e = (-x.abs() / s).exp();
    e / (s * (1.0 + e) * (1.0 + e)) / (1.0 - 2.0 * sum_up_to(-PI, s))
}

fn wrap(angle: f32) -> f32 {
    angle - TAU * ((angle + PI) / TAU).floor()
}

impl Hair {
    /// `h` is where the path meets the hair, from one side `-1` to the other `1`.
    pub fn new(along: Vec3, wo: Vec3, h: f32, color: Vec3, roughness: f32) -> Self {
        let sin_out = wo.dot(along).clamp(-1.0, 1.0);
        let cos_out = (1.0 - sin_out * sin_out).max(0.0).sqrt();
        let toward = (wo - along * sin_out).normalize_or(along.any_orthonormal_vector());
        let h = h.clamp(-0.9999, 0.9999);
        let v = variance(roughness);
        // The path inside is flatter, and nearer to the middle.
        let cos_t = (1.0 - (sin_out / IOR).powi(2)).max(0.0).sqrt();
        let h_t = h * cos_out / (IOR * IOR - sin_out * sin_out).sqrt();
        let through = 2.0 * (1.0 - h_t * h_t).max(0.0).sqrt() / cos_t;
        let left = (-absorption(color, roughness) * through).exp();
        let f = fresnel(cos_out * (1.0 - h * h).sqrt(), IOR);
        let once = left * ((1.0 - f) * (1.0 - f));
        let back = once * left * f;
        let rest = back * left * f / (Vec3::ONE - left * f).max(Vec3::splat(1e-6));
        let light = [Vec3::splat(f), once, back, rest];
        let sums = light.map(Vec3::element_sum);
        let all = sums.iter().sum::<f32>().max(1e-9);
        Self {
            along,
            toward,
            across: along.cross(toward),
            sin_out,
            cos_out,
            along_variance: [v, 0.25 * v, 4.0 * v, 4.0 * v],
            around: spread(roughness),
            light,
            chance: sums.map(|s| s / all),
            outside: h.asin(),
            inside: h_t.asin(),
        }
    }

    /// The angle of the viewer for the way `p`, with the tilt of the scales.
    fn tilted(&self, p: usize) -> (f32, f32) {
        let turn = [2.0 * TILT, -TILT, -4.0 * TILT, 0.0][p];
        let (sin, cos) = turn.sin_cos();
        (
            self.sin_out * cos + self.cos_out * sin,
            (self.cos_out * cos - self.sin_out * sin).abs(),
        )
    }

    /// Where light that comes on the way `p` leaves, as an angle around the hair.
    fn turned(&self, p: usize) -> f32 {
        let p = p as f32;
        2.0 * p * self.inside - 2.0 * self.outside + p * PI
    }

    /// `f · cos` for a direction, and the density of [`Hair::sample`].
    pub fn eval(&self, wi: Vec3) -> (Vec3, f32) {
        let sin_in = wi.dot(self.along).clamp(-1.0, 1.0);
        let cos_in = (1.0 - sin_in * sin_in).max(0.0).sqrt();
        let angle = wi.dot(self.across).atan2(wi.dot(self.toward));
        let (mut f, mut density) = (Vec3::ZERO, 0.0);
        for p in 0..4 {
            let m = longitudinal(sin_in, cos_in, self.tilted(p), self.along_variance[p]);
            let n = if p < 3 {
                logistic(wrap(angle - self.turned(p)), self.around)
            } else {
                1.0 / TAU
            };
            f += self.light[p] * (m * n);
            density += self.chance[p] * (m * n);
        }
        (f, density)
    }

    /// A direction in which light comes to the hair.
    pub fn sample(&self, which: f32, u: Vec2, around: f32) -> Vec3 {
        let mut p = 0;
        let mut rest = which;
        while p < 3 && rest >= self.chance[p] {
            rest -= self.chance[p];
            p += 1;
        }
        let v = self.along_variance[p];
        let (sin_out, cos_out) = self.tilted(p);
        let x = u.x.max(1e-5);
        let cos = (1.0 + v * (x + (1.0 - x) * (-2.0 / v).exp()).ln()).clamp(-1.0, 1.0);
        let sin = (1.0 - cos * cos).max(0.0).sqrt();
        let sin_in = (-cos * sin_out + sin * (TAU * u.y).cos() * cos_out).clamp(-1.0, 1.0);
        let cos_in = (1.0 - sin_in * sin_in).max(0.0).sqrt();
        let angle = if p < 3 {
            let low = sum_up_to(-PI, self.around);
            let t = around * (1.0 - 2.0 * low) + low;
            self.turned(p) + (-self.around * (1.0 / t - 1.0).ln()).clamp(-PI, PI)
        } else {
            TAU * around
        };
        self.along * sin_in + (self.toward * angle.cos() + self.across * angle.sin()) * cos_in
    }
}

#[cfg(test)]
mod tests {
    use super::super::sampler::{Rng, sphere};
    use super::*;
    use crate::vec3;

    #[test]
    fn hair_keeps_all_light_and_samples_follow_the_density() {
        for (roughness, h, height) in [(0.2, 0.0, 0.1), (0.3, 0.7, -0.6), (0.7, -0.95, 0.3)] {
            let wo = vec3(height, (1.0f32 - height * height).sqrt(), 0.0);
            let hair = Hair::new(Vec3::X, wo, h, Vec3::ONE, roughness);
            let n = 400_000;
            let (mut light, mut density, mut found) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let mut rng = Rng::new(9, i, 0);
                let (f, p) = hair.eval(sphere(rng.next2()));
                light += f.x * 4.0 * PI / n as f32;
                density += p * 4.0 * PI / n as f32;
                let wi = hair.sample(rng.next(), rng.next2(), rng.next());
                assert!((wi.length() - 1.0).abs() < 1e-3);
                let (f, p) = hair.eval(wi);
                found += f.x / p / n as f32;
            }
            assert!((light - 1.0).abs() < 0.03, "{roughness}: {light}");
            assert!((density - 1.0).abs() < 0.03, "{roughness}: {density}");
            assert!((found - 1.0).abs() < 0.01, "{roughness}: {found}");
        }
    }
}
