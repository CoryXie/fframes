//! How a surface scatters light: diffuse below a GGX specular layer below a clear coat.
//!
//! Directions are in the frame of the shading normal, which is +Z, and point away from the
//! surface. `wo` goes to the viewer, `wi` to the light.

use std::f32::consts::PI;
use std::sync::OnceLock;

use glam::{Vec2, Vec3, vec3};

use super::sampler::{Rng, cosine_hemisphere};

/// The material at one point, after its textures.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bsdf {
    pub base: Vec3,
    pub metalness: f32,
    pub alpha: f32,
    /// The reflectance of the dielectric straight on.
    pub f0: f32,
    pub coat: f32,
    pub coat_alpha: f32,
}

/// A sampled direction with `f · cos / density`.
pub(crate) struct Sample {
    pub wi: Vec3,
    pub weight: Vec3,
    pub density: f32,
}

impl Bsdf {
    pub fn new(
        base: Vec3,
        metalness: f32,
        roughness: f32,
        specular: f32,
        coat: f32,
        coat_roughness: f32,
    ) -> Self {
        let alpha = |roughness: f32| roughness.clamp(0.045, 1.0).powi(2);
        Self {
            base: base.clamp(Vec3::ZERO, Vec3::ONE),
            metalness: metalness.clamp(0.0, 1.0),
            alpha: alpha(roughness),
            f0: 0.04 * specular.clamp(0.0, 1.0),
            coat: coat.clamp(0.0, 1.0),
            coat_alpha: alpha(coat_roughness),
        }
    }

    /// Whether the surface shows a sharp picture of what is around it.
    pub fn is_mirror(&self) -> bool {
        self.metalness > 0.9 && self.alpha < 0.01
    }

    /// `f · cos` for the pair of directions, and the density with which [`Bsdf::sample`]
    /// picks `wi`.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        let h = (wo + wi).normalize_or(Vec3::Z);
        let voh = wo.dot(h).clamp(0.0, 1.0);
        let (p_coat, p_specular) = self.probabilities(wo.z);

        let lobe = Ggx::new(wo, wi, h, self.alpha);
        let albedo = albedo(self.alpha, wo.z);
        // The light that bounces between the facets more than once (Turquin 2019).
        let boost = |f0: Vec3| Vec3::ONE + f0 * (1.0 / (albedo.x + albedo.y) - 1.0);
        let metal = schlick(self.base, voh) * boost(self.base);
        let dielectric = self.dielectric_fresnel(voh) * boost(Vec3::splat(self.f0)).x;
        let specular = Vec3::splat(dielectric).lerp(metal, self.metalness) * lobe.value;
        let below = 1.0 - self.dielectric_albedo(albedo);
        let diffuse = self.base * ((1.0 - self.metalness) * below / PI);

        let mut f = (specular + diffuse) * wi.z;
        let mut density = p_specular * lobe.density + (1.0 - p_coat - p_specular) * wi.z / PI;
        if self.coat > 0.0 {
            let lobe = Ggx::new(wo, wi, h, self.coat_alpha);
            let coat = schlick(Vec3::splat(0.04), voh).x * self.coat;
            f = f * (1.0 - self.coat_albedo(wo.z)) + coat * lobe.value * wi.z;
            density += p_coat * lobe.density;
        }
        (f, density)
    }

    /// A direction for the light, `None` when it goes into the surface.
    pub fn sample(&self, wo: Vec3, rng: &mut Rng) -> Option<Sample> {
        if wo.z <= 0.0 {
            return None;
        }
        let (p_coat, p_specular) = self.probabilities(wo.z);
        let (pick, u) = (rng.next(), rng.next2());
        let wi = if pick < p_coat {
            reflect(wo, visible_normal(wo, self.coat_alpha, u))
        } else if pick < p_coat + p_specular {
            reflect(wo, visible_normal(wo, self.alpha, u))
        } else {
            cosine_hemisphere(u)
        };
        let (f, density) = self.eval(wo, wi);
        (density > 0.0).then(|| Sample {
            wi,
            weight: f / density,
            density,
        })
    }

    /// How often `sample` takes the coat and the specular layer: about their share of the
    /// reflected light.
    fn probabilities(&self, cos: f32) -> (f32, f32) {
        let albedo = albedo(self.alpha, cos);
        let coat = self.coat_albedo(cos);
        let metal = (self.base * albedo.x + albedo.y).element_sum() / 3.0;
        let dielectric = self.dielectric_albedo(albedo);
        let specular = dielectric + (metal - dielectric) * self.metalness;
        let diffuse = self.base.element_sum() / 3.0 * (1.0 - self.metalness) * (1.0 - dielectric);
        let (specular, diffuse) = (specular * (1.0 - coat), diffuse * (1.0 - coat));
        let sum = (coat + specular + diffuse).max(1e-6);
        // A little of each layer always, so that no part of `eval` has a density near 0.
        let share = |x: f32, on: bool| if on { 0.05 + 0.85 * x / sum } else { 0.0 };
        let shares = [
            share(coat, self.coat > 0.0),
            share(specular, self.metalness > 0.0 || self.f0 > 0.0),
            share(diffuse, self.metalness < 1.0),
        ];
        let total = shares.iter().sum::<f32>().max(1e-6);
        (shares[0] / total, shares[1] / total)
    }

    fn dielectric_fresnel(&self, voh: f32) -> f32 {
        // At no specular the layer is gone, also at grazing angles.
        let grazing = (self.f0 * 25.0).min(1.0);
        self.f0 + (grazing - self.f0) * (1.0 - voh).powi(5)
    }

    /// The part of the light that the specular layer of a dielectric reflects.
    fn dielectric_albedo(&self, albedo: Vec2) -> f32 {
        let grazing = (self.f0 * 25.0).min(1.0);
        let single = self.f0 * albedo.x + grazing * albedo.y;
        single * (1.0 + self.f0 * (1.0 / (albedo.x + albedo.y) - 1.0))
    }

    fn coat_albedo(&self, cos: f32) -> f32 {
        let a = albedo(self.coat_alpha, cos);
        (0.04 * a.x + a.y) * self.coat
    }
}

fn schlick(f0: Vec3, voh: f32) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - voh).powi(5)
}

fn reflect(wo: Vec3, h: Vec3) -> Vec3 {
    h * (2.0 * wo.dot(h)) - wo
}

/// The GGX lobe without its Fresnel factor.
struct Ggx {
    /// `D · G2 / (4 · cos · cos)`
    value: f32,
    /// The density of the direction for [`visible_normal`].
    density: f32,
}

impl Ggx {
    fn new(wo: Vec3, wi: Vec3, h: Vec3, alpha: f32) -> Self {
        let a2 = alpha * alpha;
        let d = h.z * h.z * (a2 - 1.0) + 1.0;
        let distribution = a2 / (PI * d * d);
        let root = |cos: f32| (a2 + (1.0 - a2) * cos * cos).sqrt();
        let visibility = 0.5 / (wi.z * root(wo.z) + wo.z * root(wi.z)).max(1e-12);
        Self {
            value: distribution * visibility,
            density: distribution / (2.0 * (wo.z + root(wo.z))),
        }
    }
}

/// A facet normal of the GGX surface that is visible from `wo` (Dupuy and Benyoub 2023).
fn visible_normal(wo: Vec3, alpha: f32, u: Vec2) -> Vec3 {
    let w = vec3(wo.x * alpha, wo.y * alpha, wo.z).normalize();
    let z = (1.0 - u.y) * (1.0 + w.z) - w.z;
    let sin = (1.0 - z * z).max(0.0).sqrt();
    let (s, c) = (2.0 * PI * u.x).sin_cos();
    let h = vec3(sin * c, sin * s, z) + w;
    vec3(h.x * alpha, h.y * alpha, h.z.max(1e-7)).normalize()
}

const TABLE: usize = 32;

/// The part of the light that a GGX surface reflects, as `f0 · x + f90 · y`. Each facet
/// reflects once, so the sum is below 1 for rough surfaces.
pub(crate) fn albedo(alpha: f32, cos: f32) -> Vec2 {
    let table = albedos();
    let x = cos.clamp(0.0, 1.0).sqrt() * (TABLE - 1) as f32;
    let y = alpha.clamp(0.0, 1.0).sqrt() * (TABLE - 1) as f32;
    let (x0, y0) = ((x as usize).min(TABLE - 2), (y as usize).min(TABLE - 2));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |x: usize, y: usize| table[y * TABLE + x];
    let row = |y: usize| at(x0, y).lerp(at(x0 + 1, y), fx);
    row(y0).lerp(row(y0 + 1), fy)
}

/// The table that [`albedo`] interpolates.
pub(crate) fn albedos() -> &'static [Vec2] {
    static ALBEDO: OnceLock<Vec<Vec2>> = OnceLock::new();
    ALBEDO.get_or_init(albedo_table)
}

/// [`albedo`] at the square roots of the cosine and of alpha, both `0..=1`.
fn albedo_table() -> Vec<Vec2> {
    const SAMPLES: usize = 64;
    (0..TABLE * TABLE)
        .map(|i| {
            let step = |k: usize| (k as f32 / (TABLE - 1) as f32).powi(2);
            let cos = step(i % TABLE).max(1e-3);
            let alpha = step(i / TABLE).max(1e-3);
            let wo = vec3((1.0 - cos * cos).sqrt(), 0.0, cos);
            let mut sum = Vec2::ZERO;
            for k in 0..SAMPLES * SAMPLES {
                let u = Vec2::new((k % SAMPLES) as f32 + 0.5, (k / SAMPLES) as f32 + 0.5);
                let h = visible_normal(wo, alpha, u / SAMPLES as f32);
                let wi = reflect(wo, h);
                if wi.z <= 0.0 {
                    continue;
                }
                let lobe = Ggx::new(wo, wi, h, alpha);
                let weight = lobe.value * wi.z / lobe.density;
                let fresnel = (1.0 - wo.dot(h).clamp(0.0, 1.0)).powi(5);
                sum += Vec2::new(1.0 - fresnel, fresnel) * weight;
            }
            sum / (SAMPLES * SAMPLES) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::sampler::sphere;
    use super::*;

    fn direction(cos: f32) -> Vec3 {
        vec3((1.0 - cos * cos).sqrt(), 0.0, cos)
    }

    fn materials(base: Vec3) -> Vec<(&'static str, Bsdf)> {
        vec![
            ("diffuse", Bsdf::new(base, 0.0, 1.0, 0.0, 0.0, 0.0)),
            ("plastic", Bsdf::new(base, 0.0, 0.3, 1.0, 0.0, 0.0)),
            ("chalk", Bsdf::new(base, 0.0, 1.0, 1.0, 0.0, 0.0)),
            ("mirror", Bsdf::new(base, 1.0, 0.15, 1.0, 0.0, 0.0)),
            ("rough metal", Bsdf::new(base, 1.0, 0.9, 1.0, 0.0, 0.0)),
            ("half metal", Bsdf::new(base, 0.5, 0.5, 1.0, 0.0, 0.0)),
            ("car paint", Bsdf::new(base, 0.0, 0.6, 1.0, 1.0, 0.2)),
        ]
    }

    /// The mean of `f` over `count` samples, with a fixed random stream.
    fn mean(count: u32, mut f: impl FnMut(&mut Rng) -> Vec3) -> Vec3 {
        let sum = (0..count).fold(glam::DVec3::ZERO, |sum, i| {
            sum + f(&mut Rng::new(11, i, 0)).as_dvec3()
        });
        (sum / f64::from(count)).as_vec3()
    }

    #[test]
    fn a_white_material_reflects_all_light() {
        for (name, bsdf) in materials(Vec3::ONE) {
            for cos in [0.1, 0.4, 0.8, 1.0] {
                let wo = direction(cos);
                let reflected = mean(100_000, |rng| {
                    bsdf.sample(wo, rng).map_or(Vec3::ZERO, |s| s.weight)
                });
                assert!(
                    (reflected.x - 1.0).abs() < 0.015,
                    "{name} at {cos}: {reflected}"
                );
            }
        }
    }

    #[test]
    fn no_material_makes_light() {
        for (name, bsdf) in materials(vec3(0.9, 0.5, 0.1)) {
            for cos in [0.02, 0.3, 1.0] {
                let wo = direction(cos);
                let reflected = mean(50_000, |rng| {
                    bsdf.sample(wo, rng).map_or(Vec3::ZERO, |s| s.weight)
                });
                assert!(
                    reflected.max_element() < 1.01,
                    "{name} at {cos}: {reflected}"
                );
            }
        }
    }

    #[test]
    fn the_density_covers_what_is_sampled() {
        // Directions from the whole sphere and from `sample` have to give the same light.
        for (name, bsdf) in materials(vec3(0.8, 0.4, 0.2)) {
            if bsdf.alpha < 0.05 || (bsdf.coat > 0.0 && bsdf.coat_alpha < 0.03) {
                continue; // uniform directions almost never meet a sharp highlight
            }
            let wo = direction(0.6);
            let mut above = 0;
            let sampled = mean(200_000, |rng| {
                bsdf.sample(wo, rng).map_or(Vec3::ZERO, |s| {
                    above += 1;
                    s.weight
                })
            });
            let above = f64::from(above) / 2e5;
            let mut density = 0f64;
            let uniform = mean(1_000_000, |rng| {
                let (f, p) = bsdf.eval(wo, sphere(rng.next2()));
                density += f64::from(p);
                f * (4.0 * PI)
            });
            let density = density / 1e6 * f64::from(4.0 * PI);
            assert!(
                (sampled - uniform).abs().max_element() < 0.012,
                "{name}: {sampled} {uniform}"
            );
            // The other samples went into the surface.
            assert!((density - above).abs() < 0.01, "{name}: {density} {above}");
        }
    }

    #[test]
    fn the_specular_lobe_is_the_same_from_both_ends() {
        let bsdf = Bsdf::new(Vec3::splat(0.7), 1.0, 0.5, 1.0, 0.0, 0.0);
        let (a, b) = (direction(0.7), vec3(-0.3, 0.6, 0.0) + Vec3::Z * 0.74);
        let b = b.normalize();
        let lobe = |x: Vec3, y: Vec3| Ggx::new(x, y, (x + y).normalize(), bsdf.alpha).value;
        assert!((lobe(a, b) - lobe(b, a)).abs() < 1e-5);
    }
}
