//! How a surface scatters light: diffuse below a GGX specular layer below a clear coat, or
//! glass that reflects and refracts.
//!
//! Directions are in the frame of the shading normal, which is +Z, and point away from the
//! surface. `wo` goes to the viewer, `wi` to the light. `wi` points below for light that comes
//! through glass.

use std::f32::consts::PI;
use std::sync::OnceLock;

use glam::{Vec2, Vec3, vec3};
use rayon::prelude::*;

use super::sampler::{Rng, cosine_hemisphere};
use super::thin_film;

/// The material at one point, after its textures.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bsdf {
    pub base: Vec3,
    pub metalness: f32,
    pub alpha: f32,
    /// How long highlights are along Y, compared with X. 1 is the same.
    pub aspect: f32,
    /// The thickness of a thin film in nanometers and its refractive index. 0 is no film.
    pub film: Vec2,
    /// The reflectance of the dielectric straight on.
    pub f0: f32,
    pub coat: f32,
    pub coat_alpha: f32,
    /// How much of what is not metal is glass.
    pub transmission: f32,
    /// The refractive index behind the surface divided by the one in front of it.
    pub eta: f32,
    /// The part of the matte light that goes under the surface. `eval` leaves it out.
    pub subsurface: f32,
    /// The color of the fibers times their amount.
    pub sheen: Vec3,
    pub sheen_roughness: f32,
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
        ior: f32,
        coat: f32,
        coat_roughness: f32,
    ) -> Self {
        let ior = ior.clamp(1.0, 3.0);
        let alpha = |roughness: f32| roughness.clamp(0.045, 1.0).powi(2);
        Self {
            base: base.clamp(Vec3::ZERO, Vec3::ONE),
            metalness: metalness.clamp(0.0, 1.0),
            alpha: alpha(roughness),
            aspect: 1.0,
            film: Vec2::ZERO,
            f0: ((ior - 1.0) / (ior + 1.0)).powi(2) * specular.clamp(0.0, 1.0),
            coat: coat.clamp(0.0, 1.0),
            coat_alpha: alpha(coat_roughness),
            transmission: 0.0,
            eta: 1.5,
            subsurface: 0.0,
            sheen: Vec3::ZERO,
            sheen_roughness: 0.5,
        }
    }

    /// Makes the part `transmission` of the surface glass with the refractive index `ior`. The
    /// ray comes from outside when `entering`.
    pub fn with_glass(mut self, transmission: f32, ior: f32, entering: bool) -> Self {
        self.transmission = transmission.clamp(0.0, 1.0) * (1.0 - self.metalness);
        let ior = ior.clamp(1.01, 3.0);
        self.eta = if entering { ior } else { 1.0 / ior };
        if !entering && self.transmission > 0.0 {
            self.coat = 0.0;
        }
        self
    }

    /// Stretches the highlights by the `Anisotropic` of Blender.
    pub fn with_marks(mut self, anisotropy: f32) -> Self {
        self.aspect = (1.0 - 0.9 * anisotropy.clamp(0.0, 1.0)).sqrt();
        self
    }

    pub fn with_film(mut self, thickness: f32, ior: f32) -> Self {
        self.film = Vec2::new(thickness.max(0.0), ior.clamp(1.0, 3.0));
        self
    }

    /// The even roughness that keeps as much light as the two of brushed metal. Blender takes the
    /// geometric mean and loses up to 15 % of the light.
    fn wide_alpha(&self) -> f32 {
        if self.aspect >= 1.0 {
            return self.alpha;
        }
        (self.alphas().length_squared() * 0.5).sqrt()
    }

    /// The roughness along X and Y.
    fn alphas(&self) -> Vec2 {
        let least = 0.045 * 0.045;
        Vec2::new(self.alpha / self.aspect, self.alpha * self.aspect)
            .clamp(Vec2::splat(least), Vec2::ONE)
    }

    pub fn with_sheen(mut self, color: Vec3, roughness: f32) -> Self {
        self.sheen = color.clamp(Vec3::ZERO, Vec3::ONE);
        self.sheen_roughness = roughness;
        self
    }

    /// A matte white surface, where light comes out after its way under the skin.
    pub fn exit() -> Self {
        Self::new(Vec3::ONE, 0.0, 1.0, 0.0, 1.5, 0.0, 0.0)
    }

    /// The direction of light that goes under the surface.
    pub fn enter(&self, wo: Vec3, ior: f32, u: Vec2) -> Vec3 {
        refract(
            wo,
            visible_normal(wo, Vec2::splat(self.alpha), u),
            ior.clamp(1.01, 3.0),
        )
    }

    /// The light that goes under the surface, and how often a path should follow it.
    pub fn below(&self, wo: Vec3) -> (f32, f32) {
        if self.subsurface <= 0.0 || wo.z <= 0.0 {
            return (0.0, 0.0);
        }
        let plastic = 1.0 - self.metalness - self.transmission;
        let mirrored = self.dielectric_albedo(albedo(self.wide_alpha(), wo.z), wo.z);
        let through = (1.0 - mirrored.max_element()) * (1.0 - self.coat_albedo(wo.z));
        let mut light = plastic * self.subsurface * through;
        if self.sheen != Vec3::ZERO {
            let fibers = Fibers::new(wo.z, self.sheen_roughness).albedo;
            light *= 1.0 - self.sheen.max_element() * fibers;
        }
        let part = light * self.base.max_element();
        (light, (part / (part + 0.15)).min(0.95))
    }

    /// Whether the surface shows a sharp picture of what is around it.
    pub fn is_mirror(&self) -> bool {
        self.metalness.max(self.transmission) > 0.9 && self.alpha < 0.01
    }

    /// `f · cos` for the pair of directions, and the density with which [`Bsdf::sample`]
    /// picks `wi`.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        if wo.z <= 0.0 || wi.z == 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        let shares = self.probabilities(wo.z);
        let (mut f, mut density) = (Vec3::ZERO, 0.0);
        if self.transmission > 0.0 {
            let (glass, p) = self.glass(wo, wi);
            f = glass * self.transmission;
            density = p * shares.glass;
        }
        if wi.z > 0.0 {
            let h = (wo + wi).normalize_or(Vec3::Z);
            let voh = wo.dot(h).clamp(0.0, 1.0);
            let lobe = Ggx::new(wo, wi, h, self.alphas());
            let albedo = albedo(self.wide_alpha(), wo.z);
            // The light that bounces between the facets more than once (Turquin 2019).
            let boost = |f0: Vec3| Vec3::ONE + f0 * (1.0 / (albedo.x + albedo.y) - 1.0);
            let metal = self.metal_fresnel(voh) * boost(self.base) * self.metalness;
            let plastic = 1.0 - self.metalness - self.transmission;
            let dielectric = self.dielectric_fresnel(voh) * boost(Vec3::splat(self.f0)).x * plastic;
            let below = 1.0 - self.dielectric_albedo(albedo, wo.z).max_element();
            let diffuse = self.base * (plastic * below * (1.0 - self.subsurface) / PI);
            f += ((metal + dielectric) * lobe.value + diffuse) * wi.z;
            density += shares.specular * lobe.density + shares.diffuse * wi.z / PI;
        }
        if self.sheen != Vec3::ZERO {
            let fibers = Fibers::new(wo.z, self.sheen_roughness);
            f *= 1.0 - self.sheen.max_element() * fibers.albedo;
            if wi.z > 0.0 {
                let p = fibers.density(wo, wi);
                f += self.sheen * (fibers.albedo * p);
                density += shares.sheen * p;
            }
        }
        if self.coat > 0.0 {
            f *= 1.0 - self.coat_albedo(wo.z);
            if wi.z > 0.0 {
                let h = (wo + wi).normalize_or(Vec3::Z);
                let lobe = Ggx::new(wo, wi, h, Vec2::splat(self.coat_alpha));
                let coat = schlick(Vec3::splat(0.04), wo.dot(h).clamp(0.0, 1.0)).x * self.coat;
                f += coat * lobe.value * wi.z;
                density += shares.coat * lobe.density;
            }
        }
        (f, density)
    }

    /// `f · cos` and the density of the glass alone (Walter 2007).
    fn glass(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let a2 = self.alpha * self.alpha;
        let root = |cos: f32| (a2 + (1.0 - a2) * cos * cos).sqrt();
        let (o, i) = (wo.z, wi.z.abs());
        // The light that the facets shadow on its way out, `G2 / G1`.
        let masking = i * (o + root(o)) / (i * root(o) + o * root(i)).max(1e-12);
        let all = glass_albedo(self.alpha, o, self.eta);
        if wi.z > 0.0 {
            let h = (wo + wi).normalize_or(Vec3::Z);
            let (part, color) = self.glass_fresnel(wo.dot(h));
            let p = Ggx::new(wo, wi, h, Vec2::splat(self.alpha)).density;
            return (color * (p * masking / all), part * p);
        }
        let mut h = (wo + wi * self.eta).normalize_or(Vec3::Z);
        if h.z < 0.0 {
            h = -h;
        }
        let (voh, loh) = (wo.dot(h), wi.dot(h));
        if voh <= 0.0 || loh >= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        let d = h.z * h.z * (a2 - 1.0) + 1.0;
        let visible = 2.0 * a2 / (PI * d * d) * voh / (o + root(o));
        let bend = loh + voh / self.eta;
        let (part, color) = self.glass_fresnel(voh);
        let p = visible * -loh / (bend * bend).max(1e-12);
        // Light goes in and out, each time through half of the color.
        let tint = self.base.powf(0.5);
        (tint * (1.0 - color) * (p * masking / all), (1.0 - part) * p)
    }

    /// The part of the light that glass reflects, as a chance and for each color.
    fn glass_fresnel(&self, voh: f32) -> (f32, Vec3) {
        let plain = fresnel(voh, self.eta);
        if self.film.x <= 0.0 || plain >= 1.0 {
            return (plain, Vec3::splat(plain));
        }
        // A film reflects the same part on both sides, so the angle outside tells.
        let (cos, ior) = if self.eta > 1.0 {
            (voh, self.eta)
        } else {
            let flat = (1.0 - voh * voh) / (self.eta * self.eta);
            ((1.0 - flat).max(0.0).sqrt(), 1.0 / self.eta)
        };
        let color =
            thin_film::reflectance(cos, self.film.x, self.film.y, Vec3::splat(ior), Vec3::ZERO);
        (color.element_sum() / 3.0, color)
    }

    fn metal_fresnel(&self, voh: f32) -> Vec3 {
        if self.film.x > 0.0 {
            let (n, k) = thin_film::metal(self.base);
            return thin_film::reflectance(voh, self.film.x, self.film.y, n, k);
        }
        schlick(self.base, voh)
    }

    /// A direction for the light, `None` when it goes nowhere.
    pub fn sample(&self, wo: Vec3, rng: &mut Rng) -> Option<Sample> {
        if wo.z <= 0.0 {
            return None;
        }
        let shares = self.probabilities(wo.z);
        let (mut pick, u) = (rng.next(), rng.next2());
        let mut below = false;
        let wi = if pick < shares.coat {
            reflect(wo, visible_normal(wo, Vec2::splat(self.coat_alpha), u))
        } else if pick < shares.coat + shares.specular {
            reflect(wo, visible_normal(wo, self.alphas(), u))
        } else if pick < shares.coat + shares.specular + shares.glass {
            pick = (pick - shares.coat - shares.specular) / shares.glass;
            let h = visible_normal(wo, Vec2::splat(self.alpha), u);
            if pick < self.glass_fresnel(wo.dot(h)).0 {
                reflect(wo, h)
            } else {
                below = true;
                refract(wo, h, self.eta)
            }
        } else if pick < 1.0 - shares.diffuse {
            Fibers::new(wo.z, self.sheen_roughness).sample(wo, cosine_hemisphere(u))
        } else {
            cosine_hemisphere(u)
        };
        // A steep facet can reflect into the surface, and refract out of it. That light would
        // meet another facet, which the tables account for.
        if (wi.z < 0.0) != below {
            return None;
        }
        let (f, density) = self.eval(wo, wi);
        (density > 0.0).then(|| Sample {
            wi,
            weight: f / density,
            density,
        })
    }

    /// How often `sample` takes each layer: about its share of the light.
    fn probabilities(&self, cos: f32) -> Shares {
        let albedo = albedo(self.wide_alpha(), cos);
        let coat = self.coat_albedo(cos);
        let metal = if self.film.x > 0.0 {
            self.metal_fresnel(cos).element_sum() / 3.0
        } else {
            (self.base * albedo.x + albedo.y).element_sum() / 3.0
        };
        let dielectric = self.dielectric_albedo(albedo, cos).max_element();
        let plastic = 1.0 - self.metalness - self.transmission;
        let specular = metal * self.metalness + dielectric * plastic;
        let diffuse =
            self.base.element_sum() / 3.0 * plastic * (1.0 - dielectric) * (1.0 - self.subsurface);
        let sheen = if self.sheen == Vec3::ZERO {
            0.0
        } else {
            self.sheen.element_sum() / 3.0 * Fibers::new(cos, self.sheen_roughness).albedo
        };
        let below = 1.0 - coat;
        let sum = (coat + (specular + diffuse + sheen + self.transmission) * below).max(1e-6);
        // A little of each layer always, so that no part of `eval` has a density near 0.
        let share = |x: f32, on: bool| if on { 0.05 + 0.85 * x / sum } else { 0.0 };
        let on = plastic > 1e-4;
        let shares = [
            share(coat, self.coat > 0.0),
            share(
                specular * below,
                self.metalness > 0.0 || (on && self.f0 > 0.0),
            ),
            share(self.transmission * below, self.transmission > 0.0),
            share(sheen * below, self.sheen != Vec3::ZERO),
            share(diffuse * below, on),
        ];
        let total = shares.iter().sum::<f32>().max(1e-6);
        let [coat, specular, glass, sheen, diffuse] = shares.map(|s| s / total);
        Shares {
            coat,
            specular,
            glass,
            sheen,
            diffuse,
        }
    }

    fn dielectric_fresnel(&self, voh: f32) -> Vec3 {
        if self.film.x > 0.0 && self.f0 > 0.0 {
            let base = Vec3::splat(thin_film::ior_of(self.f0));
            return thin_film::reflectance(voh, self.film.x, self.film.y, base, Vec3::ZERO);
        }
        // At no specular the layer is gone, also at grazing angles.
        let grazing = (self.f0 * 25.0).min(1.0);
        Vec3::splat(self.f0 + (grazing - self.f0) * (1.0 - voh).powi(5))
    }

    /// The part of the light that the specular layer of a dielectric reflects.
    fn dielectric_albedo(&self, albedo: Vec2, cos: f32) -> Vec3 {
        if self.film.x > 0.0 {
            return self.dielectric_fresnel(cos);
        }
        let grazing = (self.f0 * 25.0).min(1.0);
        let single = self.f0 * albedo.x + grazing * albedo.y;
        Vec3::splat(single * (1.0 + self.f0 * (1.0 / (albedo.x + albedo.y) - 1.0)))
    }

    fn coat_albedo(&self, cos: f32) -> f32 {
        let a = albedo(self.coat_alpha, cos);
        (0.04 * a.x + a.y) * self.coat
    }
}

struct Shares {
    coat: f32,
    specular: f32,
    glass: f32,
    sheen: f32,
    diffuse: f32,
}

/// A layer of fibers (Zeltner 2022, with the fits of `MaterialX`). Its light is a cosine lobe
/// that a matrix stretches and leans away from the viewer.
struct Fibers {
    /// The part of the light that the fibers reflect.
    albedo: f32,
    a: f32,
    b: f32,
}

impl Fibers {
    fn new(cos: f32, roughness: f32) -> Self {
        let (x, y) = (cos.clamp(0.0, 1.0), roughness.clamp(0.01, 1.0));
        let s = y * (0.020_660_7 + 1.584_91 * y) / (0.037_942_4 + y * (1.322_27 + y));
        let m =
            y * (-0.193_854 + y * (-1.148_85 + y * (1.7932 - 0.959_43 * y * y))) / (0.046_391 + y);
        let o = y * (0.000_654_023 + (-0.020_781_8 + 0.119_681 * y) * y)
            / (1.262_64 + y * (-1.920_21 + y));
        let bell = (-0.5 * ((x - m) / s).powi(2)).exp() / (s * (2.0 * PI).sqrt());
        Self {
            albedo: (bell + o).clamp(0.0, 1.0),
            a: (2.581_26 * x + 0.813_703 * y) * y / (1.0 + 0.310_327 * x * x + 2.609_94 * x * y),
            b: (1.0 - x).sqrt() * (y - 1.0) * y * y * y
                / (0.000_025_405_3 + 1.712_28 * x - 1.715_06 * x * y + 1.341_74 * y * y),
        }
    }

    /// The direction along the surface towards the viewer, and the one across it.
    fn frame(wo: Vec3) -> (Vec2, Vec2) {
        let t = Vec2::new(wo.x, wo.y).normalize_or(Vec2::X);
        (t, t.perp())
    }

    /// The density of `wi`. Times `albedo` it is `f · cos`.
    fn density(&self, wo: Vec3, wi: Vec3) -> f32 {
        let (t, b) = Self::frame(wo);
        let flat = Vec2::new(wi.x, wi.y);
        let w = vec3(
            self.a * flat.dot(t) + self.b * wi.z,
            self.a * flat.dot(b),
            wi.z,
        );
        w.z.max(0.0) / PI * (self.a / w.length_squared().max(1e-12)).powi(2)
    }

    /// `cosine` is a direction of the cosine lobe.
    fn sample(&self, wo: Vec3, cosine: Vec3) -> Vec3 {
        let (t, b) = Self::frame(wo);
        let along = (cosine.x - cosine.z * self.b) / self.a;
        let flat = t * along + b * (cosine.y / self.a);
        vec3(flat.x, flat.y, cosine.z).normalize()
    }
}

/// The part of the light that a smooth surface reflects. All of it when it cannot leave glass.
pub(crate) fn fresnel(cos: f32, eta: f32) -> f32 {
    let c = cos.clamp(0.0, 1.0);
    let g2 = eta * eta - 1.0 + c * c;
    if g2 <= 0.0 {
        return 1.0;
    }
    let g = g2.sqrt();
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    0.5 * a * a * (1.0 + b * b)
}

/// The direction of the light behind a facet with the normal `h`.
fn refract(wo: Vec3, h: Vec3, eta: f32) -> Vec3 {
    let cos = wo.dot(h);
    let behind = (1.0 - (1.0 - cos * cos) / (eta * eta)).max(0.0).sqrt();
    h * (cos / eta - behind) - wo / eta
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
    fn new(wo: Vec3, wi: Vec3, h: Vec3, alpha: Vec2) -> Self {
        let stretched = |v: Vec3, by: Vec2| vec3(v.x * by.x, v.y * by.y, v.z).length_squared();
        let d = stretched(h, 1.0 / alpha);
        let distribution = 1.0 / (PI * alpha.x * alpha.y * d * d);
        let (out, back) = (stretched(wo, alpha).sqrt(), stretched(wi, alpha).sqrt());
        let visibility = 0.5 / (wi.z * out + wo.z * back).max(1e-12);
        Self {
            value: distribution * visibility,
            density: distribution / (2.0 * (wo.z + out)),
        }
    }
}

/// A facet normal of the GGX surface that is visible from `wo` (Dupuy and Benyoub 2023).
fn visible_normal(wo: Vec3, alpha: Vec2, u: Vec2) -> Vec3 {
    let w = vec3(wo.x * alpha.x, wo.y * alpha.y, wo.z).normalize();
    let z = (1.0 - u.y) * (1.0 + w.z) - w.z;
    let sin = (1.0 - z * z).max(0.0).sqrt();
    let (s, c) = (2.0 * PI * u.x).sin_cos();
    let h = vec3(sin * c, sin * s, z) + w;
    vec3(h.x * alpha.x, h.y * alpha.y, h.z.max(1e-7)).normalize()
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
                let h = visible_normal(wo, Vec2::splat(alpha), u / SAMPLES as f32);
                let wi = reflect(wo, h);
                if wi.z <= 0.0 {
                    continue;
                }
                let lobe = Ggx::new(wo, wi, h, Vec2::splat(alpha));
                let weight = lobe.value * wi.z / lobe.density;
                let fresnel = (1.0 - wo.dot(h).clamp(0.0, 1.0)).powi(5);
                sum += Vec2::new(1.0 - fresnel, fresnel) * weight;
            }
            sum / (SAMPLES * SAMPLES) as f32
        })
        .collect()
}

pub(crate) const GLASS: usize = 16;

/// The part of the light that rough glass reflects or lets through when each facet scatters
/// once. The rest is light that would meet more facets.
pub(crate) fn glass_albedo(alpha: f32, cos: f32, eta: f32) -> f32 {
    let last = (GLASS - 1) as f32;
    let x = cos.clamp(0.0, 1.0).sqrt() * last;
    let y = alpha.clamp(0.0, 1.0).sqrt() * last;
    let z = ((eta - 1.0) / (eta + 1.0)).abs().sqrt() / GLASS_RANGE * last;
    let cell = |v: f32| (v as usize).min(GLASS - 2);
    let (x0, y0, z0) = (cell(x), cell(y), cell(z));
    let (fx, fy, fz) = (x - x0 as f32, y - y0 as f32, z - z0 as f32);
    let table = glass_albedos();
    let start = if eta > 1.0 { 0 } else { GLASS.pow(3) };
    let at = |x: usize, y: usize, z: usize| table[start + (z * GLASS + y) * GLASS + x];
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: usize, z: usize| mix(at(x0, y, z), at(x0 + 1, y, z), fx);
    let plane = |z: usize| mix(row(y0, z), row(y0 + 1, z), fy);
    mix(plane(z0), plane(z0 + 1), fz).max(0.05)
}

/// The largest value of the third axis, for a refractive index of 3.
const GLASS_RANGE: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// The table that [`glass_albedo`] interpolates: first for light that enters, then for light
/// that leaves.
pub(crate) fn glass_albedos() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    const SAMPLES: usize = 32;
    // The table is made without holding it. While a thread waits for a part of it, rayon can
    // give it other work that needs the table.
    if let Some(table) = TABLE.get() {
        return table;
    }
    let table = {
        (0..2 * GLASS.pow(3))
            .into_par_iter()
            .map(|i| {
                let step = |k: usize| (k % GLASS) as f32 / (GLASS - 1) as f32;
                let cos = step(i).powi(2).max(1e-3);
                let alpha = step(i / GLASS).powi(2).max(1e-3);
                let r = (step(i / GLASS / GLASS) * GLASS_RANGE).powi(2);
                let ior = (1.0 + r) / (1.0 - r);
                let eta = if i < GLASS.pow(3) { ior } else { 1.0 / ior };
                let wo = vec3((1.0 - cos * cos).sqrt(), 0.0, cos);
                let a2 = alpha * alpha;
                let root = |cos: f32| (a2 + (1.0 - a2) * cos * cos).sqrt();
                let masking =
                    |i: f32| i * (cos + root(cos)) / (i * root(cos) + cos * root(i)).max(1e-12);
                let mut sum = 0.0;
                for k in 0..SAMPLES * SAMPLES {
                    let u = Vec2::new((k % SAMPLES) as f32 + 0.5, (k / SAMPLES) as f32 + 0.5);
                    let h = visible_normal(wo, Vec2::splat(alpha), u / SAMPLES as f32);
                    let reflected = fresnel(wo.dot(h), eta);
                    let up = reflect(wo, h).z;
                    if up > 0.0 {
                        sum += reflected * masking(up);
                    }
                    let down = refract(wo, h, eta).z;
                    if down < 0.0 {
                        sum += (1.0 - reflected) * masking(-down);
                    }
                }
                sum / (SAMPLES * SAMPLES) as f32
            })
            .collect()
    };
    TABLE.get_or_init(|| table)
}

/// Makes the tables that all surfaces need.
pub(crate) fn prepare_tables() {
    albedos();
    glass_albedos();
}

#[cfg(test)]
mod tests {
    use super::super::sampler::sphere;
    use super::*;
    use glam::vec2;

    fn direction(cos: f32) -> Vec3 {
        vec3((1.0 - cos * cos).sqrt(), 0.0, cos)
    }

    fn glass(base: Vec3, roughness: f32, ior: f32, entering: bool) -> Bsdf {
        Bsdf::new(base, 0.0, roughness, 1.0, ior, 0.0, 0.0).with_glass(1.0, ior, entering)
    }

    fn materials(base: Vec3) -> Vec<(&'static str, Bsdf)> {
        vec![
            ("diffuse", Bsdf::new(base, 0.0, 1.0, 0.0, 1.5, 0.0, 0.0)),
            ("plastic", Bsdf::new(base, 0.0, 0.3, 1.0, 1.5, 0.0, 0.0)),
            ("chalk", Bsdf::new(base, 0.0, 1.0, 1.0, 1.5, 0.0, 0.0)),
            ("mirror", Bsdf::new(base, 1.0, 0.15, 1.0, 1.5, 0.0, 0.0)),
            ("rough metal", Bsdf::new(base, 1.0, 0.9, 1.0, 1.5, 0.0, 0.0)),
            ("half metal", Bsdf::new(base, 0.5, 0.5, 1.0, 1.5, 0.0, 0.0)),
            ("glass", glass(base, 0.3, 1.5, true)),
            ("glass from inside", glass(base, 0.3, 1.5, false)),
            ("frosted glass", glass(base, 0.8, 1.45, true)),
            ("frosted diamond", glass(base, 0.9, 2.4, false)),
            ("half glass", {
                let plastic = Bsdf::new(base, 0.2, 0.4, 1.0, 1.4, 0.5, 0.2);
                plastic.with_glass(0.5, 1.4, true)
            }),
            ("velvet", {
                let cloth = Bsdf::new(base, 0.0, 0.9, 0.3, 1.5, 0.0, 0.0);
                cloth.with_sheen(Vec3::ONE, 0.4)
            }),
            (
                "brushed metal",
                Bsdf::new(base, 1.0, 0.5, 1.0, 1.5, 0.0, 0.0).with_marks(0.9),
            ),
            (
                "glass with a film",
                glass(base, 0.3, 1.5, true).with_film(400.0, 1.33),
            ),
            (
                "glass with a film from inside",
                glass(base, 0.3, 1.5, false).with_film(400.0, 1.33),
            ),
            ("car paint", Bsdf::new(base, 0.0, 0.6, 1.0, 1.5, 1.0, 0.2)),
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
                // The table of glass is coarse near the angle where light cannot leave.
                // That of brushed metal does not know the direction.
                let limit = match name {
                    "brushed metal" => 0.06,
                    name if name.ends_with("from inside") => 0.03,
                    _ => 0.015,
                };
                assert!(
                    (reflected.x - 1.0).abs() < limit,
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
                let limit = if name.ends_with("from inside") || name == "brushed metal" {
                    1.05
                } else {
                    1.01
                };
                assert!(
                    reflected.max_element() < limit,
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
            assert!((density - above).abs() < 0.02, "{name}: {density} {above}");
        }
    }

    #[test]
    fn the_specular_lobe_is_the_same_from_both_ends() {
        let (a, b) = (direction(0.7), vec3(-0.3, 0.6, 0.0) + Vec3::Z * 0.74);
        let b = b.normalize();
        let lobe = |x: Vec3, y: Vec3| Ggx::new(x, y, (x + y).normalize(), vec2(0.4, 0.1)).value;
        assert!((lobe(a, b) - lobe(b, a)).abs() < 1e-5);
    }

    #[test]
    fn smooth_glass_bends_light_by_the_law_of_snell() {
        let wo = direction(0.6);
        let bent = refract(wo, Vec3::Z, 1.5);
        assert!((bent.length() - 1.0).abs() < 1e-5);
        assert!((bent.x * 1.5 + wo.x).abs() < 1e-5 && bent.z < 0.0, "{bent}");
        // 4 % straight on, everything at a flat angle and beyond the critical angle.
        assert!((fresnel(1.0, 1.5) - 0.04).abs() < 1e-5);
        assert!((fresnel(1.0, 1.0 / 1.5) - 0.04).abs() < 1e-5);
        assert!(fresnel(1e-4, 1.5) > 0.99);
        assert_eq!(fresnel(0.6, 1.0 / 1.5), 1.0);
    }
}
