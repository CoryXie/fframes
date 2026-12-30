//! The sky of a clear day and the light of its sun, from the scattering of light in the air
//! (Nishita 1993, with the ozone layer) and the light that scatters again (Hillaire 2020).

use std::f64::consts::PI;
use std::sync::Arc;

use glam::{DMat3, DVec3, Vec3};
use rayon::prelude::*;

use crate::{Environment, EnvironmentMap, Light, Rgb};

/// The sky and the sun of a clear day. Both have the right colors and brightness for the height
/// of the sun: white at noon, red at sunset.
///
/// ```rust
/// use fframes::three_d::*;
///
/// // An hour before sunset. The sun comes from the right.
/// let day = Daylight::new(vec3(1.0, 0.2, 0.4));
/// let mut scene = Scene::new()
///     .environment(day.sky())
///     .background(Background::Environment { blur: 0.0 });
/// scene.add(Node::light(day.sun()));
/// ```
///
/// The sun at noon lights a white surface to about 1. A low sun is much darker, as in reality, so
/// raise [`Renderer::exposure`](crate::Renderer::exposure) for it. [`ToneMapping::AgX`] keeps the
/// colors of a sunset.
///
/// [`ToneMapping::AgX`]: crate::ToneMapping::AgX
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Daylight {
    /// The direction to the sun.
    pub sun: Vec3,
    /// The height of the place above the sea in meters. The sky is darker on a mountain.
    pub altitude: f32,
    /// How much dust and haze is in the air. 1 is a clear day, and 5 is hazy.
    pub haze: f32,
    /// The color of the ground below the horizon.
    pub ground: Rgb,
}

/// Lengths are in meters.
const EARTH: f64 = 6_360e3;
const TOP: f64 = 6_420e3;
const BANDS: usize = 12;
type Spectrum = [f64; BANDS];

/// The middle of each band in nanometers.
fn wavelength(i: usize) -> f64 {
    390.0 + 350.0 * i as f64 / (BANDS - 1) as f64
}

fn bands(f: impl Fn(f64) -> f64) -> Spectrum {
    std::array::from_fn(|i| f(wavelength(i)))
}

/// How much gas, dust and ozone is at the height `h`, as a part of the most.
fn matter(h: f64) -> DVec3 {
    let h = h.max(0.0);
    let ozone = (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
    DVec3::new((-h / 8_000.0).exp(), (-h / 1_200.0).exp(), ozone)
}

struct Air {
    gas: Spectrum,
    dust: Spectrum,
    ozone: Spectrum,
    sunlight: Spectrum,
    /// The linear sRGB color of each band.
    colors: [DVec3; BANDS],
    /// The light that arrives in the air after it scattered twice or more, by the height of the
    /// place and the height of the sun.
    again: Vec<Spectrum>,
}

/// The size of the table `Air::again`.
const HEIGHTS: usize = 16;
const SUNS: usize = 24;

impl Air {
    fn new(haze: f64) -> Self {
        // The sun is a black body of 5778 K.
        let sunlight = bands(|l| {
            let m = l * 1e-9;
            m.powi(-5) / ((0.014_387_8 / (m * 5778.0)).exp() - 1.0) / 1e31
        });
        // The absorption of ozone has its peak at 600 nm (Chappuis band).
        let known = [0.0, 0.02, 0.07, 0.18, 0.38, 0.49, 0.29, 0.13, 0.03];
        let at = [
            390.0, 440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0, 740.0,
        ];
        let ozone = bands(|l| {
            let i = at.partition_point(|x| *x <= l).clamp(1, 8);
            let part = (l - at[i - 1]) / (at[i] - at[i - 1]);
            (known[i - 1] + (known[i] - known[i - 1]) * part) * 1.26e-6
        });
        Self {
            gas: bands(|l| 1.24e-5 * (550.0 / l).powi(4)),
            dust: [1.4e-5 * haze; BANDS],
            ozone,
            sunlight,
            colors: std::array::from_fn(|i| color(wavelength(i))),
            again: Vec::new(),
        }
    }

    /// Fills the table for a ground that sends back the part `ground` of the light.
    fn with_echo(mut self, ground: f64) -> Self {
        self.again = (0..HEIGHTS * SUNS)
            .into_par_iter()
            .map(|i| {
                let height = ((i / SUNS) as f64 / (HEIGHTS - 1) as f64).powi(2);
                let up = (i % SUNS) as f64 / (SUNS - 1) as f64 * 1.2 - 0.2;
                self.echo(EARTH + 10.0 + height * (TOP - EARTH - 20.0), up, ground)
            })
            .collect();
        self
    }

    /// The light from all sides at a place, without what comes straight from the sun.
    fn echo(&self, radius: f64, up: f64, ground: f64) -> Spectrum {
        const DIRECTIONS: usize = 48;
        const STEPS: usize = 12;
        let p = DVec3::Y * radius;
        let sun = DVec3::new((1.0 - up * up).max(0.0).sqrt(), up, 0.0);
        let (mut second, mut kept) = ([0.0; BANDS], [0.0; BANDS]);
        for k in 0..DIRECTIONS {
            let y = 1.0 - 2.0 * (k as f64 + 0.5) / DIRECTIONS as f64;
            let (sin, cos) = (k as f64 * 2.399_963_229_728_653).sin_cos();
            let flat = (1.0 - y * y).sqrt();
            let d = DVec3::new(flat * cos, y, flat * sin);
            let b = p.dot(d);
            let below = b * b - radius * radius + EARTH * EARTH;
            let lands = b < 0.0 && below > 0.0;
            let length = if lands { -b - below.sqrt() } else { way(p, d) };
            let step = length / STEPS as f64;
            let mut before = DVec3::ZERO;
            for i in 0..STEPS {
                let q = p + d * ((i as f64 + 0.5) * step);
                let here = matter(q.length() - EARTH) * step;
                let toward = depth(q, sun, 8);
                for i in 0..BANDS {
                    let sent = self.sent(here, i) * self.through(before + here * 0.5, i);
                    kept[i] += sent / DIRECTIONS as f64;
                    if let Some(toward) = toward {
                        let light = sent * self.through(toward, i) / (4.0 * PI);
                        second[i] += light / DIRECTIONS as f64;
                    }
                }
                before += here;
            }
            let end = p + d * length;
            let slope = end.normalize().dot(sun);
            if lands
                && slope > 0.0
                && let Some(toward) = depth(end * (1.0 + 1e-6), sun, 8)
            {
                for (i, second) in second.iter_mut().enumerate() {
                    let light = self.through(before + toward, i) * ground / PI * slope;
                    *second += light / DIRECTIONS as f64;
                }
            }
        }
        // Each time it scatters, the same part is left.
        std::array::from_fn(|i| second[i] / (1.0 - kept[i]).max(0.05))
    }

    /// The part of the light that this much matter sends on.
    fn sent(&self, matter: DVec3, i: usize) -> f64 {
        matter.x * self.gas[i] + matter.y * self.dust[i]
    }

    /// The table at a place.
    fn light_again(&self, p: DVec3, sun: DVec3) -> Spectrum {
        let radius = p.length();
        let height = ((radius - EARTH - 10.0) / (TOP - EARTH - 20.0)).clamp(0.0, 1.0);
        let y = height.sqrt() * (HEIGHTS - 1) as f64;
        let x = ((p.dot(sun) / radius + 0.2) / 1.2).clamp(0.0, 1.0) * (SUNS - 1) as f64;
        let (row, column) = ((y as usize).min(HEIGHTS - 2), (x as usize).min(SUNS - 2));
        let (v, u) = (y - row as f64, x - column as f64);
        let at = |r: usize, c: usize, i: usize| self.again[(row + r) * SUNS + column + c][i];
        std::array::from_fn(|i| {
            (at(0, 0, i) * (1.0 - u) + at(0, 1, i) * u) * (1.0 - v)
                + (at(1, 0, i) * (1.0 - u) + at(1, 1, i) * u) * v
        })
    }

    /// The part of the light that gets through this much matter.
    fn through(&self, depth: DVec3, i: usize) -> f64 {
        (-(self.gas[i] * depth.x + self.dust[i] * 1.11 * depth.y + self.ozone[i] * depth.z)).exp()
    }

    fn rgb(&self, light: Spectrum) -> DVec3 {
        (0..BANDS).map(|i| self.colors[i] * light[i]).sum()
    }
}

/// The color of one wavelength in linear sRGB (the fits of Wyman 2013 for the CIE observer).
fn color(l: f64) -> DVec3 {
    let bell = |height: f64, middle: f64, left: f64, right: f64| {
        let width = if l < middle { left } else { right };
        height * (-0.5 * ((l - middle) / width).powi(2)).exp()
    };
    let xyz = DVec3::new(
        bell(1.056, 599.8, 37.9, 31.0)
            + bell(0.362, 442.0, 16.0, 26.7)
            + bell(-0.065, 501.1, 20.4, 26.2),
        bell(0.821, 568.8, 46.9, 40.5) + bell(0.286, 530.9, 16.3, 31.1),
        bell(1.217, 437.0, 11.8, 36.0) + bell(0.681, 459.0, 26.0, 13.8),
    );
    DMat3::from_cols(
        DVec3::new(3.2406, -0.9689, 0.0557),
        DVec3::new(-1.5372, 1.8758, -0.2040),
        DVec3::new(-0.4986, 0.0415, 1.0570),
    ) * xyz
}

/// The way from `p` in the direction `d` to the end of the air.
fn way(p: DVec3, d: DVec3) -> f64 {
    let b = p.dot(d);
    -b + (b * b - p.length_squared() + TOP * TOP).max(0.0).sqrt()
}

/// How much matter is on the way from `p` to the sun, or `None` when the earth is in between.
fn depth(p: DVec3, d: DVec3, steps: usize) -> Option<DVec3> {
    let b = p.dot(d);
    if b < 0.0 && p.length_squared() - b * b < EARTH * EARTH {
        return None;
    }
    let step = way(p, d) / steps as f64;
    let at = |i: usize| matter((p + d * ((i as f64 + 0.5) * step)).length() - EARTH) * step;
    Some((0..steps).map(at).sum())
}

impl Daylight {
    /// A clear day with the sun in the direction `sun`.
    pub fn new(sun: Vec3) -> Self {
        Self {
            sun,
            altitude: 100.0,
            haze: 1.0,
            ground: Rgb::linear(0.18, 0.17, 0.15),
        }
    }

    /// Sets how hazy the air is, see [`Daylight::haze`].
    pub fn haze(mut self, haze: f32) -> Self {
        self.haze = haze;
        self
    }

    fn place(&self) -> DVec3 {
        DVec3::Y * (EARTH + f64::from(self.altitude.clamp(1.0, 50_000.0)))
    }

    fn direction(&self) -> DVec3 {
        self.sun.as_dvec3().normalize_or(DVec3::Y)
    }

    /// The light of the sun on a surface that faces it, and how bright light has to be to count
    /// as 1: π for a sun at noon, as everywhere in this crate.
    fn sunlight(&self, air: &Air) -> (DVec3, f64) {
        let light = |from: DVec3| {
            depth(self.place(), from, 256).map_or(DVec3::ZERO, |depth| {
                air.rgb(std::array::from_fn(|i| {
                    air.sunlight[i] * air.through(depth, i)
                }))
            })
        };
        let luminance = light(DVec3::Y).dot(DVec3::new(0.2126, 0.7152, 0.0722));
        (
            light(self.direction()).max(DVec3::ZERO),
            PI / luminance.max(1e-12),
        )
    }

    /// The sun as a lamp. It is dark when the sun is below the horizon.
    pub fn sun(&self) -> Light {
        let (light, unit) = self.sunlight(&Air::new(f64::from(self.haze.max(0.0))));
        let light = (light * unit).as_vec3();
        let strength = light.max_element().max(1e-6);
        // Half a degree wide, as the real one.
        Light::sun(Rgb(light / strength), strength, self.sun).softness(0.0095)
    }

    /// The sky without the sun, and the ground below the horizon. It takes some milliseconds, so
    /// make it once for a sun that does not move.
    pub fn sky(&self) -> Environment {
        const WIDTH: usize = 512;
        const HEIGHT: usize = WIDTH / 2;
        const HALF: usize = 128;
        let ground = self.ground.0.element_sum() / 3.0;
        let air = Air::new(f64::from(self.haze.max(0.0))).with_echo(f64::from(ground));
        let sun = self.direction();
        let (sunlight, unit) = self.sunlight(&air);
        // The sky is the same on both sides of the sun, so half of it is enough.
        let around = |column: usize| column as f64 / (HALF - 1) as f64 * PI;
        let up = |row: usize| ((row as f64 + 0.5) / HEIGHT as f64 * PI).sin_cos();
        let (height, flat) = (sun.y, (1.0 - sun.y * sun.y).max(0.0).sqrt());
        let low = DVec3::new(flat, height, 0.0);
        let half: Vec<DVec3> = (0..HEIGHT / 2 * HALF)
            .into_par_iter()
            .map(|i| {
                let (sin, cos) = up(i / HALF);
                let (across, along) = around(i % HALF).sin_cos();
                self.scattered(
                    &air,
                    DVec3::new(sin * along, cos.max(1e-3), sin * across),
                    low,
                )
            })
            .collect();
        let mut on_ground = sunlight * height.max(0.0);
        for (i, light) in half.iter().enumerate() {
            let (sin, cos) = up(i / HALF);
            on_ground += *light * (cos * sin * (PI / HEIGHT as f64) * (2.0 * PI / HALF as f64));
        }
        let ground = self.ground.0.as_dvec3() * on_ground / PI;
        let turn = sun.z.atan2(sun.x);
        let data = (0..WIDTH * HEIGHT)
            .map(|i| {
                let uv = Vec3::new(
                    ((i % WIDTH) as f32 + 0.5) / WIDTH as f32,
                    ((i / WIDTH) as f32 + 0.5) / HEIGHT as f32,
                    0.0,
                );
                let row = i / WIDTH;
                if row >= HEIGHT / 2 {
                    return (ground * unit).max(DVec3::ZERO).as_vec3();
                }
                let dir = EnvironmentMap::dir(uv.truncate()).as_dvec3();
                let mut angle = (dir.z.atan2(dir.x) - turn).abs();
                if angle > PI {
                    angle = 2.0 * PI - angle;
                }
                let x = angle / PI * (HALF - 1) as f64;
                let left = (x as usize).min(HALF - 2);
                let at = |column: usize| half[row * HALF + column];
                let light = at(left).lerp(at(left + 1), x - left as f64);
                (light * unit).max(DVec3::ZERO).as_vec3()
            })
            .collect();
        let map = EnvironmentMap::from_linear(WIDTH, HEIGHT, data);
        Environment::map(Arc::new(map), 1.0)
    }

    /// The light that the air on the way in the direction `d` sends to the eye.
    fn scattered(&self, air: &Air, d: DVec3, sun: DVec3) -> DVec3 {
        const STEPS: usize = 32;
        const FORWARD: f64 = 0.76;
        let eye = self.place();
        let length = way(eye, d);
        let mu = d.dot(sun);
        let gas = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
        let g = FORWARD * FORWARD;
        let dust = 3.0 / (8.0 * PI) * (1.0 - g) * (1.0 + mu * mu)
            / ((2.0 + g) * (1.0 + g - 2.0 * FORWARD * mu).powf(1.5));
        let (mut before, mut light) = (DVec3::ZERO, [0.0; BANDS]);
        for i in 0..STEPS {
            // Short steps near the eye, where the air is thick.
            let edge = |i: f64| (i / STEPS as f64).powi(2) * length;
            let step = edge(i as f64 + 1.0) - edge(i as f64);
            let p = eye + d * edge(i as f64 + 0.5);
            let here = matter(p.length() - EARTH) * step;
            let again = air.light_again(p, sun);
            let toward = depth(p, sun, 16);
            for (i, light) in light.iter_mut().enumerate() {
                let mut found = air.sent(here, i) * again[i];
                if let Some(toward) = toward {
                    let sent = here.x * air.gas[i] * gas + here.y * air.dust[i] * dust;
                    found += air.through(toward, i) * sent;
                }
                *light += air.sunlight[i] * air.through(before + here * 0.5, i) * found;
            }
            before += here;
        }
        air.rgb(light)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3;

    #[test]
    fn the_sky_is_that_of_blender() {
        // The sky texture of Blender 5.3 with multiple scattering: the mean of blocks of the
        // panorama above the horizon, with the sun in the middle.
        let reference: Vec<Vec<f64>> = include_str!("../tests/reference/sky.txt")
            .lines()
            .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
            .collect();
        let mut units = Vec::new();
        for (height, limit) in [(3.0, 0.18), (20.0, 0.12), (60.0, 0.12)] {
            let up = f64::to_radians(height);
            let sun = DVec3::new(up.cos(), up.sin(), 0.0);
            let day = Daylight::new(sun.as_vec3());
            let air = Air::new(1.0).with_echo(0.3);
            let (mut found, mut expected, mut weights) = (Vec::new(), Vec::new(), Vec::new());
            for line in reference.iter().filter(|l| l[0] == height) {
                let mut sum = DVec3::ZERO;
                for k in 0..16 {
                    let row = (line[1] * 4.0 + f64::from(k / 4) + 0.5) / 64.0 * PI;
                    let turn =
                        ((line[2] * 8.0 + f64::from(k % 4) * 2.0 + 1.0) / 128.0 - 0.5) * 2.0 * PI;
                    let d = DVec3::new(row.sin() * turn.cos(), row.cos(), row.sin() * turn.sin());
                    sum += day.scattered(&air, d, sun) / 16.0;
                }
                found.push(sum);
                expected.push(DVec3::new(line[3], line[4], line[5]));
                weights.push(((line[1] * 4.0 + 2.0) / 64.0 * PI).sin());
            }
            let total = |v: &[DVec3]| -> f64 {
                v.iter()
                    .zip(&weights)
                    .map(|(v, w)| v.element_sum() * w)
                    .sum()
            };
            let unit = total(&expected) / total(&found);
            let wrong: Vec<DVec3> = found
                .iter()
                .zip(&expected)
                .map(|(a, b)| (*a * unit - *b).abs())
                .collect();
            let error = total(&wrong) / total(&expected);
            eprintln!("{height}: {error:.3}, unit {unit:.1}");
            assert!(error < limit, "{height}: {error}");
            units.push(unit);
        }
        // It is also as bright at each height of the sun.
        assert!(
            units.iter().all(|u| (u / units[1] - 1.0).abs() < 0.16),
            "{units:?}"
        );
    }

    #[test]
    fn the_sun_gets_red_and_dark_when_it_is_low() {
        let light = |height: f32| match Daylight::new(vec3(1.0, height, 0.0)).sun() {
            Light::Directional(sun) => sun.color.0 * sun.intensity,
            _ => Vec3::ZERO,
        };
        let (noon, evening) = (light(100.0), light(0.05));
        assert!((noon.y / std::f32::consts::PI - 1.0).abs() < 0.1, "{noon}");
        assert!(noon.z / noon.x > 0.65, "{noon}");
        assert!(
            evening.z / evening.x < 0.2 && evening.y < noon.y * 0.4,
            "{evening}"
        );
        assert!(light(-0.1).max_element() < 1e-3);
    }
}
