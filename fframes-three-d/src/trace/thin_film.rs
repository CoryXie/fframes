//! The colors of a film that is about as thick as a wave of light is long: soap, oil, the oxide
//! on hot steel. Light from the front of the film and light from its back add up or cancel out,
//! which depends on the color (Belcour and Barla 2017).

use std::f32::consts::TAU;

use glam::{Vec3, Vec4, vec3, vec4};

/// The part of each color that a film reflects. `cos` is that of the angle outside of the film,
/// where the refractive index is 1, `thickness` is in nanometers and `film` is its refractive
/// index. The matter below has the refractive index `base` for each color, and `dark` tells how
/// fast light gets lost in it, which is the imaginary part of the index.
pub(crate) fn reflectance(cos: f32, thickness: f32, film: f32, base: Vec3, dark: Vec3) -> Vec3 {
    let c0 = cos.clamp(1e-4, 1.0);
    let flat = 1.0 - c0 * c0;
    let c1 = (1.0 - flat / (film * film)).max(1e-6).sqrt();
    // The index of the base times the cosine in it, a complex number.
    let square = (base * base - dark * dark, 2.0 * base * dark);
    let (a, b) = (square.0 - flat, square.1);
    let size = (a * a + b * b).powf(0.5);
    let root = |v: Vec3| (v * 0.5).max(Vec3::ZERO).powf(0.5);
    let below = (root(size + a), root(size - a));
    let way = 2.0 * film * thickness * c1;
    let waves = [waves(way), waves(2.0 * way), waves(3.0 * way)];
    // The waves that swing across the plane of the light, and those that swing in it.
    let front = film * c1;
    let across = part(
        (c0 - front) / (c0 + front),
        (front - below.0, -below.1),
        (front + below.0, below.1),
        &waves,
    );
    let along = part(
        (film * c0 - c1) / (film * c0 + c1),
        (
            square.0 * c1 - film * below.0,
            square.1 * c1 - film * below.1,
        ),
        (
            square.0 * c1 + film * below.0,
            square.1 * c1 + film * below.1,
        ),
        &waves,
    );
    ((across + along) * 0.5).clamp(Vec3::ZERO, Vec3::ONE)
}

/// The part of the light that the two sides of the film reflect together. The front reflects the
/// part `front` of the wave, and the back `up / down`, which is complex.
fn part(front: f32, up: (Vec3, Vec3), down: (Vec3, Vec3), waves: &[(Vec3, Vec3); 3]) -> Vec3 {
    let size = (down.0 * down.0 + down.1 * down.1).max(Vec3::splat(1e-12));
    // The product of both, with the other sign.
    let x = (up.0 * down.0 + up.1 * down.1) / size * -front;
    let y = (up.1 * down.0 - up.0 * down.1) / size * -front;
    let back = (up.0 * up.0 + up.1 * up.1) / size;
    let front = front * front;
    let lost = (1.0 - front) * (1.0 - back) / (1.0 - front * back).max(Vec3::splat(1e-6));
    // Light that goes to and fro in the film once, twice and three times.
    let (mut a, mut b) = (x, y);
    let mut swing = Vec3::ZERO;
    for (even, odd) in waves {
        swing += a * even - b * odd;
        (a, b) = (a * x - b * y, a * y + b * x);
    }
    1.0 - lost * (1.0 + 2.0 * swing)
}

/// The means of the cosine and of the sine of the waves that make up red, green and blue in
/// daylight, after a way of `nanometers`. A sum of bells that was fitted to the eye and to sRGB.
fn waves(nanometers: f32) -> (Vec3, Vec3) {
    const WEIGHTS: [Vec4; 3] = [
        vec4(0.303_73, 1.297_46, 0.099_97, -0.701_16),
        vec4(0.168_91, -0.112_39, 1.082_54, -0.139_06),
        vec4(-0.047_87, 1.188_35, 0.008_13, -0.148_61),
    ];
    const PLACES: [Vec4; 3] = [
        vec4(1.755_43, 1.641_42, 2.275_75, 1.897_16),
        vec4(1.967_67, 1.613_69, 1.841_29, 2.248_3),
        vec4(2.428_75, 2.220_61, 1.869_48, 1.820_76),
    ];
    const WIDTHS: [Vec4; 3] = [
        vec4(0.046_43, 0.067_11, 0.082_58, 0.124_62),
        vec4(0.178_58, 0.051_31, 0.104_24, 0.092_23),
        vec4(0.052_19, 0.116_79, 0.03, 0.111_97),
    ];
    let x = nanometers * 1e-3 * TAU;
    let (mut even, mut odd) = (Vec3::ZERO, Vec3::ZERO);
    for i in 0..3 {
        let width = WIDTHS[i] * x;
        let bells = WEIGHTS[i] * (-0.5 * width * width).exp();
        let turn = PLACES[i] * x;
        even[i] = bells.dot(turn.map(f32::cos));
        odd[i] = bells.dot(turn.map(f32::sin));
    }
    (even, odd)
}

/// The refractive index that reflects the part `f0` of light straight on.
pub(crate) fn ior_of(f0: f32) -> f32 {
    let root = f0.clamp(0.0, 0.999).sqrt();
    (1.0 + root) / (1.0 - root)
}

/// The complex refractive index of a metal with the color `f0`, whose reflections get white at
/// flat angles as those of [`Material`](crate::Material) do (Gulbrandsen 2014).
pub(crate) fn metal(f0: Vec3) -> (Vec3, Vec3) {
    let r = f0.clamp(Vec3::ZERO, Vec3::splat(0.999));
    let root = r.powf(0.5);
    let edge = r + (1.0 - r) * (6.0f32 / 7.0).powi(5);
    let most = (1.0 + root) / (1.0 - root);
    let n = most + ((1.0 - r) / (1.0 + r) - most) * edge;
    let square = |v: Vec3| v * v;
    let k = ((r * square(n + 1.0) - square(n - 1.0)) / (1.0 - r)).max(Vec3::ZERO);
    (n, k.powf(0.5))
}

/// The refractive index at a wavelength in nanometers, for one of `ior` in yellow light. `spread`
/// is 20 divided by the Abbe number, as in glTF.
pub(crate) fn dispersed(ior: f32, spread: f32, wavelength: f32) -> f32 {
    let bend = 523_655.0 / (wavelength * wavelength) - 1.5168;
    (ior + (ior - 1.0) * spread * 0.05 * bend).max(1.0)
}

/// A wavelength in nanometers for the random number `u`, most often where the eye sees well, and
/// the color of white light that has only this wavelength. Its mean is white. No screen can show
/// it, so one of its colors can be negative.
pub(crate) fn split(u: f32) -> (f32, Vec3) {
    let w = 538.0 - 138.888_89 * (0.856_910_6 - 1.827_502 * u).atanh();
    let density = 0.003_939_804 / (0.0072 * (w - 538.0)).cosh().powi(2);
    (w, color(w) / density)
}

/// The part of red, green and blue in daylight for each nanometer.
fn color(w: f32) -> Vec3 {
    matching(w) * ((560.0 / w).powi(5) / ((2212.18 / w).exp() - 1.0))
}

/// How red, green and blue light of a wavelength looks to the eye (Wyman 2013).
pub(crate) fn matching(w: f32) -> Vec3 {
    let bell = |weight: f32, place: f32, left: f32, right: f32| {
        let width = if w < place { left } else { right };
        weight * (-0.5 * ((w - place) / width).powi(2)).exp()
    };
    let x = bell(1.056, 599.8, 37.9, 31.0) + bell(0.362, 442.0, 16.0, 26.7)
        - bell(0.065, 501.1, 20.4, 26.2);
    let y = bell(0.821, 568.8, 46.9, 40.5) + bell(0.286, 530.9, 16.3, 31.1);
    let z = bell(1.217, 437.0, 11.8, 36.0) + bell(0.681, 459.0, 26.0, 13.8);
    let red = 1.491_3 * x - 0.707_4 * y - 0.229_4 * z;
    let green = -0.472_2 * x + 0.914 * y + 0.020_25 * z;
    let blue = 0.025_78 * x - 0.094_53 * y + 0.489_8 * z;
    vec3(red, green, blue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    type Complex = (f64, f64);
    fn times(a: Complex, b: Complex) -> Complex {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }
    fn over(a: Complex, b: Complex) -> Complex {
        let size = b.0 * b.0 + b.1 * b.1;
        let up = times(a, (b.0, -b.1));
        (up.0 / size, up.1 / size)
    }
    fn plus(a: Complex, b: Complex, by: f64) -> Complex {
        (a.0 + b.0 * by, a.1 + b.1 * by)
    }

    /// The part of light of one wavelength that the film reflects (Airy 1833).
    fn airy(cos: f64, thickness: f64, film: f64, base: Complex, wavelength: f64) -> f64 {
        let flat = 1.0 - cos * cos;
        let c1 = (1.0 - flat / film / film).sqrt();
        let square = times(base, base);
        let below = {
            let (a, b) = (square.0 - flat, square.1);
            let size = a.hypot(b);
            (
                f64::midpoint(size, a).sqrt(),
                f64::midpoint(size, -a).max(0.0).sqrt(),
            )
        };
        let phase = 4.0 * PI * film * thickness * c1 / wavelength;
        let part = |a: f64, b: Complex| {
            let b = times(b, (phase.cos(), phase.sin()));
            let all = over(plus((a, 0.0), b, 1.0), plus((1.0, 0.0), b, a));
            all.0 * all.0 + all.1 * all.1
        };
        let front = (film * c1, 0.0);
        let across = part(
            (cos - film * c1) / (cos + film * c1),
            over(plus(front, below, -1.0), plus(front, below, 1.0)),
        );
        let wide = (square.0 * c1, square.1 * c1);
        let along = part(
            (film * cos - c1) / (film * cos + c1),
            over(plus(wide, below, -film), plus(wide, below, film)),
        );
        f64::midpoint(across, along)
    }

    #[test]
    fn films_have_the_colors_of_the_sum_of_all_waves() {
        let bases = [
            (1.33, (1.5, 0.0)),
            (1.33, (1.0, 0.0)),
            (1.8, (1.5, 0.0)),
            // Steel and gold.
            (2.2, (2.9, 3.0)),
            (1.8, (0.4, 2.8)),
        ];
        for (film, base) in bases {
            // Metals reflect more light to and fro in the film than the sum follows.
            let limit = if base.1 > 0.0 { 0.04 } else { 0.02 };
            for thickness in [0.0, 80.0, 250.0, 420.0, 700.0, 1500.0] {
                for cos in [0.3, 0.7, 1.0] {
                    let (mut sum, mut all) = (glam::DVec3::ZERO, glam::DVec3::ZERO);
                    for wavelength in 380..=780 {
                        let w = f64::from(wavelength);
                        let color = color(w as f32).as_dvec3();
                        sum += color * airy(cos, thickness, film, base, w);
                        all += color;
                    }
                    let expected = (sum / all).as_vec3().clamp(Vec3::ZERO, Vec3::ONE);
                    let found = reflectance(
                        cos as f32,
                        thickness as f32,
                        film as f32,
                        Vec3::splat(base.0 as f32),
                        Vec3::splat(base.1 as f32),
                    );
                    assert!(
                        (found - expected).abs().max_element() < limit,
                        "{film} on {base:?}, {thickness} nm at {cos}: {found} {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_film_like_its_base_is_not_there() {
        for cos in [0.2, 0.6, 1.0] {
            let found = reflectance(cos, 500.0, 1.5, Vec3::splat(1.5), Vec3::ZERO);
            let plain = super::super::bsdf::fresnel(cos, 1.5);
            assert!(
                (found - plain).abs().max_element() < 1e-3,
                "{found} {plain}"
            );
        }
    }

    #[test]
    fn metals_keep_their_color() {
        let f0 = vec3(0.95, 0.6, 0.2);
        let (n, k) = metal(f0);
        let up = (n - 1.0) * (n - 1.0) + k * k;
        let down = (n + 1.0) * (n + 1.0) + k * k;
        assert!((up / down - f0).abs().max_element() < 1e-4);
    }

    #[test]
    fn all_wavelengths_together_are_white() {
        let sum: Vec3 = (0..10_000).map(|i| split((i as f32 + 0.5) * 1e-4).1).sum();
        assert!((sum * 1e-4 - 1.0).abs().max_element() < 0.003, "{sum}");
    }

    #[test]
    fn blue_light_bends_more_than_red() {
        let ior = |w: f32| dispersed(1.5, 20.0 / 50.0, w);
        assert!((ior(587.56) - 1.5).abs() < 1e-4);
        // The definition of the Abbe number.
        let abbe = (ior(587.56) - 1.0) / (ior(486.13) - ior(656.27));
        assert!((abbe - 50.0).abs() < 1.0, "{abbe}");
    }
}
