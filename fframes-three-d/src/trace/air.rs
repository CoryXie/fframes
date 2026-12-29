//! Air that catches light. Light meets something in it at random distances and goes on in
//! another direction.

use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use super::sampler::basis;
use crate::Air;
use crate::render::prepare::{LightInfo, LightKind};

/// Below this, `1 - exp(-x)` is too rough.
const THIN: f32 = 1e-3;

/// The part of a ray before `end` that is in the air.
pub(crate) fn inside(air: &Air, origin: Vec3, direction: Vec3, end: f32) -> Option<(f32, f32)> {
    if air.density <= 0.0 {
        return None;
    }
    let inverse = direction.recip();
    let a = (air.bounds.min - origin) * inverse;
    let b = (air.bounds.max - origin) * inverse;
    let near = a.min(b).max_element().max(0.0);
    let far = a.max(b).min_element().min(end);
    (near < far).then_some((near, far))
}

/// The part of the light that gets through the air.
pub(crate) fn clearness(air: &Air, origin: Vec3, direction: Vec3, end: f32) -> f32 {
    inside(air, origin, direction, end).map_or(1.0, |(a, b)| (-air.density * (b - a)).exp())
}

/// How far light goes in the air before it meets something.
pub(crate) fn free_way(air: &Air, u: f32) -> f32 {
    -(1.0 - u).ln() / air.density
}

fn place(light: &LightInfo) -> Option<Vec3> {
    match light.kind {
        LightKind::Point { position, .. } | LightKind::Spot { position, .. } => Some(position),
        LightKind::Directional { .. } => None,
    }
}

/// The angles at which a lamp sees the ends of a part of a ray, its distance to the ray, and
/// where on the ray it is nearest (Kulla and Fajardo 2012).
fn angles(lamp: Vec3, origin: Vec3, direction: Vec3, (a, b): (f32, f32)) -> (f32, f32, f32, f32) {
    let to = lamp - origin;
    let nearest = to.dot(direction);
    let height = (to - direction * nearest).length().max(1e-4);
    let at = |t: f32| ((t - nearest) / height).atan();
    (at(a), at(b), height, nearest)
}

/// A place in the part `(a, b)` of a ray to look for light, and its density. It is near a lamp
/// or where little air is in front of it.
pub(crate) fn sample(
    air: &Air,
    lights: &[LightInfo],
    origin: Vec3,
    direction: Vec3,
    (a, b): (f32, f32),
    u: Vec2,
) -> (f32, f32) {
    let lamps = lights.iter().filter_map(place).count();
    let length = b - a;
    let all = 1.0 - (-air.density * length).exp();
    let thin = air.density * length < THIN;
    let near_lamps = if lamps > 0 { 0.5 } else { 0.0 };
    let t = if u.y >= near_lamps {
        if thin {
            a + u.x * length
        } else {
            a - (1.0 - u.x * all).ln() / air.density
        }
    } else {
        let which = ((u.y / near_lamps * lamps as f32) as usize).min(lamps - 1);
        let lamp = lights.iter().filter_map(place).nth(which);
        let (from, to, height, nearest) = angles(lamp.unwrap_or(origin), origin, direction, (a, b));
        nearest + height * (from + (to - from) * u.x).tan()
    }
    .clamp(a, b);
    let mut density = if thin {
        1.0 / length
    } else {
        air.density * (-air.density * (t - a)).exp() / all
    } * (1.0 - near_lamps);
    for lamp in lights.iter().filter_map(place) {
        let (from, to, height, nearest) = angles(lamp, origin, direction, (a, b));
        let away = t - nearest;
        density += near_lamps / lamps as f32 * height
            / ((to - from).max(1e-6) * (height * height + away * away));
    }
    (t, density)
}

/// The part of the light that goes on at an angle with the cosine `cos` (Henyey and Greenstein
/// 1941), which is also the density of [`turn`].
pub(crate) fn phase(air: &Air, cos: f32) -> f32 {
    let g = air.forward.clamp(-0.99, 0.99);
    let d = (1.0 + g * g - 2.0 * g * cos).max(1e-6);
    (1.0 - g * g) / (4.0 * PI * d * d.sqrt())
}

/// The next direction of light that came in `direction`.
pub(crate) fn turn(air: &Air, direction: Vec3, u: Vec2) -> Vec3 {
    let g = air.forward.clamp(-0.99, 0.99);
    let cos = if g.abs() < 1e-3 {
        1.0 - 2.0 * u.x
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let (t, b) = basis(direction);
    t * (sin * (TAU * u.y).cos()) + b * (sin * (TAU * u.y).sin()) + direction * cos
}

#[cfg(test)]
mod tests {
    use super::super::sampler::Rng;
    use super::*;
    use crate::vec3;

    #[test]
    fn turns_follow_the_phase() {
        for forward in [-0.4, 0.0, 0.8] {
            let air = Air::new(1.0, Vec3::splat(-1.0), Vec3::ONE).forward(forward);
            let n = 20_000;
            let axis = vec3(0.6, 0.0, 0.8);
            let (mut mean, mut all) = (0.0, 0.0);
            for i in 0..n {
                let mut rng = Rng::new(3, i, 0);
                mean += turn(&air, axis, rng.next2()).dot(axis) / n as f32;
                all += phase(&air, 1.0 - 2.0 * rng.next()) * 4.0 * PI / n as f32;
            }
            assert!((mean - forward).abs() < 0.01, "{mean} {forward}");
            assert!((all - 1.0).abs() < 0.02, "{all}");
        }
    }

    #[test]
    fn places_have_their_density() {
        let lamp = |position| LightInfo {
            color: Vec3::ONE,
            kind: LightKind::Point {
                position,
                distance: 0.0,
                decay: 2.0,
                radius: 0.0,
            },
        };
        let lamps = [lamp(vec3(1.0, 0.3, 0.0)), lamp(vec3(3.0, -1.0, 0.5))];
        for (density, lights) in [(0.5, &lamps[..]), (1e-5, &lamps[..]), (2.0, &[])] {
            let air = Air::new(density, Vec3::splat(-9.0), Vec3::splat(9.0));
            let (a, b) = (0.5, 4.0);
            // The mean of 1 / density is the length, and that of t / density its integral.
            let (mut length, mut moment) = (0.0, 0.0);
            for i in 0..20_000 {
                let u = Rng::new(5, i, 0).next2();
                let (t, p) = sample(&air, lights, Vec3::ZERO, Vec3::X, (a, b), u);
                length += 1.0 / p / 20_000.0;
                moment += t / p / 20_000.0;
            }
            assert!((length / (b - a) - 1.0).abs() < 0.02, "{length}");
            assert!((moment / ((b * b - a * a) / 2.0) - 1.0).abs() < 0.02);
        }
    }
}
