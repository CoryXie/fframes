//! The sun, bulbs and spotlights: how surfaces find them, and how paths meet them.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

use super::sampler::{basis, cone};
use crate::math::smoothstep;
use crate::render::prepare::{LightInfo, LightKind};
use crate::render::shade::attenuation;

/// A lamp as seen from one point: a round part of the sky with an even light.
pub(crate) struct View {
    direction: Vec3,
    /// The distance to its middle.
    pub distance: f32,
    /// 1 minus the cosine of half its angle. 0 for a lamp without a size.
    height: f32,
    /// The light that arrives from all of it together.
    pub color: Vec3,
}

/// The height of a cone with the sine `sin` of half its angle.
fn height(sin: f32) -> f32 {
    let sin2 = (sin * sin).min(1.0);
    // Exact for small angles, where 1 - cos would round to 0.
    sin2 / (1.0 + (1.0 - sin2).sqrt())
}

/// The height of the cone of a sun with the width `angle` in the sky.
pub(crate) fn sun_height(angle: f32) -> f32 {
    height((angle * 0.5).clamp(0.0, 1.5).sin())
}

impl View {
    pub fn new(light: &LightInfo, from: Vec3) -> Self {
        let bulb = |position: Vec3, radius: f32, cutoff: f32, decay: f32| {
            let to = position - from;
            let distance = to.length();
            View {
                direction: to / distance.max(1e-6),
                distance,
                height: if radius < distance {
                    height(radius / distance.max(1e-6))
                } else {
                    0.0
                },
                color: light.color * attenuation(distance, cutoff, decay),
            }
        };
        match &light.kind {
            LightKind::Directional {
                direction, angle, ..
            } => View {
                direction: -*direction,
                distance: f32::INFINITY,
                height: sun_height(*angle),
                color: light.color,
            },
            LightKind::Point {
                position,
                distance,
                decay,
                radius,
            } => bulb(*position, *radius, *distance, *decay),
            LightKind::Spot {
                position,
                direction,
                distance,
                decay,
                cos_outer,
                cos_inner,
                radius,
            } => {
                let mut view = bulb(*position, *radius, *distance, *decay);
                let cos = (-view.direction).dot(*direction);
                view.color *= smoothstep(*cos_outer, *cos_inner, cos);
                view
            }
        }
    }

    /// A direction to the lamp.
    pub fn sample(&self, u: Vec2) -> Vec3 {
        let (t, b) = basis(self.direction);
        let d = cone(u, self.height);
        t * d.x + b * d.y + self.direction * d.z
    }

    /// The density of [`View::sample`], infinite for a lamp without a size.
    pub fn density(&self) -> f32 {
        1.0 / (TAU * self.height)
    }

    /// Whether a ray in `direction` meets the lamp.
    pub fn is_met(&self, direction: Vec3) -> bool {
        self.height > 0.0 && (direction - self.direction).length_squared() < 2.0 * self.height
    }
}

#[cfg(test)]
mod tests {
    use super::super::sampler::Rng;
    use super::*;
    use crate::vec3;

    #[test]
    fn samples_meet_the_lamp_and_nothing_else_does() {
        let kinds = [
            LightKind::Directional {
                direction: vec3(0.6, -0.8, 0.0),
                shadow: None,
                angle: 0.53f32.to_radians(),
            },
            LightKind::Point {
                position: vec3(3.0, 1.0, 2.0),
                distance: 0.0,
                decay: 2.0,
                radius: 0.4,
            },
        ];
        for kind in kinds {
            let light = LightInfo {
                color: Vec3::ONE,
                kind,
            };
            let view = View::new(&light, Vec3::ZERO);
            for i in 0..1000 {
                let direction = view.sample(Rng::new(1, i, 0).next2());
                assert!((direction.length() - 1.0).abs() < 1e-5);
                // Rounding matters at the rim of the sun.
                let inside = view.direction.lerp(direction, 0.98).normalize();
                assert!(view.is_met(inside));
            }
            let (t, _) = basis(view.direction);
            let sin = (view.height * (2.0 - view.height)).sqrt();
            assert!(!view.is_met((view.direction + t * sin * 1.1).normalize()));
        }
    }
}
