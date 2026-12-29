//! Waves on water.

use glam::Vec2;

/// Waves for [`Geometry::water`](crate::Geometry::water): many small ones from about the same
/// side, each with the speed that it has in deep water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Waves {
    /// How high the water rises above its mean on average, in meters. Real waves are up to a
    /// twentieth of their length high.
    pub height: f32,
    /// The length of the longest waves in meters.
    pub length: f32,
    /// Where the waves go, as an angle around the Y axis in radians. 0 is toward +X.
    pub direction: f32,
    /// How much the directions differ: 0 for a swell, 1 for a pool with waves from all sides.
    pub spread: f32,
    /// Another number gives other waves.
    pub seed: u32,
}

/// One wave: its direction times its wave number, its height, speed and start.
pub(crate) struct Part {
    along: Vec2,
    height: f32,
    speed: f32,
    start: f32,
}

const PARTS: u32 = 48;
const GRAVITY: f32 = 9.81;
/// The surface tension of water divided by its density. It makes small ripples fast.
const TENSION: f32 = 7.3e-5;

impl Waves {
    /// Ripples of up to 60 cm from all sides, for a pool or a bath.
    pub fn ripples(height: f32) -> Self {
        Self {
            height,
            length: 0.6,
            direction: 0.0,
            spread: 1.0,
            seed: 0,
        }
    }

    /// Waves of up to `length` meters that go in one direction, for a lake or the sea.
    pub fn swell(height: f32, length: f32) -> Self {
        Self {
            height,
            length,
            direction: 0.0,
            spread: 0.35,
            seed: 0,
        }
    }

    /// Sets the direction, see [`Waves::direction`].
    pub fn direction(mut self, radians: f32) -> Self {
        self.direction = radians;
        self
    }

    /// Sets the seed, see [`Waves::seed`].
    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    pub(crate) fn parts(&self) -> Vec<Part> {
        use std::f32::consts::{PI, TAU};
        let random = |i: u32, k: u32| {
            let x = crate::trace::hash(self.seed ^ crate::trace::hash(i * 4 + k));
            (x >> 8) as f32 / 16_777_216.0
        };
        let mut parts: Vec<Part> = (0..PARTS)
            .map(|i| {
                // From the full length down to a twelfth. Shorter waves are lower.
                let part = (i as f32 + random(i, 0)) / PARTS as f32;
                let length = self.length.max(1e-3) * 12f32.powf(-part);
                let k = TAU / length;
                let turn = (random(i, 1) * 2.0 - 1.0) * PI * self.spread.clamp(0.0, 1.0);
                let (sin, cos) = (self.direction + turn).sin_cos();
                Part {
                    along: Vec2::new(cos, -sin) * k,
                    height: length.powf(1.3),
                    speed: (GRAVITY * k + TENSION * k * k * k).sqrt(),
                    start: random(i, 2) * TAU,
                }
            })
            .collect();
        // The mean square of a sum of sines is half of the sum of their squares.
        let power: f32 = parts.iter().map(|p| p.height * p.height * 0.5).sum();
        for part in &mut parts {
            part.height *= self.height / power.sqrt();
        }
        parts
    }
}

/// The height at a point, and its slope along X and Z.
pub(crate) fn surface(parts: &[Part], x: f32, z: f32, time: f32) -> (f32, Vec2) {
    let (mut height, mut slope) = (0.0, Vec2::ZERO);
    for part in parts {
        let phase = part.along.dot(Vec2::new(x, z)) - part.speed * time + part.start;
        let (sin, cos) = phase.sin_cos();
        height += part.height * sin;
        slope += part.along * (part.height * cos);
    }
    (height, slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_have_their_height_and_slope() {
        let parts = Waves::ripples(0.02).parts();
        let mut power = 0.0;
        for i in 0..10_000 {
            let (x, z) = ((i % 100) as f32 * 0.173, (i / 100) as f32 * 0.191);
            let (height, slope) = surface(&parts, x, z, 3.0);
            power += height * height / 10_000.0;
            let step = 1e-3;
            let ahead = surface(&parts, x + step, z, 3.0).0;
            let behind = surface(&parts, x - step, z, 3.0).0;
            assert!(((ahead - behind) / (2.0 * step) - slope.x).abs() < 0.01);
        }
        assert!((power.sqrt() / 0.02 - 1.0).abs() < 0.1, "{}", power.sqrt());
    }

    #[test]
    fn waves_go_in_their_direction() {
        // A long wave moves by its speed: sqrt(g · length / 2π).
        let mut waves = Waves::swell(0.1, 10.0);
        waves.spread = 0.0;
        for part in waves.parts() {
            assert!(part.along.x > 0.0 && part.along.y.abs() < 1e-3);
            let length = std::f32::consts::TAU / part.along.x;
            let speed = part.speed / part.along.x;
            let deep = (9.81 * length / std::f32::consts::TAU).sqrt();
            assert!((speed / deep - 1.0).abs() < 0.01, "{speed} {deep}");
        }
    }
}
