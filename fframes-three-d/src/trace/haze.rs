//! Particles: soft round balls that glow. A ray sees one by how near it passes to the middle,
//! so it looks the same from all sides, also in mirrors, and as in the rasterizer.

use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use super::bvh::{Bvh, Ray};
use super::sampler::{Distribution, basis, mis};
use crate::render::prepare::WorldSprite;

/// The sides of an octahedron: the signs of their normals.
const SIDES: [Vec3; 8] = [
    Vec3::new(1.0, 1.0, 1.0),
    Vec3::new(-1.0, 1.0, 1.0),
    Vec3::new(1.0, -1.0, 1.0),
    Vec3::new(-1.0, -1.0, 1.0),
    Vec3::new(1.0, 1.0, -1.0),
    Vec3::new(-1.0, 1.0, -1.0),
    Vec3::new(1.0, -1.0, -1.0),
    Vec3::new(-1.0, -1.0, -1.0),
];

pub(crate) struct Haze {
    pub items: Vec<WorldSprite>,
    /// The particles by power.
    pub choice: Distribution,
    bvh: Bvh,
    /// How far behind its middle a particle is found.
    pub reach: f32,
    /// Some particles take light away.
    pub dims: bool,
}

/// How bright a particle is at `x` times its radius from the middle.
fn glow(x: f32) -> f32 {
    let falloff = 1.0 - ((x - 0.3) / 0.7).clamp(0.0, 1.0);
    falloff * falloff
}

impl Haze {
    pub fn new(sprites: Vec<WorldSprite>) -> Self {
        let mut items = sprites;
        items.retain(|p| p.position.is_finite() && p.size > 0.0 && p.size.is_finite());
        Self {
            choice: Distribution::new(
                items
                    .iter()
                    .map(|p| p.color.element_sum().max(0.0) * p.size * p.size),
            ),
            bvh: Bvh::new(&[]),
            reach: items.iter().map(|p| p.size).fold(0.0, f32::max) * 2.0,
            dims: items.iter().any(|p| !p.additive),
            items,
        }
    }

    /// An octahedron around each particle, which finds it.
    pub fn triangles(&self) -> Vec<[Vec3; 3]> {
        let shell = |p: &WorldSprite| {
            // The sides touch the ball. The rest is for rounding.
            let size = p.size * 1.7321;
            let middle = p.position;
            SIDES.map(|s| {
                [
                    middle + Vec3::X * s.x * size,
                    middle + Vec3::Y * s.y * size,
                    middle + Vec3::Z * s.z * size,
                ]
            })
        };
        self.items.iter().flat_map(shell).collect()
    }

    pub fn build_bvh(&mut self) {
        self.bvh = Bvh::new(&self.triangles());
    }

    /// The particles whose middle a ray passes before `end`, with how bright they are there.
    fn met(&self, ray: &Ray, end: f32) -> Vec<(usize, f32, f32)> {
        if self.items.is_empty() {
            return Vec::new();
        }
        let ray = Ray {
            max: end + self.reach,
            ..*ray
        };
        let mut exits = Vec::new();
        self.bvh.traverse(&ray, |hit| {
            let side = SIDES[hit.triangle as usize % 8];
            if side.dot(ray.direction) > 0.0 {
                exits.push((hit.t, hit.triangle as usize / 8));
            }
            None
        });
        exits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let seen = |(_, index): (f32, usize)| {
            let p = &self.items[index];
            let to = p.position - ray.origin;
            let along = to.dot(ray.direction);
            let past = (to - ray.direction * along).length();
            let part = glow(past / p.size);
            (along > 0.0 && along < end && part > 0.0).then_some((index, along, part))
        };
        exits.into_iter().filter_map(seen).collect()
    }

    /// The light of the particles that a ray meets before `end`, and the part of the light
    /// behind them that gets through. The ray has come `travelled` meters from where it got its
    /// `density`.
    pub fn along(&self, ray: &Ray, end: f32, travelled: f32, density: f32) -> (Vec3, f32) {
        let (mut light, mut clear) = (Vec3::ZERO, 1.0);
        for (index, along, part) in self.met(ray, end) {
            let p = &self.items[index];
            let to = p.position - ray.origin;
            let past = (to - ray.direction * along).length();
            let other = self.density(index, along + travelled, past);
            light += p.color * (part * clear * mis(density, other));
            if !p.additive {
                clear *= 1.0 - part * p.opacity;
            }
        }
        (light, clear)
    }

    /// The part of the light that gets through the particles.
    pub fn clearness(&self, ray: &Ray, end: f32) -> f32 {
        if !self.dims {
            return 1.0;
        }
        let part = |(index, _, part): (usize, f32, f32)| {
            let p = &self.items[index];
            if p.additive {
                1.0
            } else {
                1.0 - part * p.opacity
            }
        };
        self.met(ray, end).into_iter().map(part).product()
    }

    /// A direction to a particle, the distance to its middle along it, its light and the
    /// density. `None` where there is nothing to see.
    pub fn sample(&self, from: Vec3, which: f32, u: Vec2) -> Option<(Vec3, f32, Vec3, f32)> {
        let (index, _, _) = self.choice.sample(which);
        let p = &self.items[index];
        let to = p.position - from;
        let distance = to.length();
        if distance < 1e-6 {
            return None;
        }
        // A point on the disk that faces `from`.
        let axis = to / distance;
        let (t, b) = basis(axis);
        let (sin, cos) = (u.y * TAU).sin_cos();
        let radius = u.x.sqrt() * p.size;
        let direction = (to + (t * cos + b * sin) * radius).normalize();
        let along = to.dot(direction);
        let past = (to - direction * along).length();
        let density = self.density(index, along, past);
        let light = p.color * glow(past / p.size);
        (density > 0.0).then_some((direction, along, light, density))
    }

    /// The density of [`Haze::sample`] for a ray that passes the middle at `past` after
    /// `along`.
    fn density(&self, index: usize, along: f32, past: f32) -> f32 {
        let size = self.items[index].size;
        let distance2 = along * along + past * past;
        let distance = distance2.sqrt();
        if along <= 1e-6 * distance || distance * past > size * along {
            return 0.0;
        }
        // Where the ray meets the disk, and the slope of the ray there.
        let far = distance2 / along;
        let cos = along / distance;
        let chance = if self.choice.is_empty() {
            0.0
        } else {
            self.choice.probability(index)
        };
        chance / (PI * size * size) * far * far / cos
    }
}
