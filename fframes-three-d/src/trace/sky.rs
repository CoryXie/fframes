//! The light from outside the scene, and how to find its bright parts.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use super::sampler::Distribution;
use crate::environment::rotate_y;
use crate::render::prepare::Lights;
use crate::{Environment, EnvironmentMap, Scene};

pub(crate) const WIDTH: usize = 512;
pub(crate) const HEIGHT: usize = WIDTH / 2;

/// The environment together with the ambient and hemisphere lights, which are a plain sky.
pub(crate) struct Sky<'s> {
    environment: &'s Environment,
    baked: Option<Arc<EnvironmentMap>>,
    /// The ambient light at the horizon, and what the direction up adds to it.
    pub ambient: (Vec3, Vec3),
    /// The power of each row of a grid over the panorama, and of the cells of each row.
    rows: Distribution,
    cells: Vec<Distribution>,
}

impl<'s> Sky<'s> {
    pub fn new(scene: &'s Scene, lights: &Lights) -> Self {
        let mut ambient = (lights.ambient / PI, Vec3::ZERO);
        if let Some((sky, ground)) = lights.hemisphere {
            // A slope of 1.5 over the sky gives a surface the light that depends on its
            // normal as in the rasterizer.
            ambient.0 += (sky + ground) / (2.0 * PI);
            ambient.1 = (sky - ground) * (0.75 / PI);
        }
        let mut sky = Self {
            environment: &scene.environment,
            baked: scene.environment.baked(),
            ambient,
            rows: Distribution::default(),
            cells: Vec::new(),
        };
        if !matches!(scene.environment, Environment::None) {
            let power: Vec<f32> = (0..WIDTH * HEIGHT)
                .into_par_iter()
                .map(|i| {
                    let at = |dx: f32, dy: f32| {
                        let uv = Vec2::new((i % WIDTH) as f32 + dx, (i / WIDTH) as f32 + dy);
                        sky.radiance(EnvironmentMap::dir(uv * cell_size()))
                    };
                    let points = [
                        at(0.25, 0.25),
                        at(0.75, 0.25),
                        at(0.25, 0.75),
                        at(0.75, 0.75),
                    ];
                    points.iter().map(|c| c.element_sum()).sum::<f32>() * solid_angle(i)
                })
                .collect();
            sky.cells = power
                .chunks(WIDTH)
                .map(|row| Distribution::new(row.iter().copied()))
                .collect();
            sky.rows = Distribution::new(sky.cells.iter().map(|row| row.total));
        }
        sky
    }

    /// The light that arrives from `dir`.
    pub fn radiance(&self, dir: Vec3) -> Vec3 {
        let environment = match (self.environment, &self.baked) {
            (Environment::Studio(studio), Some(map)) => {
                map.sample(rotate_y(dir, -studio.rotation), 0.0) * studio.intensity
            }
            (environment, _) => environment.radiance(dir, 0.0),
        };
        environment + (self.ambient.0 + self.ambient.1 * dir.y).max(Vec3::ZERO)
    }

    /// The light from `dir` as a background out of focus.
    pub fn blurred(&self, dir: Vec3, blur: f32) -> Vec3 {
        match (self.environment, &self.baked) {
            (Environment::Studio(studio), Some(map)) => {
                map.sample(rotate_y(dir, -studio.rotation), blur) * studio.intensity
            }
            (environment, _) => environment.radiance(dir, blur),
        }
    }

    /// The brightness of the panorama and its rotation around Y.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn placement(&self) -> (f32, f32) {
        match self.environment {
            Environment::None => (0.0, 0.0),
            Environment::Studio(studio) => (studio.intensity, studio.rotation),
            Environment::Map {
                intensity,
                rotation,
                ..
            } => (*intensity, *rotation),
        }
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    fn map(&self) -> Option<&EnvironmentMap> {
        match self.environment {
            Environment::Map { map, .. } => Some(map),
            _ => self.baked.as_deref(),
        }
    }

    /// The width, the height and the texels of the panorama without its placement.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn panorama(&self) -> Option<(usize, usize, &[Vec3])> {
        self.map()?.levels().next()
    }

    /// The panorama without its placement, out of focus.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn panorama_blurred(&self, dir: Vec3, blur: f32) -> Vec3 {
        self.map().map_or(Vec3::ZERO, |map| map.sample(dir, blur))
    }

    /// The probability and the running sum of the rows, then of the cells of each row.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub fn cell_table(&self) -> Vec<Vec2> {
        if !self.is_sampled() {
            return Vec::new();
        }
        let mut table = self.rows.table(HEIGHT);
        for row in &self.cells {
            table.extend(row.table(WIDTH));
        }
        table
    }

    /// Whether [`Sky::sample`] works. A plain sky has no bright parts to look for.
    pub fn is_sampled(&self) -> bool {
        !self.rows.is_empty()
    }

    /// A direction to a bright part of the sky and its density over the solid angle.
    pub fn sample(&self, u: Vec2) -> (Vec3, f32) {
        let (row, p_row, y) = self.rows.sample(u.y);
        let (column, p, x) = self.cells[row].sample(u.x);
        let uv = Vec2::new(column as f32 + x, row as f32 + y) * cell_size();
        let dir = EnvironmentMap::dir(uv);
        (dir, p_row * p / local_solid_angle(uv.y))
    }

    /// The density with which [`Sky::sample`] picks `dir`.
    pub fn density(&self, dir: Vec3) -> f32 {
        if self.rows.is_empty() {
            return 0.0;
        }
        let uv = EnvironmentMap::uv(dir);
        let x = ((uv.x * WIDTH as f32) as usize).min(WIDTH - 1);
        let y = ((uv.y * HEIGHT as f32) as usize).min(HEIGHT - 1);
        let row = self.rows.probability(y);
        if row <= 0.0 {
            return 0.0;
        }
        row * self.cells[y].probability(x) / local_solid_angle(uv.y)
    }
}

fn cell_size() -> Vec2 {
    Vec2::new(1.0 / WIDTH as f32, 1.0 / HEIGHT as f32)
}

/// The solid angle of a cell if all of it were at the height `v` of the panorama.
fn local_solid_angle(v: f32) -> f32 {
    ((v * PI).sin() * (TAU / WIDTH as f32) * (PI / HEIGHT as f32)).max(1e-12)
}

fn solid_angle(cell: usize) -> f32 {
    local_solid_angle(((cell / WIDTH) as f32 + 0.5) / HEIGHT as f32)
}

#[cfg(test)]
mod tests {
    use super::super::sampler::{Rng, UNIFORM_SPHERE, sphere};
    use super::*;

    #[test]
    fn samples_of_the_sky_follow_their_density() {
        let scene = Scene::new().environment(Environment::studio().rotated(0.7));
        let sky = Sky::new(&scene, &Lights::default());
        let count = 400_000;
        let mut different = 0;
        let (mut found, mut uniform, mut total) = (Vec3::ZERO, Vec3::ZERO, 0.0);
        for i in 0..count {
            let mut rng = Rng::new(5, i as u32, 0);
            let (dir, p) = sky.sample(rng.next2());
            // Rounding can move a direction into the next cell.
            different += usize::from((sky.density(dir) / p - 1.0).abs() > 0.01);
            found += sky.radiance(dir) / p;
            let dir = sphere(rng.next2());
            uniform += sky.radiance(dir) / UNIFORM_SPHERE;
            total += sky.density(dir) / UNIFORM_SPHERE;
        }
        assert!(different < count / 200, "{different}");
        let n = count as f32;
        assert!(((found - uniform) / uniform).abs().max_element() < 0.01);
        assert!((total / n - 1.0).abs() < 0.02, "{}", total / n);
    }
}
