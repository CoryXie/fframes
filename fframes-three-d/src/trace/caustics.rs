//! Light that suns, bulbs and spots send through clear glass and water: the bright patterns on
//! the ground. A path from the camera hardly ever finds a small lamp through a lens, so photons
//! go the other way, and the surfaces collect them where they land (Jensen 1996).

use std::f32::consts::PI;

use glam::{IVec3, Vec3};
use rayon::prelude::*;

use super::sampler::{Distribution, Rng, basis, hash};
use super::{Lens, Point, Tracer, View, offset, pane};
use crate::render::prepare::World;
use crate::{Blending, Material, MaterialValue, Shading};

/// The number of photons in the air at a time. A power of two spreads them evenly.
pub(crate) const PHOTONS: u32 = 1 << 18;
/// New photons come after this number of samples.
pub(crate) const REFRESH: u32 = 16;
/// The number of lists in the grid.
pub(crate) const LISTS: u32 = PHOTONS * 2;
/// The end of a list.
pub(crate) const END: u32 = u32::MAX;
/// How many photons of a list a surface looks at. A burning glass collects more in one place.
const LONGEST: u32 = 4096;

/// Whether photons go through the surface.
pub(crate) fn casts(m: &Material) -> bool {
    m.shading == Shading::Standard
        && m.transmission >= 1.0
        && !(m.value_maps.iter()).any(|map| map.value == MaterialValue::Transmission)
        && m.roughness <= 0.2
        && !m.thin
        && !m.is_blended()
        && m.blending != Blending::Additive
}

/// Where photons start: the triangles of clear glass and water.
pub(crate) struct Casters {
    pub triangles: Vec<u32>,
    pub choice: Distribution,
    /// The distance at which a surface finds photons.
    pub radius: f32,
}

/// The glass or water that light is in.
#[derive(Clone, Copy)]
pub(crate) struct Medium {
    /// What it takes away per meter.
    pub absorption: Vec3,
    /// Light spreads when it leaves the medium, so what is in it looks darker by the square of
    /// its index of refraction. For the light of a path both ways cancel out, but photons only
    /// went one way.
    pub scale: f32,
}

impl Medium {
    pub const AIR: Self = Self {
        absorption: Vec3::ZERO,
        scale: 1.0,
    };

    /// What is around the camera. The first glass or water above it tells.
    pub fn around(world: &World, eye: Vec3) -> Self {
        let mut found = (f32::INFINITY, Self::AIR);
        for t in &world.tris {
            let material = world.draws[t.draw as usize].material;
            if material.transmission <= 0.0 || material.thin {
                continue;
            }
            let [a, b, c] = t.v.map(|i| world.streams.pos[i as usize]);
            let n = (b - a).cross(c - a);
            if n.y.abs() < 1e-12 {
                continue;
            }
            let height = (a - eye).dot(n) / n.y;
            let p = eye + Vec3::Y * height;
            let left = |a: Vec3, b: Vec3| (b - a).cross(p - a).dot(n) >= 0.0;
            if height > 0.0 && height < found.0 && left(a, b) && left(b, c) && left(c, a) {
                let inside = n.y > 0.0;
                found = (
                    height,
                    if inside {
                        Self::of(material)
                    } else {
                        Self::AIR
                    },
                );
            }
        }
        found.1
    }

    pub fn of(m: &Material) -> Self {
        let ior = m.ior.clamp(1.01, 3.0);
        Self {
            absorption: m.absorption(),
            scale: 1.0 / (ior * ior),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Photon {
    position: Vec3,
    /// The light that lands, not yet divided by an area.
    light: Vec3,
    /// Where it came from.
    from: Vec3,
    face: Vec3,
}

/// Photons in a grid with cells of twice the radius.
pub(crate) struct Photons {
    items: Vec<Photon>,
    first: Vec<u32>,
    next: Vec<u32>,
    radius: f32,
}

fn cell(p: Vec3, radius: f32) -> IVec3 {
    (p / (2.0 * radius)).floor().as_ivec3()
}

fn list(cell: IVec3) -> usize {
    let h = hash(cell.x as u32 ^ hash(cell.y as u32 ^ hash(cell.z as u32)));
    (h & (LISTS - 1)) as usize
}

impl Casters {
    /// `None` when nothing in the scene casts.
    pub fn new(world: &World, solid: usize, lens: &Lens, samples: u32) -> Option<Self> {
        let pos = |i: u32| world.streams.pos[i as usize];
        let (mut triangles, mut areas) = (Vec::new(), Vec::new());
        let (mut middle, mut area) = (Vec3::ZERO, 0.0);
        for (i, t) in world.tris[..solid].iter().enumerate() {
            if !casts(world.draws[t.draw as usize].material) {
                continue;
            }
            let [a, b, c] = t.v.map(pos);
            let size = (b - a).cross(c - a).length() * 0.5;
            if size > 0.0 && size.is_finite() {
                triangles.push(i as u32);
                areas.push(size);
                middle += (a + b + c) / 3.0 * size;
                area += size;
            }
        }
        if triangles.is_empty() {
            return None;
        }
        // Twenty photons over the whole picture where the light is as before the glass. More
        // samples make it sharper, down to about two pixels. Where pixels are large, twice that
        // radius is enough: more photons would only take time.
        let all = samples.div_ceil(REFRESH).max(1) as f32 * PHOTONS as f32;
        let enough = (20.0 * area / (PI * all)).sqrt();
        let pixel = 2.0 * lens.up.length() / lens.size.y;
        let distance = if lens.orthographic {
            1.0
        } else {
            (middle / area - lens.origin).length()
        };
        let sharp = 2.0 * pixel * distance;
        Some(Self {
            triangles,
            choice: Distribution::new(areas),
            radius: enough.max(sharp.min(enough * 2.0)).max(1e-5),
        })
    }
}

impl Tracer<'_> {
    /// The photons for the samples `REFRESH * round..`.
    pub(super) fn photons(&self, round: u32) -> Option<Photons> {
        let casters = self.casters.as_ref()?;
        let items: Vec<Photon> = (0..PHOTONS)
            .into_par_iter()
            .filter_map(|i| self.photon(casters, i, round))
            .collect();
        let mut first = vec![END; LISTS as usize];
        let next = (items.iter().enumerate())
            .map(|(i, photon)| {
                let first = &mut first[list(cell(photon.position, casters.radius))];
                std::mem::replace(first, i as u32)
            })
            .collect();
        Some(Photons {
            items,
            first,
            next,
            radius: casters.radius,
        })
    }

    /// Follows one photon from a lamp through a random point of the glass to where it lands.
    fn photon(&self, casters: &Casters, index: u32, round: u32) -> Option<Photon> {
        // The photons of a round are one set of even samples.
        let mut rng = Rng::new(0x5bd1_e995 ^ round, index, self.settings.seed);
        let lamps = &self.lights.direct;
        let light = &lamps[((rng.next() * lamps.len() as f32) as usize).min(lamps.len() - 1)];
        let (which, _, _) = casters.choice.sample(rng.next());
        let mut hit = super::Hit {
            t: 0.0,
            triangle: casters.triangles[which],
            uv: super::triangle(rng.next2()),
        };
        let mut point = self.point_at(&hit);
        let lamp = View::new(light, point.position);
        let toward = lamp.sample(rng.next2());
        let area = casters.choice.total * lamps.len() as f32 / PHOTONS as f32;
        let mut flux = lamp.color
            * (toward.dot(point.face).abs() * area)
            * self.clearness(point.position, toward, lamp.distance);
        if flux.max_element() <= 0.0 {
            return None;
        }
        let ray = super::Ray {
            origin: offset(point.position, point.face, toward),
            direction: toward,
            max: lamp.distance,
        };
        let dice = rng.dice();
        flux *= self.visibility(&ray, &dice, false);
        let bright = flux.max_element();
        if bright <= 0.0 {
            return None;
        }
        let mut direction = -toward;
        let mut inside = Vec3::ZERO;
        let mut wave = 0.0;
        for step in 0..=self.settings.bounces {
            // Through the glass.
            rng.bounce(step);
            let material = &*self.material(&point);
            let (base, _) = self.base(&point);
            let entering = point.face.dot(direction) < 0.0;
            let face = if entering { point.face } else { -point.face };
            let mut normal = self.normal(&hit, &point);
            if normal.dot(face) < 0.0 {
                normal = -normal;
            }
            if normal.dot(-direction) <= 1e-3 {
                normal = face;
            }
            self.split(material, &mut wave, &mut flux, &mut rng);
            let (t, b) = basis(normal);
            let wo = Vec3::new(-direction.dot(t), -direction.dot(b), -direction.dot(normal));
            let sample = self
                .bsdf(&point, material, base, entering, wave)
                .sample(wo, &mut rng)?;
            direction = t * sample.wi.x + b * sample.wi.y + normal * sample.wi.z;
            if direction.dot(face) * sample.wi.z <= 0.0 {
                return None;
            }
            flux *= sample.weight;
            if sample.wi.z < 0.0 {
                inside = if entering {
                    material.absorption()
                } else {
                    Vec3::ZERO
                };
            }
            let left = flux.max_element() / bright;
            if left < 0.1 {
                if rng.next() >= left * 10.0 {
                    return None;
                }
                flux /= left * 10.0;
            }
            // To the next surface that does not let it pass.
            let mut origin = offset(point.position, face, direction);
            let mut passed = 0;
            loop {
                let ray = super::Ray {
                    origin,
                    direction,
                    max: f32::INFINITY,
                };
                hit = self.bvh.intersect(&ray, |_| true)?;
                point = self.point_at(&hit);
                let part = super::Ray { max: hit.t, ..ray };
                flux *= (-inside * hit.t).exp()
                    * self.clearness(origin, direction, hit.t)
                    * self.through_smoke(&part, &dice);
                let material = &*self.material(&point);
                let (base, alpha) = self.base(&point);
                let mut passes = material.blending == Blending::Additive
                    || (material.is_blended() && rng.next() >= alpha);
                if !passes && material.thin && material.transmission > 0.0 {
                    let part = pane(material, point.face.dot(direction));
                    let chance = part.element_sum() / 3.0;
                    if rng.next() >= chance {
                        return None;
                    }
                    flux *= base * part / chance;
                    passes = true;
                }
                if !passes {
                    break;
                }
                passed += 1;
                if passed > 64 {
                    return None;
                }
                origin = offset(point.position, point.face, direction);
            }
            let material = self.world.draws[point.draw].material;
            if casts(material) {
                continue;
            }
            let lands = material.shading == Shading::Standard && flux.is_finite();
            let front = point.face.dot(direction) < 0.0;
            return lands.then(|| Photon {
                position: point.position,
                light: flux,
                from: -direction,
                face: if front { point.face } else { -point.face },
            });
        }
        None
    }
}

impl Photons {
    /// The light of the photons around a point. `scatter` gives `f · cos`.
    pub fn gather(
        &self,
        point: &Point,
        face: Vec3,
        normal: Vec3,
        scatter: impl Fn(Vec3) -> (Vec3, f32),
    ) -> Vec3 {
        let r = self.radius;
        let low = cell(point.position - r, r);
        let mut sum = Vec3::ZERO;
        for i in 0..8 {
            let cell_at = low + IVec3::new(i & 1, (i >> 1) & 1, i >> 2);
            let mut index = self.first[list(cell_at)];
            for _ in 0..LONGEST {
                if index == END {
                    break;
                }
                let photon = &self.items[index as usize];
                index = self.next[index as usize];
                // Other cells can have the same list.
                if cell(photon.position, r) != cell_at {
                    continue;
                }
                let to = photon.position - point.position;
                let near = 1.0 - to.length_squared() / (r * r);
                if near <= 0.0 || photon.face.dot(face) < 0.7 || to.dot(face).abs() > r * 0.5 {
                    continue;
                }
                let cos = photon.from.dot(normal);
                if cos > 1e-3 {
                    sum += scatter(photon.from).0 * photon.light * (near / cos.max(0.05));
                }
            }
        }
        sum * (2.0 / (PI * r * r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_are_in_the_cells_around_a_point() {
        let r = 0.01;
        let mut rng = Rng::new(1, 0, 0);
        for i in 0..2000 {
            rng.bounce(i);
            let (a, b) = (rng.next2(), rng.next2());
            let p = Vec3::new(a.x - 0.5, a.y - 0.5, b.x - 0.5);
            let q = p + Vec3::new(b.y - 0.5, a.x - 0.5, a.y - 0.5) * 1.99 * r;
            let away = cell(q, r) - cell(p - r, r);
            assert!(away.min_element() >= 0 && away.max_element() <= 1, "{away}");
        }
    }
}
