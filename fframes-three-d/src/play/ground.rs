//! What actors stand on: floors, slopes, stairs and hills of the set.

use std::collections::HashMap;

use super::gait::{Sizes, Spot};
use crate::{Mesh, Object, Scene};
use glam::{Vec3, vec3};

/// The upper sides of the set.
#[derive(Debug, Clone, Default)]
pub(super) struct Ground {
    faces: Vec<[Vec3; 3]>,
    /// The faces over each square of the plan
    cells: HashMap<(i32, i32), Vec<u32>>,
    /// Faces that are over very many of them
    wide: Vec<u32>,
    /// All that is steep: walls, trunks, rocks
    walls: Vec<[Vec3; 3]>,
    /// The lower sides of what is above: ceilings, boards, branches
    roofs: Vec<[Vec3; 3]>,
}

/// A foot on the ground.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sole {
    /// Where the body is over it when it stands on both feet like this.
    pub spot: Spot,
    /// The normal of the ground.
    pub up: Vec3,
}

impl Sole {
    pub fn flat(spot: Spot) -> Self {
        Self { spot, up: Vec3::Y }
    }
}

const CELL: f32 = 0.25;
/// People step up and down so far without hands.
const RISE: f32 = 0.27;
const DROP: f32 = 0.32;

/// Nobody stands on water: a clear sheet without a lower side, or a clear thing with that name.
pub(super) fn is_water(name: Option<&str>, mesh: &Mesh) -> bool {
    let m = &mesh.material;
    if !(m.transparent || m.opacity < 1.0 || m.transmission > 0.5) {
        return false;
    }
    if name.is_some_and(|n| n.to_lowercase().contains("water")) {
        return true;
    }
    let g = &mesh.geometry;
    let size = g.bounds().size();
    if size.min_element() > 0.35 * size.max_element() {
        return false;
    }
    // All triangles of a sheet look to the same side.
    let mut sides = g.indices.as_chunks::<3>().0.iter().map(|t| {
        let [a, b, c] = t.map(|i| g.positions[i as usize]);
        (b - a).cross(c - a)
    });
    let first = sides.next().unwrap_or(Vec3::Y);
    sides.all(|n| n.dot(first) > 0.0)
}

impl Ground {
    pub fn new(set: &Scene) -> Self {
        let mut ground = Self::default();
        let (worlds, visible) = (set.world_matrices(), set.visibilities());
        for (id, node) in set.nodes() {
            let Object::Mesh(mesh) = &node.object else {
                continue;
            };
            if !visible[id.index()] || is_water(node.name.as_deref(), mesh) {
                continue;
            }
            let world = worlds[id.index()];
            let copies = match mesh.instances.as_deref() {
                Some(all) => all.transforms.iter().map(|t| world * *t).collect(),
                None => vec![world],
            };
            let g = &mesh.geometry;
            for m in copies {
                let size = g.bounds().transformed(&m).size();
                // Nobody stands on cups, balls and leaves.
                if size.x.max(size.z) < 0.24 {
                    continue;
                }
                let side = m.determinant().signum();
                for t in g.indices.as_chunks::<3>().0 {
                    let t = t.map(|i| m.transform_point3(g.positions[i as usize]));
                    let normal = (t[1] - t[0]).cross(t[2] - t[0]) * side;
                    if normal.y > 0.5 * normal.length() {
                        ground.add(t);
                    }
                    if normal.y < -0.1 * normal.length() {
                        ground.roofs.push(t);
                    }
                    if normal.y.abs() < 0.9 * normal.length() {
                        ground
                            .walls
                            .push(if side < 0.0 { [t[0], t[2], t[1]] } else { t });
                    }
                }
            }
        }
        ground
    }

    fn add(&mut self, t: [Vec3; 3]) {
        let i = self.faces.len() as u32;
        self.faces.push(t);
        let low = (t[0].min(t[1]).min(t[2]) / CELL).floor();
        let high = (t[0].max(t[1]).max(t[2]) / CELL).floor();
        if (high.x - low.x + 1.0) * (high.z - low.z + 1.0) > 1024.0 {
            self.wide.push(i);
            return;
        }
        for x in low.x as i32..=high.x as i32 {
            for z in low.z as i32..=high.z as i32 {
                self.cells.entry((x, z)).or_default().push(i);
            }
        }
    }

    /// The height of the lowest thing straight above a place.
    pub fn roof(&self, from: Vec3) -> Option<f32> {
        let over = |[a, b, c]: &[Vec3; 3]| {
            let flat = |p: Vec3, q: Vec3| p.x * q.z - p.z * q.x;
            let all = flat(*b - *a, *c - *a);
            let u = flat(from - *a, *c - *a) / all;
            let v = flat(*b - *a, from - *a) / all;
            let y = a.y + (b.y - a.y) * u + (c.y - a.y) * v;
            let is_in = u >= 0.0 && v >= 0.0 && u + v <= 1.0 && y > from.y;
            is_in.then_some(y)
        };
        self.roofs.iter().filter_map(over).reduce(f32::min)
    }

    /// The first wall on a level line, with its normal.
    pub fn wall(&self, from: Vec3, way: Vec3) -> Option<(Vec3, Vec3)> {
        let mut best: Option<(f32, Vec3)> = None;
        for [a, b, c] in &self.walls {
            let (low, high) = (a.y.min(b.y).min(c.y), a.y.max(b.y).max(c.y));
            if from.y < low || from.y > high {
                continue;
            }
            let (e, f) = (*b - *a, *c - *a);
            let normal = e.cross(f);
            let p = way.cross(f);
            let det = e.dot(p);
            if det.abs() < 1e-12 || normal.dot(way) > 0.0 {
                continue;
            }
            let s = from - *a;
            let u = s.dot(p) / det;
            let q = s.cross(e);
            let (v, t) = (way.dot(q) / det, f.dot(q) / det);
            let is_in = u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t);
            if is_in && best.is_none_or(|b| t < b.0) {
                best = Some((t, normal.normalize()));
            }
        }
        best.map(|(t, n)| (from + way * t, n))
    }

    /// The highest ground at a place between two heights.
    pub fn between(&self, at: Vec3, low: f32, high: f32) -> Option<f32> {
        let cell = ((at.x / CELL).floor() as i32, (at.z / CELL).floor() as i32);
        let near = self.cells.get(&cell).into_iter().flatten();
        (near.chain(&self.wide))
            .filter_map(|i| {
                let [a, b, c] = self.faces[*i as usize];
                let (e, f, p) = (b - a, c - a, at - a);
                let det = e.x * f.z - e.z * f.x;
                let u = (p.x * f.z - p.z * f.x) / det;
                let v = (e.x * p.z - e.z * p.x) / det;
                let edge = -1e-5;
                (u >= edge && v >= edge && u + v <= 1.0 - edge).then_some(a.y + e.y * u + f.y * v)
            })
            .filter(|y| (low..=high).contains(y))
            .reduce(f32::max)
    }

    /// The ground where someone gets to who is at the height of `at` now.
    pub fn height(&self, at: Vec3) -> Option<f32> {
        self.between(at, at.y - DROP, at.y + RISE)
    }

    /// Puts a foot down. The height of the spot is where the ground is about.
    pub fn sole(&self, spot: Spot, side: usize, sizes: &Sizes) -> Sole {
        let k = sizes.leg() / 0.8;
        let ankle = sizes.ankle * vec3(if side == 0 { 1.0 } else { -1.0 }, 1.0, 1.0);
        let (heel, toe) = (ankle.z - 0.05 * k, ankle.z + sizes.ball + 0.05 * k);
        let middle = f32::midpoint(heel, toe);
        let wide = 0.03 * k;
        let look = |x: f32, z: f32| self.height(spot.at + spot.turn() * vec3(x, 0.0, z));
        let all = [
            look(ankle.x, heel),
            look(ankle.x, toe),
            look(ankle.x, middle),
            look(ankle.x - wide, middle),
            look(ankle.x + wide, middle),
        ];
        // Nobody stands on the end of a heel, or on toes that touch a cushion. A stair is higher.
        let under = all[2..].iter().flatten().copied().reduce(f32::max);
        let toes = all[1].filter(|y| under.is_none_or(|u| y - u > 0.12));
        let Some(top) = under.into_iter().chain(toes).reduce(f32::max).or(all[0]) else {
            return Sole::flat(spot);
        };
        let mut sole = Sole::flat(Spot {
            at: spot.at.with_y(top),
            ..spot
        });
        if let [
            Some(back),
            Some(front),
            Some(under),
            Some(right),
            Some(left),
        ] = all
        {
            let (along, across) = ((front - back) / (toe - heel), (left - right) / (2.0 * wide));
            let is_plane = (under - f32::midpoint(front, back)).abs() < 0.012
                && (under - f32::midpoint(left, right)).abs() < 0.006;
            // What is almost level is level.
            let is_level = along.abs() < 0.01 && across.abs() < 0.01;
            if is_plane && !is_level && along.abs() < 0.7 && across.abs() < 0.7 {
                sole.spot.at.y = under - along * middle - across * ankle.x;
                sole.up = spot.turn() * vec3(-across, 1.0, -along).normalize();
            }
        }
        sole
    }

    /// Whether a foot is over a hole, or far above the ground. `None` when the set has no ground at
    /// all there.
    pub fn floats(&self, at: Vec3) -> Option<f32> {
        let y = self.between(at, f32::NEG_INFINITY, at.y + 0.05)?;
        Some(at.y - y)
    }
}
