//! Changes to the surface of a mesh: texture coordinates without overlaps, more triangles, round
//! shapes from coarse ones, and bumps that are real.

use std::collections::{HashMap, HashSet};

use glam::{I64Vec3, Vec2, Vec3, Vec4};
use rayon::prelude::*;

use crate::Geometry;

/// Finds the vertices at the same place, which may differ in their normals or texture
/// coordinates. The seam of a ball has a rounding error, so near is the same. Returns the number of
/// a place for each vertex, and how many places there are.
pub(crate) fn places(positions: &[Vec3]) -> (Vec<u32>, usize) {
    let (low, high) = (positions.iter()).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
        (a.min(*p), b.max(*p))
    });
    let near = ((high - low).max_element() * 2e-6).max(1e-12);
    let cell = |p: Vec3| (p / (near * 4.0)).floor().as_i64vec3();
    let mut known: HashMap<I64Vec3, Vec<(Vec3, u32)>> = HashMap::new();
    let mut count = 0;
    let of = positions
        .iter()
        .map(|&p| {
            let (from, to) = (cell(p - near), cell(p + near));
            for x in from.x..=to.x {
                for y in from.y..=to.y {
                    for z in from.z..=to.z {
                        let list = known.get(&I64Vec3::new(x, y, z));
                        let found =
                            list.and_then(|l| l.iter().find(|(q, _)| q.distance(p) <= near));
                        if let Some((_, index)) = found {
                            return *index;
                        }
                    }
                }
            }
            known.entry(cell(p)).or_default().push((p, count));
            count += 1;
            count - 1
        })
        .collect();
    (of, count as usize)
}

/// A piece of the surface that lies flat in the texture.
struct Chart {
    triangles: Vec<u32>,
    low: Vec2,
    size: Vec2,
    at: Vec2,
}

/// What the corner of a triangle has besides its place.
#[derive(Clone, Copy)]
struct Corner {
    uv: Vec2,
    color: Vec4,
    /// Corners of one place with the same number have the same normal.
    normal: u32,
}

/// A mesh whose triangles share places also where their texture coordinates or normals differ, so
/// that changes tear no holes.
struct Skin {
    places: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    corners: Vec<[Corner; 3]>,
    has_uv: bool,
    has_color: bool,
}

type Edge = (u32, u32);

fn edge(a: u32, b: u32) -> Edge {
    (a.min(b), a.max(b))
}

const NEXT: [usize; 3] = [1, 2, 0];

impl Skin {
    fn new(g: &Geometry) -> Self {
        let (place_of, count) = places(&g.positions);
        let mut at = vec![Vec3::ZERO; count];
        for (p, i) in g.positions.iter().zip(&place_of) {
            at[*i as usize] = *p;
        }
        // Equal normals at a place are one.
        let mut known = HashMap::new();
        let normals: Vec<u32> = (g.normals.iter().zip(&place_of))
            .map(|(n, place)| {
                let next = known.len() as u32;
                let key = (*place, (*n * 512.0).round().as_ivec3());
                *known.entry(key).or_insert(next)
            })
            .collect();
        let corner = |i: u32| Corner {
            uv: g.uvs.get(i as usize).copied().unwrap_or_default(),
            color: g.colors.get(i as usize).copied().unwrap_or(Vec4::ONE),
            normal: normals.get(i as usize).copied().unwrap_or(i),
        };
        let mut skin = Self {
            places: at,
            triangles: Vec::new(),
            corners: Vec::new(),
            has_uv: !g.uvs.is_empty(),
            has_color: !g.colors.is_empty(),
        };
        for t in g.indices.as_chunks::<3>().0 {
            let v = t.map(|i| place_of[i as usize]);
            if v[0] != v[1] && v[1] != v[2] && v[2] != v[0] {
                skin.triangles.push(v);
                skin.corners.push(t.map(corner));
            }
        }
        skin
    }

    fn face(&self, triangle: usize) -> Vec3 {
        let [a, b, c] = self.triangles[triangle].map(|i| self.places[i as usize]);
        (b - a).cross(c - a)
    }

    /// The triangles at each edge.
    fn edges(&self) -> HashMap<Edge, Vec<u32>> {
        let mut edges: HashMap<Edge, Vec<u32>> = HashMap::with_capacity(self.triangles.len() * 2);
        for (i, t) in self.triangles.iter().enumerate() {
            for k in 0..3 {
                edges
                    .entry(edge(t[k], t[NEXT[k]]))
                    .or_default()
                    .push(i as u32);
            }
        }
        edges
    }

    /// Splits the edges that have a new place in `middle`, and all triangles at them.
    fn split(&mut self, middle: &HashMap<Edge, u32>) {
        let mix = |a: Corner, b: Corner| Corner {
            uv: (a.uv + b.uv) * 0.5,
            color: (a.color + b.color) * 0.5,
            // The normal of a new place belongs to both sides of the edge when they agree.
            normal: a.normal.wrapping_mul(0x9e37_79b1) ^ b.normal.wrapping_mul(0x9e37_79b1),
        };
        let (mut triangles, mut corners) = (Vec::new(), Vec::new());
        for (t, c) in self.triangles.iter().zip(&self.corners) {
            let m = [0, 1, 2].map(|k| middle.get(&edge(t[k], t[NEXT[k]])).copied());
            let n = [0, 1, 2].map(|k| mix(c[k], c[NEXT[k]]));
            let mut add = |v: [(u32, Corner); 3]| {
                triangles.push(v.map(|v| v.0));
                corners.push(v.map(|v| v.1));
            };
            let old = |k: usize| (t[k], c[k]);
            match m.iter().flatten().count() {
                0 => add([old(0), old(1), old(2)]),
                3 => {
                    let new = [0, 1, 2].map(|k| (m[k].unwrap_or(0), n[k]));
                    add([old(0), new[0], new[2]]);
                    add([new[0], old(1), new[1]]);
                    add([new[2], new[1], old(2)]);
                    add([new[0], new[1], new[2]]);
                }
                1 => {
                    let k = m.iter().position(Option::is_some).unwrap_or(0);
                    let new = (m[k].unwrap_or(0), n[k]);
                    let (a, b, c) = (old(k), old(NEXT[k]), old(NEXT[NEXT[k]]));
                    add([a, new, c]);
                    add([new, b, c]);
                }
                _ => {
                    // `k` is the edge that stays, from `a` to `b`.
                    let k = m.iter().position(Option::is_none).unwrap_or(0);
                    let (a, b, c) = (old(k), old(NEXT[k]), old(NEXT[NEXT[k]]));
                    let (i, j) = (NEXT[k], NEXT[NEXT[k]]);
                    let (bc, ca) = ((m[i].unwrap_or(0), n[i]), (m[j].unwrap_or(0), n[j]));
                    add([ca, bc, c]);
                    // The shorter diagonal makes better triangles.
                    let at = |v: (u32, Corner)| self.places[v.0 as usize];
                    if at(a).distance(at(bc)) < at(b).distance(at(ca)) {
                        add([a, b, bc]);
                        add([a, bc, ca]);
                    } else {
                        add([a, b, ca]);
                        add([b, bc, ca]);
                    }
                }
            }
        }
        (self.triangles, self.corners) = (triangles, corners);
    }

    /// The mesh with new normals.
    fn build(self) -> Geometry {
        let mut normals: HashMap<(u32, u32), Vec3> = HashMap::new();
        for (i, (t, c)) in self.triangles.iter().zip(&self.corners).enumerate() {
            let face = self.face(i).normalize_or_zero();
            for k in 0..3 {
                let [a, b, d] = [k, NEXT[k], NEXT[NEXT[k]]].map(|k| self.places[t[k] as usize]);
                // By the angle, so that it does not matter how a face is cut into triangles.
                let angle = (b - a).angle_between(d - a);
                if angle.is_finite() {
                    *normals.entry((t[k], c[k].normal)).or_default() += face * angle;
                }
            }
        }
        let mut out = Geometry::default();
        let mut known = HashMap::new();
        for (t, c) in self.triangles.iter().zip(&self.corners) {
            for k in 0..3 {
                let bits = |v: f32| (v + 0.0).to_bits();
                let key = (
                    (t[k], c[k].normal),
                    c[k].uv.to_array().map(bits),
                    c[k].color.to_array().map(bits),
                );
                let index = *known.entry(key).or_insert_with(|| {
                    out.positions.push(self.places[t[k] as usize]);
                    let normal = normals.get(&key.0).copied().unwrap_or(Vec3::Y);
                    out.normals.push(normal.normalize_or(Vec3::Y));
                    if self.has_uv {
                        out.uvs.push(c[k].uv);
                    }
                    if self.has_color {
                        out.colors.push(c[k].color);
                    }
                    out.positions.len() as u32 - 1
                });
                out.indices.push(index);
            }
        }
        out.update_bounds();
        out
    }
}

/// No mesh gets more triangles than this from [`Geometry::tessellate`] and
/// [`Geometry::subdivide`].
const MOST: usize = 20_000_000;

impl Geometry {
    /// Closes the openings of the mesh with flat lids: the ends of a [`Geometry::tube`] or of a
    /// [`Geometry::cylinder_open`], and small holes. An opening has to be round or a simple shape
    /// without notches. A [`Solid`](crate::Solid) needs a closed mesh.
    pub fn capped(mut self) -> Self {
        let (place_of, _) = places(&self.positions);
        // The edges without a triangle on the other side, against their direction
        let mut open: HashMap<Edge, u32> = HashMap::new();
        for t in self.indices.as_chunks::<3>().0 {
            let v = t.map(|i| place_of[i as usize]);
            if v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (v[k], v[NEXT[k]]);
                if open.remove(&(a, b)).is_none() {
                    open.insert((b, a), t[NEXT[k]]);
                }
            }
        }
        let mut next: HashMap<u32, (u32, u32)> =
            (open.iter()).map(|((a, b), i)| (*a, (*b, *i))).collect();
        let mut starts: Vec<u32> = next.keys().copied().collect();
        starts.sort_unstable();
        for start in starts {
            let mut lid = Vec::new();
            let mut at = start;
            while let Some((to, vertex)) = next.remove(&at) {
                lid.push(self.positions[vertex as usize]);
                at = to;
            }
            if at != start || lid.len() < 3 {
                continue;
            }
            let middle = lid.iter().sum::<Vec3>() / lid.len() as f32;
            let around = |i: usize| (lid[i] - middle, lid[(i + 1) % lid.len()] - middle);
            let double: Vec3 = (0..lid.len())
                .map(|i| {
                    let (a, b) = around(i);
                    a.cross(b)
                })
                .sum();
            let normal = double.normalize_or(Vec3::Y);
            let first = self.positions.len() as u32;
            let count = lid.len() as u32;
            for p in lid.into_iter().chain([middle]) {
                self.positions.push(p);
                self.normals.push(normal);
                if !self.uvs.is_empty() {
                    self.uvs.push(Vec2::ZERO);
                }
                if !self.colors.is_empty() {
                    self.colors.push(Vec4::ONE);
                }
            }
            let sides = (0..count).flat_map(|i| [i, (i + 1) % count, count]);
            self.indices.extend(sides.map(|i| first + i));
        }
        (self.skin, self.morph_targets) = (None, Vec::new());
        self
    }

    /// Gives vertices at the same place the same normal, so that a faceted model looks round. The
    /// shape, the skeleton and the morph targets stay as they are, unlike with
    /// [`Geometry::smooth`]. Turn [`Material::flat_shading`](crate::Material::flat_shading) off too:
    /// models without normals have it on. A [`Groom`](crate::Groom) needs it for even fur.
    pub fn round_normals(mut self) -> Self {
        let (place_of, count) = places(&self.positions);
        let mut sums = vec![Vec3::ZERO; count];
        for t in self.indices.as_chunks::<3>().0 {
            let v = t.map(|i| i as usize);
            let at = v.map(|i| self.positions[i]);
            let face = (at[1] - at[0]).cross(at[2] - at[0]).normalize_or_zero();
            for k in 0..3 {
                let (a, b) = (at[NEXT[k]] - at[k], at[NEXT[NEXT[k]]] - at[k]);
                let angle = a.angle_between(b);
                if angle.is_finite() {
                    sums[place_of[v[k]] as usize] += face * angle;
                }
            }
        }
        self.normals = (place_of.iter())
            .map(|i| sums[*i as usize].normalize_or(Vec3::Y))
            .collect();
        self
    }

    /// Rounds a coarse mesh, like the `Subdivision Surface` of Blender: each of `levels` makes
    /// four triangles out of one and moves all of them towards a smooth surface (Loop 1987). Edges
    /// where the faces meet at more than `crease_degrees` stay sharp, so 180 rounds everything. 2
    /// or 3 levels are enough for a picture.
    ///
    /// ```rust
    /// use fframes::three_d::*;
    ///
    /// let pebble = Geometry::cuboid(1.0, 0.6, 0.8).subdivide(4, 180.0);
    /// let tin = Geometry::cylinder(0.5, 0.5, 1.0, 12).subdivide(3, 60.0);
    /// ```
    ///
    /// The result has no skin and no morph targets.
    pub fn subdivide(self, levels: u32, crease_degrees: f32) -> Self {
        let mut skin = Skin::new(&self);
        let least = crease_degrees.to_radians().cos();
        // Where the mesh ends, and where it has to stay sharp.
        let mut sharp: HashSet<Edge> = (skin.edges().into_iter())
            .filter(|(_, faces)| {
                let [a, b] = faces[..] else {
                    return true;
                };
                let [a, b] = [a, b].map(|i| skin.face(i as usize).normalize_or_zero());
                crease_degrees < 180.0 && a.dot(b) < least
            })
            .map(|(edge, _)| edge)
            .collect();
        skin.join_normals(&sharp);
        for _ in 0..levels {
            if skin.triangles.len() * 4 > MOST {
                break;
            }
            skin.round(&mut sharp);
        }
        skin.join_normals(&sharp);
        skin.build()
    }

    /// Cuts triangles until no edge is longer than `longest`, without changing the shape. Do it
    /// before [`Geometry::displace`]. The result has no skin and no morph targets.
    pub fn tessellate(self, longest: f32) -> Self {
        let mut skin = Skin::new(&self);
        let limit = longest.max(1e-6).powi(2);
        while skin.triangles.len() < MOST {
            let mut middle = HashMap::new();
            for t in &skin.triangles {
                for k in 0..3 {
                    let key = edge(t[k], t[NEXT[k]]);
                    let [a, b] = [key.0, key.1].map(|i| skin.places[i as usize]);
                    if a.distance_squared(b) > limit && !middle.contains_key(&key) {
                        middle.insert(key, skin.places.len() as u32);
                        skin.places.push((a + b) * 0.5);
                    }
                }
            }
            if middle.is_empty() {
                break;
            }
            skin.split(&middle);
        }
        skin.build()
    }

    /// Moves the surface out by `height(place, normal, uv)` in meters: rocks, waves, embossed
    /// letters, bark. Unlike [`Material::bump`](crate::Material::bump) it changes the outline and
    /// the shadows. The mesh needs enough triangles for it, see [`Geometry::tessellate`]. Edges
    /// that were sharp stay sharp and do not open.
    ///
    /// ```rust
    /// use fframes::three_d::*;
    ///
    /// let rock = Geometry::icosahedron(0.5, 3)
    ///     .tessellate(0.01)
    ///     .displace(|p, _, _| 0.2 * noise::fbm(p * 2.0, 6));
    /// let heights = Texture::from_values(256, 256, |u, v| (u * 40.0).sin() * (v * 40.0).sin());
    /// let plate = Geometry::plane(1.0, 1.0)
    ///     .tessellate(0.004)
    ///     .displace(|_, _, uv| 0.01 * heights.height(uv));
    /// ```
    ///
    /// The result has no skin and no morph targets.
    pub fn displace(self, height: impl Fn(Vec3, Vec3, Vec2) -> f32 + Sync) -> Self {
        let mut skin = Skin::new(&self);
        let (place_of, count) = places(&self.positions);
        // All vertices of a place move the same way.
        let mut normals = vec![Vec3::ZERO; count];
        for (n, place) in self.normals.iter().zip(&place_of) {
            normals[*place as usize] += *n;
        }
        let heights: Vec<f32> = (0..self.positions.len())
            .into_par_iter()
            .map(|i| {
                let normal = normals[place_of[i] as usize].normalize_or(Vec3::Y);
                let uv = self.uvs.get(i).copied().unwrap_or_default();
                height(self.positions[i], normal, uv)
            })
            .collect();
        let mut sums = vec![(0.0, 0.0); count];
        for (height, place) in heights.iter().zip(&place_of) {
            let sum = &mut sums[*place as usize];
            *sum = (sum.0 + height, sum.1 + 1.0);
        }
        for ((p, n), (sum, n_sum)) in skin.places.iter_mut().zip(&normals).zip(sums) {
            *p += n.normalize_or_zero() * (sum / f32::max(n_sum, 1.0));
        }
        skin.build()
    }
}

impl Skin {
    /// Gives the corners of a place one normal, except across sharp edges.
    fn join_normals(&mut self, sharp: &HashSet<Edge>) {
        let mut parent: Vec<u32> = (0..self.triangles.len() as u32 * 3).collect();
        for (edge, faces) in self.edges() {
            let [a, b] = faces[..] else {
                continue;
            };
            if sharp.contains(&edge) {
                continue;
            }
            for place in [edge.0, edge.1] {
                let corner = |face: u32| {
                    let k = self.triangles[face as usize]
                        .iter()
                        .position(|i| *i == place);
                    face * 3 + k.unwrap_or(0) as u32
                };
                let (a, b) = (root(&mut parent, corner(a)), root(&mut parent, corner(b)));
                parent[a as usize] = b;
            }
        }
        for (i, corners) in self.corners.iter_mut().enumerate() {
            for (k, corner) in corners.iter_mut().enumerate() {
                corner.normal = root(&mut parent, (i * 3 + k) as u32);
            }
        }
    }

    /// One step of the subdivision of Loop.
    fn round(&mut self, sharp: &mut HashSet<Edge>) {
        let edges = self.edges();
        let count = self.places.len();
        // The neighbors of each place, and those along sharp edges.
        let mut around = vec![(Vec3::ZERO, 0u32); count];
        let mut along = vec![(Vec3::ZERO, 0u32); count];
        let mut middle = HashMap::with_capacity(edges.len());
        let mut next_sharp = HashSet::with_capacity(sharp.len() * 2);
        let mut keys: Vec<(&Edge, &Vec<u32>)> = edges.iter().collect();
        // The same mesh each time.
        keys.sort_unstable_by_key(|(edge, _)| **edge);
        for (key, faces) in keys {
            let (a, b) = (self.places[key.0 as usize], self.places[key.1 as usize]);
            let is_sharp = sharp.contains(key);
            for (from, to) in [(key.0, b), (key.1, a)] {
                let lists = [Some(&mut around), is_sharp.then_some(&mut along)];
                for list in lists.into_iter().flatten() {
                    list[from as usize].0 += to;
                    list[from as usize].1 += 1;
                }
            }
            let new = self.places.len() as u32;
            let place = if is_sharp {
                next_sharp.extend([edge(key.0, new), edge(key.1, new)]);
                (a + b) * 0.5
            } else {
                let opposite: Vec3 = (faces.iter())
                    .filter_map(|f| {
                        let t = self.triangles[*f as usize];
                        t.into_iter().find(|i| *i != key.0 && *i != key.1)
                    })
                    .map(|i| self.places[i as usize])
                    .sum();
                (a + b) * 0.375 + opposite * 0.125
            };
            middle.insert(*key, new);
            self.places.push(place);
        }
        for i in 0..count {
            let p = self.places[i];
            let (sum, n) = around[i];
            let (line, on_line) = along[i];
            self.places[i] = match on_line {
                0 | 1 if n > 0 => {
                    let n = n as f32;
                    let part = if n > 3.0 { 0.375 / n } else { 0.1875 };
                    p * (1.0 - n * part) + sum * part
                }
                2 => p * 0.75 + line * 0.125,
                // Three sharp edges meet in a corner.
                _ => p,
            };
        }
        self.split(&middle);
        *sharp = next_sharp;
    }
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

impl Geometry {
    /// New texture coordinates in which no two places of the mesh share a texel, for
    /// [`Texture::bake`](crate::Texture::bake). The mesh is cut into pieces that face the same way,
    /// and they lie side by side in the texture, all at the same scale. Images that were made for
    /// the old coordinates do not fit any more. The result has no skin and no morph targets.
    pub fn unwrapped(self) -> Self {
        let triangles = self.indices.as_chunks::<3>().0.to_vec();
        let corners = |t: &[u32; 3]| t.map(|i| self.positions[i as usize]);
        // Which of the six sides of a box a triangle is nearest to.
        let side = |t: &[u32; 3]| {
            let [a, b, c] = corners(t);
            let n = (b - a).cross(c - a);
            let axis = n.abs().max_position();
            axis * 2 + usize::from(n[axis] < 0.0)
        };
        let flat = |side: usize, p: Vec3| match side / 2 {
            0 => Vec2::new(p.z, p.y),
            1 => Vec2::new(p.x, p.z),
            _ => Vec2::new(p.x, p.y),
        };
        // Neighbors on the same side of the box are one piece.
        let (place, _) = places(&self.positions);
        let mut parent: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut edges = HashMap::new();
        for (i, t) in triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (place[t[k] as usize], place[t[(k + 1) % 3] as usize]);
                let key = (a.min(b), a.max(b), side(t));
                let other = *edges.entry(key).or_insert(i as u32);
                let (a, b) = (root(&mut parent, other), root(&mut parent, i as u32));
                parent[a as usize] = b;
            }
        }
        let mut charts: Vec<Chart> = Vec::new();
        let mut chart_of = HashMap::new();
        for (i, t) in triangles.iter().enumerate() {
            let index = *chart_of
                .entry(root(&mut parent, i as u32))
                .or_insert(charts.len());
            if index == charts.len() {
                charts.push(Chart {
                    triangles: Vec::new(),
                    low: Vec2::INFINITY,
                    size: Vec2::NEG_INFINITY,
                    at: Vec2::ZERO,
                });
            }
            let chart = &mut charts[index];
            chart.triangles.push(i as u32);
            for p in corners(t).map(|p| flat(side(t), p)) {
                chart.low = chart.low.min(p);
                chart.size = chart.size.max(p);
            }
        }
        for chart in &mut charts {
            chart.size -= chart.low;
        }
        // The highest pieces come first, in rows like books on shelves.
        charts.sort_by(|a, b| b.size.y.total_cmp(&a.size.y));
        let area: f32 = charts.iter().map(|c| c.size.x * c.size.y).sum();
        let widest = charts.iter().map(|c| c.size.x).fold(0.0, f32::max);
        let gap = area.sqrt().max(1e-12) / 200.0;
        // Puts the pieces on shelves of a width. Returns the side of the square around them.
        let arrange = |charts: &mut [Chart], width: f32| {
            let (mut pen, mut row, mut right) = (Vec2::splat(gap), 0f32, 0f32);
            for chart in charts {
                if pen.x > gap && pen.x + chart.size.x > width {
                    pen = Vec2::new(gap, pen.y + row + gap);
                    row = 0.0;
                }
                chart.at = pen;
                pen.x += chart.size.x + gap;
                row = row.max(chart.size.y);
                right = right.max(pen.x);
            }
            right.max(pen.y + row + gap)
        };
        let width = |step: u32| widest.max(area.sqrt() * (1.0 + 0.05 * step as f32)) + 2.0 * gap;
        let best = (0..24)
            .map(|step| (arrange(&mut charts, width(step)), step))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0, |(_, step)| step);
        let scale = 1.0 / arrange(&mut charts, width(best));

        let mut out = Self::default();
        for chart in &charts {
            // Pieces do not share vertices.
            let mut copies = HashMap::new();
            for &i in &chart.triangles {
                let t = &triangles[i as usize];
                let side = side(t);
                for &i in t {
                    let copy = *copies.entry(i).or_insert_with(|| {
                        let i = i as usize;
                        let p = self.positions[i];
                        out.positions.push(p);
                        out.normals.push(self.normals[i]);
                        out.colors.extend(self.colors.get(i));
                        let uv = flat(side, p) - chart.low + chart.at;
                        out.uvs.push(uv * scale);
                        out.positions.len() as u32 - 1
                    });
                    out.indices.push(copy);
                }
            }
        }
        out.update_bounds();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every edge has two triangles, also where texture coordinates or normals differ.
    fn assert_closed(g: &Geometry) {
        let edges = Skin::new(g).edges();
        assert!(edges.values().all(|faces| faces.len() == 2));
    }

    fn volume(g: &Geometry) -> f32 {
        let part = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| g.positions[i as usize]);
            a.dot(b.cross(c)) / 6.0
        };
        g.indices.as_chunks::<3>().0.iter().map(part).sum()
    }

    #[test]
    fn subdivision_goes_to_the_surface_of_loop() {
        let start = Geometry::icosahedron(1.0, 0);
        let [levels, fine] = [2, 6].map(|n| start.clone().subdivide(n, 180.0));
        assert_eq!(levels.triangle_count(), 20 * 16);
        assert_closed(&levels);
        // The place where a corner with 5 neighbors ends, from the paper: it goes to the mean of
        // its neighbors by 1 / (3 / (8 b) + n), with b = 3 / (8 n) here.
        let corner = Skin::new(&start).places[0];
        let near = {
            let skin = Skin::new(&start);
            let all: Vec<Vec3> = (skin.edges().keys())
                .filter(|e| e.0 == 0 || e.1 == 0)
                .map(|e| skin.places[(e.0 + e.1) as usize])
                .collect();
            assert_eq!(all.len(), 5);
            all.iter().sum::<Vec3>()
        };
        let part = 1.0 / (5.0 + 5.0);
        let end = corner * (1.0 - 5.0 * part) + near * part;
        let found = (fine.positions.iter())
            .map(|p| p.distance(end))
            .fold(1.0, f32::min);
        assert!(found < 1e-3, "{found}");
        // It is nearly round, and its normals go out.
        for (p, n) in fine.positions.iter().zip(&fine.normals) {
            assert!(p.normalize().dot(*n) > 0.995, "{p} {n}");
        }
    }

    #[test]
    fn sharp_edges_stay_sharp() {
        let cube = Geometry::cuboid(1.0, 1.0, 1.0).subdivide(3, 60.0);
        assert!((volume(&cube) - 1.0).abs() < 1e-4);
        assert!((cube.normals.iter()).all(|n| n.abs().max_element() > 0.9999));
        assert_eq!(cube.uvs.len(), cube.positions.len());
        let pebble = Geometry::cuboid(1.0, 1.0, 1.0).subdivide(3, 180.0);
        assert_closed(&pebble);
        assert!((0.3..0.8).contains(&volume(&pebble)), "{}", volume(&pebble));
        // The rim of a tin is sharp and round.
        let tin = Geometry::cylinder(0.5, 0.5, 1.0, 12).subdivide(3, 60.0);
        assert_closed(&tin);
        let rim = (tin.positions.iter()).filter(|p| (p.y - 0.5).abs() < 1e-5);
        let far = rim.map(|p| p.x.hypot(p.z)).fold(0.0, f32::max);
        assert!((0.45..0.5).contains(&far), "{far}");
        // A sheet keeps its corners.
        let sheet = Geometry::plane(2.0, 2.0).subdivide(3, 180.0);
        assert!((sheet.bounds().max.x - 1.0).abs() < 0.3 && sheet.normals[0].z > 0.999);
    }

    #[test]
    fn cut_triangles_are_small_and_leave_no_holes() {
        for shape in [
            Geometry::cuboid(1.0, 0.2, 3.0),
            Geometry::sphere(1.0, 16, 8),
        ] {
            let before = volume(&shape);
            let fine = shape.tessellate(0.1);
            assert_closed(&fine);
            assert!((volume(&fine) / before - 1.0).abs() < 1e-4);
            for t in fine.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| fine.positions[i as usize]);
                assert!(a.distance(b).max(b.distance(c)).max(c.distance(a)) < 0.1001);
            }
            for n in &fine.normals {
                assert!((n.length() - 1.0).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn displaced_surfaces_have_their_height_and_slope() {
        // A larger ball.
        let ball = Geometry::sphere(1.0, 64, 32).displace(|_, _, _| 0.5);
        assert!(
            ball.positions
                .iter()
                .all(|p| (p.length() - 1.5).abs() < 1e-3)
        );
        // Waves on a floor.
        let wave = |x: f32| 0.05 * (x * 6.0).sin();
        let floor = Geometry::floor(2.0, 2.0).tessellate(0.02);
        let sea = floor.displace(|p, _, _| wave(p.x));
        for (p, n) in sea.positions.iter().zip(&sea.normals) {
            assert!((p.y - wave(p.x)).abs() < 1e-5);
            if p.x.abs() < 0.95 && p.z.abs() < 0.95 {
                let expected = Vec3::new(-0.3 * (p.x * 6.0).cos(), 1.0, 0.0).normalize();
                assert!(n.distance(expected) < 0.01, "{p}: {n} {expected}");
            }
        }
        // A box grows at its corners without opening.
        let cube = Geometry::cuboid(1.0, 1.0, 1.0)
            .tessellate(0.1)
            .displace(|_, _, _| 0.1);
        assert_closed(&cube);
        assert!(cube.bounds().max.x > 0.55);
    }

    #[test]
    fn faceted_models_get_round_normals() {
        let mut ball = Geometry::sphere(1.0, 32, 16).flat();
        ball.skin = Some(crate::SkinWeights {
            joints: vec![[0; 4]; ball.positions.len()],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; ball.positions.len()],
        });
        let round = ball.clone().round_normals();
        assert_eq!(round.positions, ball.positions);
        assert!(round.skin.is_some());
        for (p, n) in round.positions.iter().zip(&round.normals) {
            assert!(p.normalize().dot(*n) > 0.999, "{p} {n}");
        }
    }

    #[test]
    fn unwrapped_meshes_do_not_overlap() {
        let shapes = [
            Geometry::cuboid(1.0, 2.0, 0.5),
            Geometry::sphere(1.0, 24, 12),
            Geometry::torus(1.0, 0.3, 12, 24),
        ];
        for shape in shapes {
            let new = shape.clone().unwrapped();
            assert_eq!(new.triangle_count(), shape.triangle_count());
            assert!((new.bounds().max - shape.bounds().max).length() < 1e-6);
            assert!(
                new.uvs
                    .iter()
                    .all(|v| v.min_element() > 0.0 && v.max_element() < 1.0)
            );
            // Every texel belongs to one triangle at most.
            let size = 400;
            let mut hits = vec![0; size * size];
            let mut flat = 0.0;
            for t in new.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| new.uvs[i as usize] * size as f32);
                let area = (b - a).perp_dot(c - a);
                let (low, high) = (a.min(b).min(c), a.max(b).max(c));
                for y in low.y as usize..=high.y as usize {
                    for x in low.x as usize..=high.x as usize {
                        let p = Vec2::new(x as f32 + 0.503, y as f32 + 0.501);
                        let w =
                            [(a, b), (b, c), (c, a)].map(|(a, b)| (b - a).perp_dot(p - a) / area);
                        hits[y * size + x] += u32::from(w.iter().all(|w| *w > 0.0));
                    }
                }
                flat += area.abs() * 0.5;
            }
            assert!(hits.iter().all(|n| *n <= 1));
            let used = flat / (size * size) as f32;
            assert!(used > 0.3, "{used} of the texture");
        }
    }
}
