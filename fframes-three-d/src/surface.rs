//! Changes to the surface of a mesh: texture coordinates without overlaps.

use std::collections::HashMap;

use glam::{Vec2, Vec3};

use crate::Geometry;

/// Finds the vertices at the same place, which may differ in their normals or texture
/// coordinates. Returns the number of a place for each vertex, and how many places there are.
fn places(positions: &[Vec3]) -> (Vec<u32>, usize) {
    let mut known = HashMap::new();
    let of = positions
        .iter()
        .map(|p| {
            // + 0.0 makes -0 the same as 0.
            let key = (*p + 0.0).to_array().map(f32::to_bits);
            let next = known.len() as u32;
            *known.entry(key).or_insert(next)
        })
        .collect();
    (of, known.len())
}

/// A piece of the surface that lies flat in the texture.
struct Chart {
    triangles: Vec<u32>,
    low: Vec2,
    size: Vec2,
    at: Vec2,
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
        fn root(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                parent[i as usize] = parent[parent[i as usize] as usize];
                i = parent[i as usize];
            }
            i
        }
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
