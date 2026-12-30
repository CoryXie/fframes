//! Hair, fur, grass and feathers: many thin strands as one mesh.

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use rayon::prelude::*;

use crate::Geometry;
use crate::trace::hash;

/// One hair: points from its root to its tip, and the radius at both ends in meters. A human hair
/// has a radius of 0.00004.
#[derive(Debug, Clone, PartialEq)]
pub struct Strand {
    pub points: Vec<Vec3>,
    pub root: f32,
    pub tip: f32,
}

/// Fur, hair or grass for [`Geometry::fur`]. Lengths are in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fur {
    /// The number of hairs. A shaggy toy needs 50 000, and 100 000 take
    /// two to four times as long as a scene without hair.
    pub count: u32,
    pub length: f32,
    /// The radius at the root. The tip has a fifth of it.
    pub radius: f32,
    /// The number of straight parts of each hair.
    pub segments: u32,
    /// How much the hairs bend down, `0..1`.
    pub droop: f32,
    /// How much each hair differs in length and direction, `0..1`.
    pub mess: f32,
    /// The direction in which the hairs lean, for a comb or for wind. Its length is how much.
    pub lean: Vec3,
    /// Another number gives other hairs. Keep it for a whole film.
    pub seed: u32,
}

impl Fur {
    /// Straight hairs that differ a little.
    pub fn new(count: u32, length: f32, radius: f32) -> Self {
        Self {
            count,
            length,
            radius,
            segments: 6,
            droop: 0.2,
            mess: 0.3,
            lean: Vec3::ZERO,
            seed: 0,
        }
    }
}

/// The corners of the cross-section of a strand.
const SIDES: usize = 3;

impl Geometry {
    /// Strands as one mesh, for [`Material::hair`](crate::Material::hair).
    pub fn strands(strands: &[Strand]) -> Self {
        Self::strands_with(strands, std::iter::empty())
    }

    /// [`Geometry::strands`] with the colors at the root and the tip of each one, if any.
    pub(crate) fn strands_with(
        strands: &[Strand],
        colors: impl Iterator<Item = [Vec3; 2]>,
    ) -> Self {
        // A three sided tube that looks as wide as a round one on average.
        let wide = TAU / (SIDES as f32 * 2.0 * (PI / SIDES as f32).sin());
        let colors: Vec<_> = colors.collect();
        let mut firsts = Vec::with_capacity(strands.len());
        let mut count = 0;
        for strand in strands {
            firsts.push(count as u32);
            count += if strand.points.len() < 2 {
                0
            } else {
                strand.points.len() * SIDES
            };
        }
        let one = |(i, strand): (usize, &Strand)| {
            let points = &strand.points;
            let mut part_of = Self::default();
            if points.len() < 2 {
                return part_of;
            }
            let g = &mut part_of;
            let (last, first) = (points.len() - 1, firsts[i]);
            // Each strand is turned by chance. Otherwise all hairs of a head would show a side or an
            // edge at the same time, and look thicker from one direction.
            let ahead = (points[1] - points[0]).normalize_or(Vec3::Y);
            let chance = (hash(i as u32 ^ 0x2545_f491) >> 8) as f32 / 16_777_216.0;
            let mut side =
                Quat::from_axis_angle(ahead, chance * TAU) * ahead.any_orthonormal_vector();
            for (i, p) in points.iter().enumerate() {
                let along =
                    (points[(i + 1).min(last)] - points[i.saturating_sub(1)]).normalize_or(Vec3::Y);
                // The sides turn as little as they can.
                side = (side - along * side.dot(along))
                    .try_normalize()
                    .unwrap_or_else(|| along.any_orthonormal_vector());
                let part = i as f32 / last as f32;
                let radius = (strand.root + (strand.tip - strand.root) * part) * wide;
                for k in 0..SIDES {
                    let turn = k as f32 / SIDES as f32;
                    let normal = Quat::from_axis_angle(along, turn * TAU) * side;
                    g.positions.push(*p + normal * radius);
                    g.normals.push(normal);
                    g.uvs.push(glam::Vec2::new(turn, part));
                }
                if i > 0 {
                    let (a, n) = (first + ((i - 1) * SIDES) as u32, SIDES as u32);
                    for k in 0..n {
                        let l = (k + 1) % n;
                        let quad = [a + k, a + l, a + n + l, a + k, a + n + l, a + n + k];
                        g.indices.extend(quad);
                    }
                }
            }
            if let Some(ends) = colors.get(i) {
                let part = |uv: &glam::Vec2| crate::groom::hair_color(*ends, uv.y);
                g.colors = g.uvs.iter().map(part).collect();
            }
            part_of
        };
        // Many threads for the hair of a head, in pieces that are worth it.
        let pieces: Vec<Self> = (strands.par_iter().enumerate())
            .with_min_len(256)
            .fold(Self::default, |mut all, item| {
                all.extend(one(item));
                all
            })
            .collect();
        let mut g = pieces.into_iter().fold(Self::default(), |mut all, piece| {
            all.extend(piece);
            all
        });
        g.update_bounds();
        g
    }

    /// Adds the vertices of `other`, whose indices already count from the first of all.
    fn extend(&mut self, other: Self) {
        if self.positions.is_empty() {
            *self = other;
            return;
        }
        self.positions.extend(other.positions);
        self.normals.extend(other.normals);
        self.uvs.extend(other.uvs);
        self.colors.extend(other.colors);
        self.indices.extend(other.indices);
    }

    /// Hairs that grow out of this mesh, spread evenly over its area. Put them into the scene
    /// next to the mesh. For a body that moves, use a [`Groom`](crate::Groom).
    ///
    /// ```rust
    /// use fframes::three_d::*;
    ///
    /// let body = Geometry::sphere(0.3, 64, 32);
    /// let fur = body.fur(&Fur::new(2_000, 0.05, 0.0004));
    /// let hair = Node::mesh(fur, Material::hair(0x8a5a30, 0.3));
    /// ```
    pub fn fur(&self, fur: &Fur) -> Self {
        Self::strands(&self.fur_strands(fur))
    }

    /// The hairs of [`Geometry::fur`], to change them before they become a mesh.
    pub fn fur_strands(&self, fur: &Fur) -> Vec<Strand> {
        let mut total = 0.0f64;
        let sums: Vec<f64> = (self.indices.as_chunks::<3>().0.iter())
            .map(|t| {
                let [a, b, c] = t.map(|i| self.positions[i as usize]);
                total += f64::from((b - a).cross(c - a).length());
                total
            })
            .collect();
        if total <= 0.0 {
            return Vec::new();
        }
        let hair = |i: u32| {
            let random = |k: u32| (hash(fur.seed ^ hash(i ^ hash(k))) >> 8) as f32 / 16_777_216.0;
            // Even over the area: each hair has its own part of it.
            let at = (f64::from(i) + f64::from(random(0))) / f64::from(fur.count) * total;
            let t = (sums.partition_point(|sum| *sum <= at)).min(sums.len() - 1);
            let corners = [0, 1, 2].map(|k| self.indices[t * 3 + k] as usize);
            let (r, q) = (random(1).sqrt(), random(2));
            let weights = [1.0 - r, r * (1.0 - q), r * q];
            let mix = |v: &[Vec3]| -> Vec3 { (0..3).map(|k| v[corners[k]] * weights[k]).sum() };
            let root = mix(&self.positions);
            let out = mix(&self.normals).normalize_or(Vec3::Y);
            let any = Vec3::new(random(3), random(4), random(5)) * 2.0 - 1.0;
            // A comb goes along the skin and not into it.
            let lean = fur.lean - out * out.dot(fur.lean).min(0.0);
            let mut direction = (out + any * fur.mess + lean).normalize_or(out);
            let length = fur.length * (1.0 - 0.5 * fur.mess * random(6));
            let segments = fur.segments.max(1);
            let step = length / segments as f32;
            let mut points = vec![root];
            let mut p = root;
            for _ in 0..segments {
                p += direction * step;
                points.push(p);
                let pull = (Vec3::NEG_Y * fur.droop + lean * 0.5) * 2.0 / segments as f32;
                direction = (direction + pull).normalize_or(direction);
            }
            Strand {
                points,
                root: fur.radius,
                tip: fur.radius * 0.2,
            }
        };
        (0..fur.count).map(hair).collect()
    }

    /// A feather that lies in the XY plane, from its quill at the origin up along +Y. It has a
    /// shaft and `barbs` thin hairs on each side.
    pub fn feather(length: f32, width: f32, barbs: u32, seed: u32) -> Self {
        let random = |i: u32, k: u32| (hash(seed ^ hash(i * 8 + k)) >> 8) as f32 / 16_777_216.0;
        // The shaft bends a little to one side and forward.
        let shaft = |t: f32| Vec3::new(0.06 * t * t, t, 0.05 * (t * PI).sin()) * length;
        let mut strands = vec![Strand {
            points: (0..=24).map(|i| shaft(i as f32 / 24.0)).collect(),
            root: length * 0.008,
            tip: length * 0.0012,
        }];
        for i in 0..barbs * 2 {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let t = 0.16 + 0.84 * (i as f32 + random(i, 0)) / (barbs * 2) as f32;
            // Wide in the middle and round at the end.
            let part = (t - 0.16) / 0.84;
            let reach = width * 0.5 * (1.0 - part.powi(4)).sqrt() * (part * 5.0).min(1.0).sqrt();
            let start = shaft(t);
            let up = 0.75 + 0.1 * random(i, 1);
            let points = (0..=6).map(|k| {
                let s = k as f32 / 6.0;
                let out = Vec3::new(side * s, up * s * (0.6 + 0.6 * s), 0.0) * reach;
                start + out + Vec3::Z * (0.12 * reach * s * s + 0.02 * reach * random(i, 2) * s)
            });
            strands.push(Strand {
                points: points.collect(),
                root: length * 0.0016,
                tip: length * 0.0006,
            });
        }
        Self::strands(&strands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fur_covers_the_mesh_evenly() {
        let plate = Geometry::floor(2.0, 1.0);
        let fur = Fur {
            mess: 0.0,
            droop: 0.0,
            ..Fur::new(4000, 0.1, 0.001)
        };
        let hairs = plate.fur_strands(&fur);
        let left = hairs.iter().filter(|s| s.points[0].x < -0.5).count();
        assert!((left as f32 / 1000.0 - 1.0).abs() < 0.1, "{left}");
        assert!(hairs.iter().all(|s| (s.points[6].y - 0.1).abs() < 1e-4));
        let mesh = plate.fur(&fur);
        assert_eq!(mesh.indices.len(), 4000 * 6 * SIDES * 6);
        assert!(mesh.normals.iter().all(|n| (n.length() - 1.0).abs() < 1e-3));
    }

    #[test]
    fn a_comb_goes_along_the_skin() {
        let ball = Geometry::sphere(1.0, 32, 16);
        let fur = Fur {
            mess: 0.0,
            droop: 0.0,
            lean: Vec3::new(0.0, 0.0, -2.0),
            ..Fur::new(500, 0.2, 0.001)
        };
        for hair in ball.fur_strands(&fur) {
            let (root, tip) = (hair.points[0], hair.points[6]);
            assert!(tip.length() > 1.0, "{root}");
            assert!(tip.z < root.z + 0.05 || root.z > 0.9, "{root} {tip}");
        }
    }

    #[test]
    fn strands_face_outward() {
        let mesh = Geometry::strands(&[Strand {
            points: vec![Vec3::ZERO, Vec3::Y, Vec3::new(0.3, 2.0, 0.0)],
            root: 0.1,
            tip: 0.05,
        }]);
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
            let normal = mesh.normals[t[0] as usize];
            assert!((b - a).cross(c - a).dot(normal) > 0.0);
        }
    }
}
