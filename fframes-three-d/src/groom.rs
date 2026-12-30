//! Hair and fur that grow on a body and move with it.

use glam::{Mat3, Vec2, Vec3, Vec4};
use rayon::prelude::*;

use crate::trace::hash;
use crate::{Fur, Geometry, Material, Node, NodeId, Rgb, Scene, Strand};

/// Hairs that are fixed to the skin of a body. Make it once for the body at rest, and put it on the
/// body in each frame: the hairs follow its skeleton and its shapes.
///
/// ```rust,ignore
/// // In the constructor. `body` is the node of the skin in the model.
/// let skin = model.scene[body].as_mesh().unwrap().geometry.clone();
/// let coat = Groom::fur(&skin, &Fur::new(60_000, 0.03, 0.0002))
///     .dye(0x3a1c0c, 0xd08040, 0.25)
///     .paint(&skin, |place, _| if place.y < 0.2 { Rgb::WHITE } else { Rgb::hex(0xffa060) });
///
/// // In render_frame, after the animation was played:
/// let body = instance.node(body);
/// scene.add_groom(body, &coat, Material::hair(0xffffff, 0.35));
/// ```
#[derive(Debug, Clone)]
pub struct Groom {
    hairs: Vec<Rooted>,
    /// The area of the body at rest, to find how large it is in the scene.
    area: f32,
    /// How far hairs lag behind when the body moves, as a time in seconds: 0.03 for short fur and
    /// 0.1 for long hair. Only [`Groom::on_moving`] uses it. Default 0.04.
    pub softness: f32,
    /// The air that moves the tips, in meters per second. Default none.
    pub wind: Vec3,
}

#[derive(Debug, Clone)]
struct Rooted {
    /// The corners of the triangle that it grows on, and where on it.
    corners: [u32; 3],
    weights: Vec3,
    /// The points from the root on, in the frame of the triangle.
    points: Vec<Vec3>,
    root: f32,
    tip: f32,
    /// The colors at the root and at the tip.
    colors: [Vec3; 2],
}

/// The place on a triangle and its frame: along the first edge, across, and out.
fn frame(g: &Geometry, corners: [u32; 3], weights: Vec3) -> (Vec3, Mat3) {
    let v = corners.map(|i| i as usize);
    let mix = |of: &[Vec3]| of[v[0]] * weights.x + of[v[1]] * weights.y + of[v[2]] * weights.z;
    let [a, b, c] = v.map(|i| g.positions[i]);
    let face = (b - a).cross(c - a).normalize_or(Vec3::Y);
    let out = mix(&g.normals).normalize_or(face);
    let edge = b - a;
    let along = (edge - out * edge.dot(out)).normalize_or(out.any_orthonormal_vector());
    (
        mix(&g.positions),
        Mat3::from_cols(along, out.cross(along), out),
    )
}

fn area(g: &Geometry) -> f32 {
    let part = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| g.positions[i as usize]);
        (b - a).cross(c - a).length() * 0.5
    };
    g.indices.as_chunks::<3>().0.iter().map(part).sum()
}

impl Groom {
    /// Fur that grows evenly out of `body`.
    pub fn fur(body: &Geometry, fur: &Fur) -> Self {
        Self::of(body, &body.fur_strands(fur))
    }

    /// Hairs of any shape, for example from [`Geometry::fur_strands`] after a haircut. Each one
    /// holds on to the triangle of `body` that is nearest to its root.
    pub fn of(body: &Geometry, strands: &[Strand]) -> Self {
        let triangles = body.indices.as_chunks::<3>().0;
        let corners: Vec<[Vec3; 3]> = (triangles.iter())
            .map(|t| t.map(|i| body.positions[i as usize]))
            .collect();
        let near = Nearest::new(&corners);
        let hairs = (strands.par_iter())
            .filter(|s| s.points.len() > 1 && !triangles.is_empty())
            .map(|strand| {
                let (triangle, weights) = near.find(&corners, strand.points[0]);
                let corners = triangles[triangle];
                let (place, axes) = frame(body, corners, weights);
                let back = axes.transpose();
                Rooted {
                    corners,
                    weights,
                    points: strand.points.iter().map(|p| back * (*p - place)).collect(),
                    root: strand.root,
                    tip: strand.tip,
                    colors: [Vec3::ONE; 2],
                }
            })
            .collect();
        Self {
            hairs,
            area: area(body),
            softness: 0.04,
            wind: Vec3::ZERO,
        }
    }

    /// The number of hairs.
    pub fn len(&self) -> usize {
        self.hairs.len()
    }

    /// Whether there is no hair.
    pub fn is_empty(&self) -> bool {
        self.hairs.is_empty()
    }

    /// Colors from the roots to the tips. `vary` is how much each hair differs in brightness,
    /// `0..1`: 0.2 for fur, 0.35 for hair with sun in it. They multiply the color of the material,
    /// so give that white.
    pub fn dye(mut self, root: impl Into<Rgb>, tip: impl Into<Rgb>, vary: f32) -> Self {
        let colors = [root.into().0, tip.into().0];
        for (i, hair) in self.hairs.iter_mut().enumerate() {
            let random = (hash(i as u32 ^ 0x51ed_270b) >> 8) as f32 / 16_777_216.0;
            let bright = (1.0 + vary * (2.0 * random - 1.0)).max(0.0);
            for (color, new) in hair.colors.iter_mut().zip(colors) {
                *color *= new * bright;
            }
        }
        self
    }

    /// Multiplies the color of each hair by `color(place, uv)` of its root: stripes, spots, a white
    /// belly. `body` is the one that the groom was made for.
    pub fn paint(mut self, body: &Geometry, color: impl Fn(Vec3, Vec2) -> Rgb + Sync) -> Self {
        self.hairs.par_iter_mut().for_each(|hair| {
            let (place, _) = frame(body, hair.corners, hair.weights);
            let color = color(place, hair.uv(body)).0;
            hair.colors = hair.colors.map(|c| c * color);
        });
        self
    }

    /// Changes the length of each hair by `length(place, uv)` of its root, 0 for none: short hair
    /// on a face, a mane, a tail.
    pub fn trim(mut self, body: &Geometry, length: impl Fn(Vec3, Vec2) -> f32 + Sync) -> Self {
        self.hairs.par_iter_mut().for_each(|hair| {
            let (place, _) = frame(body, hair.corners, hair.weights);
            let length = length(place, hair.uv(body)).max(0.0);
            let root = hair.points[0];
            for p in &mut hair.points {
                *p = root + (*p - root) * length;
            }
        });
        // Shorter than 1 % is shaved off.
        self.hairs.retain(|hair| {
            let last = hair.points[hair.points.len() - 1];
            last.distance_squared(hair.points[0]) > 1e-12
        });
        self
    }

    /// The hairs on a body with the same triangles in another pose, see [`Scene::pose`].
    pub fn on(&self, body: &Geometry) -> Geometry {
        self.grow(body, None)
    }

    /// [`Groom::on`] for a body that was at `before` a moment of `seconds` ago. The tips stay
    /// behind, and [`Groom::wind`] bends them.
    pub fn on_moving(&self, body: &Geometry, before: &Geometry, seconds: f32) -> Geometry {
        let before = (before.positions.len() == body.positions.len()).then_some(before);
        self.grow(body, before.map(|b| (b, seconds.max(1e-4))))
    }

    fn grow(&self, body: &Geometry, before: Option<(&Geometry, f32)>) -> Geometry {
        let count = body.positions.len() as u32;
        let scale = (area(body) / self.area.max(1e-20)).sqrt();
        let hairs = (self.hairs.par_iter())
            .filter(|hair| hair.corners.iter().all(|i| *i < count))
            .map(|hair| {
                let (place, axes) = frame(body, hair.corners, hair.weights);
                // The speed of the air around the hair.
                let air = before.map_or(Vec3::ZERO, |(before, seconds)| {
                    self.wind - (place - frame(before, hair.corners, hair.weights).0) / seconds
                });
                let push = air * self.softness;
                let last = (hair.points.len() - 1) as f32;
                let root = place + axes * hair.points[0] * scale;
                let mut points = vec![root];
                for (i, pair) in hair.points.windows(2).enumerate() {
                    let step = axes * (pair[1] - pair[0]) * scale;
                    let length = step.length();
                    // The root is stiff and the tip is soft. No part gets longer.
                    let part = (i as f32 + 1.0) / last;
                    let most = push.clamp_length_max(length * last * 1.5);
                    let bent = step + most * (2.0 * part / last);
                    // Not into the body.
                    let out = axes.z_axis;
                    let deep = bent.dot(out);
                    let low = step.dot(out).min(0.1 * length);
                    let bent = bent + out * (low - deep).max(0.0);
                    points.push(points[i] + bent.normalize_or(step.normalize_or(out)) * length);
                }
                Strand {
                    points,
                    root: hair.root * scale,
                    tip: hair.tip * scale,
                }
            })
            .collect::<Vec<_>>();
        let colors = (self.hairs.iter())
            .filter(|hair| hair.corners.iter().all(|i| *i < count))
            .map(|hair| hair.colors);
        Geometry::strands_with(&hairs, colors)
    }
}

impl Rooted {
    fn uv(&self, body: &Geometry) -> Vec2 {
        let at = |k: usize| {
            let i = self.corners[k] as usize;
            body.uvs.get(i).copied().unwrap_or_default() * self.weights[k]
        };
        at(0) + at(1) + at(2)
    }
}

impl Scene {
    /// The shape of a mesh in world space as it is now, with its skeleton and its shapes. `None`
    /// for a node without a mesh. Copies are left out.
    pub fn pose(&self, id: NodeId) -> Option<Geometry> {
        let mesh = self.get(id)?.as_mesh()?;
        let worlds = self.world_matrices();
        let m = worlds[id.index()];
        let g = &*mesh.geometry;
        let mut shape = Geometry::default();
        shape.uvs.clone_from(&g.uvs);
        shape.colors.clone_from(&g.colors);
        shape.indices.clone_from(&g.indices);
        let found = crate::render::prepare::deformed(mesh, &m, &worlds);
        (shape.positions, shape.normals) = found.unwrap_or_else(|| {
            let turn = Mat3::from_mat4(m).inverse().transpose();
            let normal = |i: usize| g.normals.get(i).copied().unwrap_or(Vec3::Y);
            (
                g.positions.iter().map(|p| m.transform_point3(*p)).collect(),
                (0..g.positions.len())
                    .map(|i| (turn * normal(i)).normalize_or(Vec3::Y))
                    .collect(),
            )
        });
        shape.update_bounds();
        Some(shape)
    }

    /// Puts hair on a body where it is now. The new node is at the root of the scene. `None` when
    /// `body` has no mesh.
    pub fn add_groom(&mut self, body: NodeId, groom: &Groom, material: Material) -> Option<NodeId> {
        let hair = groom.on(&self.pose(body)?);
        Some(self.add(Node::mesh(hair, material)))
    }
}

/// Finds the triangle next to a point, with a grid.
struct Nearest {
    low: Vec3,
    side: f32,
    size: glam::IVec3,
    cells: Vec<Vec<u32>>,
}

impl Nearest {
    fn new(triangles: &[[Vec3; 3]]) -> Self {
        let all = triangles.iter().flatten();
        let (low, high) = all.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
            (a.min(*p), b.max(*p))
        });
        let box_side = (high - low).max(Vec3::splat(1e-6));
        // About two triangles in each cell on the surface.
        let side =
            box_side.max_element() / ((triangles.len() as f32 / 6.0).sqrt().clamp(1.0, 128.0));
        let size = (box_side / side).ceil().as_ivec3().max(glam::IVec3::ONE);
        let mut cells = vec![Vec::new(); (size.x * size.y * size.z) as usize];
        for (i, t) in triangles.iter().enumerate() {
            let a = t[0].min(t[1]).min(t[2]);
            let b = t[0].max(t[1]).max(t[2]);
            let cell = |p: Vec3| {
                ((p - low) / side)
                    .floor()
                    .as_ivec3()
                    .clamp(glam::IVec3::ZERO, size - 1)
            };
            let (a, b) = (cell(a), cell(b));
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        cells[((z * size.y + y) * size.x + x) as usize].push(i as u32);
                    }
                }
            }
        }
        Self {
            low,
            side,
            size,
            cells,
        }
    }

    fn find(&self, triangles: &[[Vec3; 3]], p: Vec3) -> (usize, Vec3) {
        let middle = ((p - self.low) / self.side)
            .floor()
            .as_ivec3()
            .clamp(glam::IVec3::ZERO, self.size - 1);
        let mut best = (f32::INFINITY, 0, Vec3::X);
        let most = self.size.max_element();
        for ring in 0..=most {
            let (a, b) = (
                (middle - ring).max(glam::IVec3::ZERO),
                (middle + ring).min(self.size - 1),
            );
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        let away = (glam::ivec3(x, y, z) - middle).abs().max_element();
                        if away != ring {
                            continue;
                        }
                        for &i in &self.cells[((z * self.size.y + y) * self.size.x + x) as usize] {
                            let (near, weights) = nearest_on(triangles[i as usize], p);
                            let distance = near.distance(p);
                            if distance < best.0 {
                                best = (distance, i as usize, weights);
                            }
                        }
                    }
                }
            }
            // The next ring is farther away than this.
            if best.0 <= ring as f32 * self.side {
                break;
            }
        }
        (best.1, best.2)
    }
}

/// The nearest point of a triangle and its weights (Ericson 2005).
fn nearest_on([a, b, c]: [Vec3; 3], p: Vec3) -> (Vec3, Vec3) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    let at = |w: Vec3| (a * w.x + b * w.y + c * w.z, w);
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(Vec3::X);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at(Vec3::Y);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return at(Vec3::new(1.0 - v, v, 0.0));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at(Vec3::Z);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return at(Vec3::new(1.0 - w, 0.0, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at(Vec3::new(0.0, 1.0 - w, w));
    }
    let sum = va + vb + vc;
    if sum.abs() < 1e-30 {
        return at(Vec3::X);
    }
    at(Vec3::new(va, vb, vc) / sum)
}

/// The color of a vertex of a hair, `part` from the root to the tip.
pub(crate) fn hair_color([root, tip]: [Vec3; 2], part: f32) -> Vec4 {
    root.lerp(tip, part).extend(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mat4, Quat, vec3};

    fn ends(g: &Geometry, hair: usize, points: usize) -> (Vec3, Vec3) {
        let mean = |i: usize| {
            (0..3)
                .map(|k| g.positions[(hair * points + i) * 3 + k])
                .sum::<Vec3>()
                / 3.0
        };
        (mean(0), mean(points - 1))
    }

    #[test]
    fn hairs_follow_the_body() {
        let body = Geometry::sphere(1.0, 32, 16);
        let fur = Fur {
            segments: 4,
            ..Fur::new(500, 0.2, 0.001)
        };
        let groom = Groom::fur(&body, &fur);
        assert_eq!(groom.len(), 500);
        // At rest it is the same fur.
        let (rest, plain) = (groom.on(&body), body.fur(&fur));
        let far = (rest.positions.iter().zip(&plain.positions)).map(|(a, b)| a.distance(*b));
        assert!(far.fold(0.0, f32::max) < 1e-3);
        // Moved, turned and twice as large.
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_z(1.1),
            vec3(3.0, 1.0, 0.0),
        );
        let moved = groom.on(&body.clone().transform(m));
        for hair in [0, 77, 499] {
            let (a, b) = (ends(&rest, hair, 5), ends(&moved, hair, 5));
            assert!(m.transform_point3(a.0).distance(b.0) < 5e-3);
            assert!(
                m.transform_point3(a.1).distance(b.1) < 5e-3,
                "{} {}",
                m.transform_point3(a.1),
                b.1
            );
        }
    }

    #[test]
    fn hairs_of_a_skeleton_bend_with_it() {
        // A plate of which one half turns up.
        let plate = Geometry::floor_segments(2.0, 1.0, 20, 4);
        let bent = {
            let mut g = plate.clone();
            for (p, n) in g.positions.iter_mut().zip(&mut g.normals) {
                if p.x > 0.0 {
                    (*p, *n) = (vec3(0.0, p.x, p.z), Vec3::NEG_X);
                }
            }
            g
        };
        let fur = Fur {
            mess: 0.0,
            droop: 0.0,
            ..Fur::new(400, 0.1, 0.001)
        };
        let groom = Groom::fur(&plate, &fur);
        let hair = groom.on(&bent);
        for i in 0..400 {
            let (root, tip) = ends(&hair, i, 7);
            let way = tip - root;
            assert!((way.length() - 0.1).abs() < 2e-3);
            if root.y > 0.11 {
                assert!(
                    way.normalize().distance(Vec3::NEG_X) < 0.05,
                    "{root}: {way}"
                );
            } else if root.x < -0.11 {
                assert!(way.normalize().distance(Vec3::Y) < 0.05, "{root}: {way}");
            }
        }
    }

    #[test]
    fn tips_stay_behind_and_keep_their_length() {
        let plate = Geometry::floor(1.0, 1.0);
        let fur = Fur {
            mess: 0.0,
            droop: 0.0,
            ..Fur::new(50, 0.1, 0.001)
        };
        let groom = Groom::fur(&plate, &fur);
        let before = plate.clone().translate(-0.05, 0.0, 0.0);
        let hair = groom.on_moving(&plate, &before, 1.0 / 24.0);
        let still = groom.on_moving(&plate, &plate, 1.0 / 24.0);
        for i in 0..50 {
            let (root, tip) = ends(&hair, i, 7);
            assert!(
                (tip - root).x < -0.01 && (tip - root).y > 0.02,
                "{}",
                tip - root
            );
            let along: f32 = (0..6)
                .map(|k| {
                    let at = |k: usize| {
                        (0..3)
                            .map(|j| hair.positions[(i * 7 + k) * 3 + j])
                            .sum::<Vec3>()
                            / 3.0
                    };
                    at(k).distance(at(k + 1))
                })
                .sum();
            assert!((along - 0.1).abs() < 1e-3, "{along}");
            let (root, tip) = ends(&still, i, 7);
            assert!((tip - root).x.abs() < 1e-4);
        }
    }

    #[test]
    fn colors_go_from_root_to_tip_and_differ() {
        let body = Geometry::sphere(1.0, 16, 8);
        let groom = Groom::fur(&body, &Fur::new(300, 0.1, 0.001))
            .dye(Rgb::linear(0.1, 0.1, 0.1), Rgb::linear(0.8, 0.6, 0.4), 0.3)
            .paint(&body, |p, _| {
                if p.y > 0.0 {
                    Rgb::WHITE
                } else {
                    Rgb::linear(1.0, 0.0, 0.0)
                }
            });
        let hair = groom.on(&body);
        let points = 7 * 3;
        let mut tips = Vec::new();
        for i in 0..300 {
            let (root, tip) = (hair.colors[i * points], hair.colors[(i + 1) * points - 1]);
            assert!((tip.x / root.x - 8.0).abs() < 1e-3);
            assert_eq!(
                hair.positions[i * points].y > 0.02,
                tip.y > 0.0 && hair.positions[i * points].y > 0.02
            );
            tips.push(tip.x);
        }
        tips.sort_by(f32::total_cmp);
        assert!(tips[0] < 0.6 && tips[299] > 1.0);
        // A haircut, and a bald half.
        let short = Groom::fur(&body, &Fur::new(300, 0.1, 0.001))
            .trim(&body, |p, _| if p.x > 0.0 { 0.5 } else { 0.0 });
        assert!((100..200).contains(&short.len()));
        assert!(short.on(&body).positions.iter().all(|p| p.x > -0.06));
    }

    #[test]
    fn the_nearest_triangle_is_found() {
        let body = Geometry::sphere(1.0, 24, 12);
        let triangles: Vec<[Vec3; 3]> = (body.indices.as_chunks::<3>().0.iter())
            .map(|t| t.map(|i| body.positions[i as usize]))
            .collect();
        let near = Nearest::new(&triangles);
        for i in 0..300 {
            let part = |k: u32| hash(i * 3 + k) as f32 / u32::MAX as f32 * 3.0 - 1.5;
            let p = vec3(part(0), part(1), part(2));
            let (found, _) = near.find(&triangles, p);
            let distance = |t: usize| nearest_on(triangles[t], p).0.distance(p);
            let best = (0..triangles.len())
                .map(distance)
                .fold(f32::INFINITY, f32::min);
            assert!((distance(found) - best).abs() < 1e-5, "{p}");
        }
    }
}
