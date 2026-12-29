//! A bounding volume hierarchy over triangles, for the CPU.

use glam::{Vec2, Vec3};

#[derive(Clone, Copy)]
pub(crate) struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub max: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub t: f32,
    pub triangle: u32,
    /// The barycentric weights of the second and third corner.
    pub uv: Vec2,
}

#[derive(Clone, Copy)]
struct Node {
    min: Vec3,
    max: Vec3,
    /// The first child for an inner node, the second one follows it. The first entry in
    /// `Bvh::order` for a leaf.
    first: u32,
    /// The number of triangles of a leaf, 0 for an inner node.
    count: u32,
}

/// The corner of a triangle and its edges from there.
#[derive(Clone, Copy)]
struct Triangle {
    corner: Vec3,
    e1: Vec3,
    e2: Vec3,
}

pub(crate) struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<Triangle>,
    /// The index of each of `triangles` in the input.
    order: Vec<u32>,
}

const BINS: usize = 16;
const LEAF: usize = 4;

/// Bounds with an area, to compare splits.
#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn point(p: Vec3) -> Self {
        Self { min: p, max: p }
    }

    fn area(self) -> f32 {
        let d = self.max - self.min;
        if d.x < 0.0 {
            return 0.0;
        }
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

impl Bvh {
    pub fn new(corners: &[[Vec3; 3]]) -> Self {
        let bounds: Vec<Bounds> = corners
            .iter()
            .map(|t| {
                t.iter()
                    .fold(Bounds::EMPTY, |b, p| b.union(Bounds::point(*p)))
            })
            .collect();
        let mut order: Vec<u32> = (0..corners.len() as u32)
            .filter(|&i| {
                let b = bounds[i as usize];
                b.min.is_finite() && b.max.is_finite()
            })
            .collect();
        let mut nodes = vec![Node {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
            first: 0,
            count: 0,
        }];
        let mut stack = vec![(0usize, 0usize, order.len())];
        while let Some((node, start, end)) = stack.pop() {
            let part = &mut order[start..end];
            let all = part
                .iter()
                .fold(Bounds::EMPTY, |b, &i| b.union(bounds[i as usize]));
            (nodes[node].min, nodes[node].max) = (all.min, all.max);
            let split = if part.len() > LEAF {
                partition(part, &bounds, all)
            } else {
                None
            };
            if let Some(split) = split {
                let child = nodes.len();
                nodes[node].first = child as u32;
                nodes.extend([nodes[node]; 2]);
                stack.push((child, start, start + split));
                stack.push((child + 1, start + split, end));
            } else {
                nodes[node].first = start as u32;
                nodes[node].count = part.len() as u32;
            }
        }
        let triangles = order
            .iter()
            .map(|&i| {
                let [a, b, c] = corners[i as usize];
                Triangle {
                    corner: a,
                    e1: b - a,
                    e2: c - a,
                }
            })
            .collect();
        Self {
            nodes,
            triangles,
            order,
        }
    }

    /// The nearest triangle on the ray for which `accept` is true.
    pub fn intersect(&self, ray: &Ray, accept: impl Fn(u32) -> bool) -> Option<Hit> {
        let mut nearest = None;
        self.traverse(ray, |hit| {
            if accept(hit.triangle) {
                nearest = Some(hit);
                Some(hit.t)
            } else {
                None
            }
        });
        nearest
    }

    /// Visits the triangles on the ray. `visit` returns the new end of the ray, or `None` to
    /// go on as before. An end of 0 stops the search.
    pub fn traverse(&self, ray: &Ray, mut visit: impl FnMut(Hit) -> Option<f32>) {
        if self.triangles.is_empty() {
            return;
        }
        let inverse = ray.direction.recip();
        let mut max = ray.max;
        let enter = |node: &Node, max: f32| {
            let a = (node.min - ray.origin) * inverse;
            let b = (node.max - ray.origin) * inverse;
            // `min` and `max` leave out the NaN of a ray in the plane of a side.
            let near = a.min(b).max_element().max(0.0);
            // The factor covers the rounding of the products (Ize 2013).
            let far = a.max(b).min_element() * (1.0 + 4.0 * f32::EPSILON);
            (near <= far.min(max)).then_some(near)
        };
        let mut stack = [(0u32, 0f32); 64];
        let mut depth = 0;
        let mut current = 0u32;
        if enter(&self.nodes[0], max).is_none() {
            return;
        }
        loop {
            let node = &self.nodes[current as usize];
            if node.count == 0 {
                let children = [node.first, node.first + 1];
                let entries = children.map(|c| enter(&self.nodes[c as usize], max));
                match entries {
                    [Some(a), Some(b)] => {
                        let near = usize::from(b < a);
                        if depth < stack.len() {
                            stack[depth] = (children[1 - near], a.max(b));
                            depth += 1;
                        }
                        current = children[near];
                        continue;
                    }
                    [Some(_), None] => {
                        current = children[0];
                        continue;
                    }
                    [None, Some(_)] => {
                        current = children[1];
                        continue;
                    }
                    [None, None] => {}
                }
            } else {
                let range = node.first as usize..(node.first + node.count) as usize;
                for i in range {
                    if let Some((t, uv)) = intersect(&self.triangles[i], ray, max)
                        && let Some(end) = visit(Hit {
                            t,
                            triangle: self.order[i],
                            uv,
                        })
                    {
                        if end <= 0.0 {
                            return;
                        }
                        max = end;
                    }
                }
            }
            loop {
                if depth == 0 {
                    return;
                }
                depth -= 1;
                if stack[depth].1 <= max {
                    current = stack[depth].0;
                    break;
                }
            }
        }
    }
}

/// Möller-Trumbore, for both sides of the triangle.
fn intersect(tri: &Triangle, ray: &Ray, max: f32) -> Option<(f32, Vec2)> {
    let p = ray.direction.cross(tri.e2);
    let det = tri.e1.dot(p);
    if det == 0.0 {
        return None;
    }
    let inverse = 1.0 / det;
    let s = ray.origin - tri.corner;
    let u = s.dot(p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = ray.direction.dot(q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = tri.e2.dot(q) * inverse;
    (t > 0.0 && t < max).then_some((t, Vec2::new(u, v)))
}

/// Sorts `part` into two sides with the smallest surface area cost. Returns the size of the
/// first side, `None` when one leaf is cheaper.
fn partition(part: &mut [u32], bounds: &[Bounds], all: Bounds) -> Option<usize> {
    let center = |i: u32| (bounds[i as usize].min + bounds[i as usize].max) * 0.5;
    let centers = part
        .iter()
        .fold(Bounds::EMPTY, |b, &i| b.union(Bounds::point(center(i))));
    let extent = centers.max - centers.min;
    let mut best: Option<(f32, usize, usize)> = None;
    for axis in 0..3 {
        if extent[axis] <= 0.0 {
            continue;
        }
        let scale = BINS as f32 / extent[axis];
        let bin = |i: u32| (((center(i)[axis] - centers.min[axis]) * scale) as usize).min(BINS - 1);
        let mut bins = [(Bounds::EMPTY, 0usize); BINS];
        for &i in part.iter() {
            let b = &mut bins[bin(i)];
            b.0 = b.0.union(bounds[i as usize]);
            b.1 += 1;
        }
        let mut right = [0f32; BINS];
        let mut sum = (Bounds::EMPTY, 0usize);
        for k in (1..BINS).rev() {
            sum = (sum.0.union(bins[k].0), sum.1 + bins[k].1);
            right[k] = sum.0.area() * sum.1 as f32;
        }
        let mut left = (Bounds::EMPTY, 0usize);
        for k in 1..BINS {
            left = (left.0.union(bins[k - 1].0), left.1 + bins[k - 1].1);
            let cost = left.0.area() * left.1 as f32 + right[k];
            if left.1 > 0 && left.1 < part.len() && best.is_none_or(|b| cost < b.0) {
                best = Some((cost, axis, k));
            }
        }
    }
    let Some((cost, axis, k)) = best else {
        // All centers are at one point. Halves keep the leaves small.
        return (part.len() > 4 * LEAF).then_some(part.len() / 2);
    };
    // A box test costs about as much as a triangle test.
    let leaf_cost = all.area() * part.len() as f32;
    if part.len() <= 4 * LEAF && cost + all.area() >= leaf_cost {
        return None;
    }
    let scale = BINS as f32 / extent[axis];
    let mut split = 0;
    for i in 0..part.len() {
        let bin = (((center(part[i])[axis] - centers.min[axis]) * scale) as usize).min(BINS - 1);
        if bin < k {
            part.swap(i, split);
            split += 1;
        }
    }
    Some(split)
}

#[cfg(test)]
mod tests {
    use super::super::sampler::{Rng, sphere};
    use super::*;
    use crate::vec3;

    #[test]
    fn hits_are_those_of_a_test_of_every_triangle() {
        let mut rng = Rng::new(3, 1, 4);
        let mut point = |scale: f32| sphere(rng.next2()) * scale * rng.next();
        let soup: Vec<[Vec3; 3]> = (0..3000)
            .map(|_| {
                let p = point(5.0);
                [p, p + point(0.6), p + point(0.6)]
            })
            .collect();
        let bvh = Bvh::new(&soup);
        let mut hits = 0;
        for _ in 0..3000 {
            let ray = Ray {
                origin: point(8.0),
                direction: point(1.0).normalize_or(Vec3::X),
                max: 20.0,
            };
            let brute = (0..soup.len())
                .filter_map(|i| {
                    let [a, b, c] = soup[i];
                    let tri = Triangle {
                        corner: a,
                        e1: b - a,
                        e2: c - a,
                    };
                    intersect(&tri, &ray, ray.max).map(|(t, _)| (t, i as u32))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let hit = bvh.intersect(&ray, |_| true).map(|h| (h.t, h.triangle));
            assert_eq!(hit, brute);
            hits += usize::from(hit.is_some());
        }
        assert!(hits > 500, "the test needs hits, {hits}");
    }

    #[test]
    fn rays_along_the_axes_hit_flat_boxes() {
        let quad = [
            [vec3(-1., 0., -1.), vec3(1., 0., -1.), vec3(1., 0., 1.)],
            [vec3(-1., 0., -1.), vec3(1., 0., 1.), vec3(-1., 0., 1.)],
        ];
        let bvh = Bvh::new(&quad);
        let down = |x: f32| Ray {
            origin: vec3(x, 2.0, 0.3),
            direction: Vec3::NEG_Y,
            max: 10.0,
        };
        assert_eq!(bvh.intersect(&down(0.5), |_| true).unwrap().t, 2.0);
        assert!(bvh.intersect(&down(1.5), |_| true).is_none());
        assert!(bvh.intersect(&down(0.5), |_| false).is_none());
        assert!(Bvh::new(&[]).intersect(&down(0.5), |_| true).is_none());
    }

    #[test]
    fn many_triangles_at_one_place_do_not_break_the_build() {
        let soup = vec![[Vec3::ZERO, Vec3::X, Vec3::Y]; 1000];
        let ray = Ray {
            origin: vec3(0.2, 0.2, 1.0),
            direction: Vec3::NEG_Z,
            max: 9.0,
        };
        assert_eq!(Bvh::new(&soup).intersect(&ray, |_| true).unwrap().t, 1.0);
    }
}
