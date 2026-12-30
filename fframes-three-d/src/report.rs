//! What a mesh and a scene are like, as text. An agent does not see a leak or a handle that does not
//! touch its cup in a picture, but it reads one line about it.

use std::collections::HashMap;

use glam::{DVec3, Vec3};
use rayon::prelude::*;

use crate::math::Aabb;
use crate::scene::Object;
use crate::surface::places;
use crate::{Geometry, NodeId, Scene};

/// What a mesh is like, from [`Geometry::report`]. Print it: `closed, 1 piece, 1 hole, 0.17 l, 0.80 x
/// 0.90 x 1.00 m`.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub triangles: usize,
    pub bounds: Aabb,
    /// The number of parts that do not hang together.
    pub pieces: usize,
    /// Closed spaces inside.
    pub hollows: usize,
    /// Holes that go through, as the one of a ring or of the handle of a cup. `None` when the mesh
    /// is open.
    pub holes: Option<usize>,
    /// The number of edges with a triangle on one side only.
    pub open_edges: usize,
    /// The place of one of them.
    pub open_at: Option<Vec3>,
    /// In cubic meters. It has no meaning when the mesh is open.
    pub volume: f32,
    /// In square meters.
    pub area: f32,
}

impl Report {
    pub fn is_closed(&self) -> bool {
        self.open_edges == 0 && self.triangles > 0
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = |f: &mut std::fmt::Formatter<'_>, n: usize, name: &str| {
            write!(f, ", {n} {name}{}", if n == 1 { "" } else { "s" })
        };
        if self.triangles == 0 {
            return write!(f, "empty");
        }
        match self.open_at {
            Some(p) => write!(f, "OPEN near ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z)?,
            None => write!(f, "closed")?,
        }
        count(f, self.pieces, "piece")?;
        if let Some(holes) = self.holes.filter(|n| *n > 0) {
            count(f, holes, "hole")?;
        }
        if self.hollows > 0 {
            count(f, self.hollows, "hollow")?;
        }
        if self.is_closed() {
            if self.volume < 0.1 {
                write!(f, ", {:.3} l", self.volume * 1000.0)?;
            } else {
                write!(f, ", {:.3} m3", self.volume)?;
            }
        }
        let size = self.bounds.size();
        write!(f, ", {:.3} x {:.3} x {:.3} m", size.x, size.y, size.z)
    }
}

impl Geometry {
    /// Counts the pieces and the holes of the mesh and finds where it is open. Vertices at the same
    /// place are one.
    pub fn report(&self) -> Report {
        let (place_of, count) = places(&self.positions);
        let mut at = vec![DVec3::ZERO; count];
        for (p, i) in self.positions.iter().zip(&place_of) {
            at[*i as usize] = p.as_dvec3();
        }
        let triangles: Vec<[u32; 3]> = (self.indices.as_chunks::<3>().0.iter())
            .map(|t| t.map(|i| place_of[i as usize]))
            .filter(|[a, b, c]| a != b && b != c && c != a)
            .collect();

        // How many triangles go along an edge in one direction and in the other
        let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        let mut sets = Sets::new(count);
        for t in &triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let sides = edges.entry((a.min(b), a.max(b))).or_default();
                if a < b {
                    sides.0 += 1;
                } else {
                    sides.1 += 1;
                }
                sets.join(a, b);
            }
        }
        let open: Vec<_> = edges.iter().filter(|(_, (a, b))| a != b).collect();
        let lowest = open.iter().map(|((a, b), _)| (*a, *b)).min();

        let mut volumes: HashMap<u32, f64> = HashMap::new();
        let mut area = 0.0;
        for t in &triangles {
            let [a, b, c] = t.map(|i| at[i as usize]);
            *volumes.entry(sets.find(t[0])).or_default() += a.dot(b.cross(c)) / 6.0;
            area += (b - a).cross(c - a).length() / 2.0;
        }
        let is_closed = open.is_empty();
        let hollows = if is_closed {
            volumes.values().filter(|v| **v < 0.0).count()
        } else {
            0
        };
        let used: std::collections::HashSet<u32> = triangles.iter().flatten().copied().collect();
        // Euler: corners - edges + faces = 2 for each surface, minus 2 for each hole.
        let sum = used.len() as i64 - edges.len() as i64 + triangles.len() as i64;
        let is_plain = edges.values().all(|sides| *sides == (1, 1));
        let holes = volumes.len() as i64 - sum / 2;
        Report {
            triangles: triangles.len(),
            bounds: self.bounds(),
            // A space inside belongs to the piece around it. A mesh that is inside out is one, too.
            pieces: (volumes.len() - hollows).max(usize::from(!triangles.is_empty())),
            hollows: hollows.min(volumes.len().saturating_sub(1)),
            holes: (is_plain && holes >= 0).then_some(holes as usize),
            open_edges: open.len(),
            open_at: lowest.map(|(a, b)| ((at[a as usize] + at[b as usize]) / 2.0).as_vec3()),
            volume: volumes.values().sum::<f64>() as f32,
            area: area as f32,
        }
    }
}

/// Numbers in sets that grow together.
struct Sets(Vec<u32>);

impl Sets {
    fn new(count: usize) -> Self {
        Self((0..count as u32).collect())
    }

    fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            self.0[i as usize] = self.0[self.0[i as usize] as usize];
            i = self.0[i as usize];
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// Something in a scene that looks like a mistake, from [`Scene::findings`]. Print it: it says what,
/// where, and what to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Finding {
    /// Things that touch nothing of the rest: a handle that does not reach its cup, or a cup that
    /// floats over the table. The nearest other thing is `gap` meters away.
    Loose {
        names: Vec<String>,
        nearest: String,
        gap: f32,
        at: Vec3,
    },
    /// Two surfaces lie in the same plane and face the same way, so they flicker.
    Flickers { a: String, b: String, at: Vec3 },
    /// A thing is wholly inside of another one, where nobody sees it.
    Hidden { name: String, inside: String },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let place = |p: &Vec3| format!("({:.3}, {:.3}, {:.3})", p.x, p.y, p.z);
        match self {
            Self::Loose {
                names,
                nearest,
                gap,
                at,
            } => write!(
                f,
                "{} touches nothing: {nearest} is {:.1} mm away at {}. Move it there, unless it flies",
                names.join(", "),
                gap * 1000.0,
                place(at)
            ),
            Self::Flickers { a, b, at } => write!(
                f,
                "{a} and {b} have a surface in the same place near {}, which flickers. Move one by a \
                 millimeter",
                place(at)
            ),
            Self::Hidden { name, inside } => {
                write!(f, "{name} is inside of {inside}, where nobody sees it")
            }
        }
    }
}

/// Closer than this is touching, in meters.
const TOUCH: f32 = 5e-4;

impl Scene {
    /// Looks for mistakes in how the meshes of the scene are put together. Give the nodes names, so
    /// that the findings are easy to read. People, particles and invisible nodes do not count.
    ///
    /// ```rust,ignore
    /// for finding in scene.findings() {
    ///     println!("{finding}");
    /// }
    /// ```
    pub fn findings(&self) -> Vec<Finding> {
        let visible = self.visibilities();
        let worlds = self.world_matrices();
        let things: Vec<Thing> = (self.nodes().collect::<Vec<_>>().into_par_iter())
            .filter(|(id, _)| visible[id.index()])
            .filter_map(|(id, node)| match &node.object {
                Object::Mesh(mesh) if mesh.skin.is_none() => {
                    let world = worlds[id.index()];
                    let places: Vec<_> = match mesh.instances.as_deref() {
                        Some(all) => all.transforms.iter().map(|t| world * *t).collect(),
                        None => vec![world],
                    };
                    let triangles: Vec<[Vec3; 3]> = (places.iter())
                        .flat_map(|m| {
                            let corners = mesh.geometry.indices.as_chunks::<3>().0.iter();
                            corners.map(|t| {
                                t.map(|i| m.transform_point3(mesh.geometry.positions[i as usize]))
                            })
                        })
                        .collect();
                    let is_closed = mesh.geometry.report().is_closed();
                    Thing::new(self.title(id), triangles, is_closed)
                }
                _ => None,
            })
            .collect();
        let pairs: Vec<(usize, usize)> = (0..things.len())
            .flat_map(|a| (a + 1..things.len()).map(move |b| (a, b)))
            .collect();

        let lowest = (things.iter()).fold(f32::INFINITY, |low, t| low.min(t.bounds().min.y));
        let mut findings = Vec::new();
        let near: Vec<Near> = (pairs.par_iter())
            .map(|(a, b)| things[*a].near(&things[*b], TOUCH))
            .collect();
        let mut sets = Sets::new(things.len());
        for ((a, b), near) in pairs.iter().zip(&near) {
            if near.gap <= TOUCH {
                sets.join(*a as u32, *b as u32);
            }
        }
        for ((a, b), near) in pairs.iter().zip(&near) {
            let (a, b) = (&things[*a], &things[*b]);
            // What lies on something else is not seen, nor what stands on the ground from below.
            let is_seen = |(at, normal): &&(Vec3, Vec3)| {
                if normal.y < -0.99 && at.y < lowest + 0.1 {
                    return false;
                }
                let before = *at + *normal * 1e-3;
                !things.par_iter().any(|t| t.is_closed && t.holds(before))
            };
            if let Some((at, _)) = near.same_plane.iter().find(is_seen).copied() {
                findings.push(Finding::Flickers {
                    a: a.name.clone(),
                    b: b.name.clone(),
                    at,
                });
            }
            if near.gap > TOUCH {
                for (inner, outer) in [(a, b), (b, a)] {
                    if outer.is_closed && outer.contains(inner) {
                        findings.push(Finding::Hidden {
                            name: inner.name.clone(),
                            inside: outer.name.clone(),
                        });
                    }
                }
            }
        }

        // The largest group is the set, and all others are loose.
        let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
        for i in 0..things.len() {
            groups.entry(sets.find(i as u32)).or_default().push(i);
        }
        let size = |g: &[usize]| {
            let all = g
                .iter()
                .fold(Aabb::EMPTY, |b, i| b.union(things[*i].bounds()));
            all.size().length()
        };
        let mut groups: Vec<Vec<usize>> = groups.into_values().collect();
        groups.sort_by(|a, b| {
            let by_size = size(b).total_cmp(&size(a));
            b.len().cmp(&a.len()).then(by_size).then(a.cmp(b))
        });
        let mut loose: Vec<(usize, Finding)> = (groups.par_iter().skip(1))
            .filter_map(|group| {
                let others = (0..things.len()).filter(|i| !group.contains(i));
                let nearest = others
                    .flat_map(|o| group.iter().map(move |i| (*i, o)))
                    .map(|(i, o)| (things[i].near(&things[o], f32::INFINITY), o))
                    .min_by(|a, b| a.0.gap.total_cmp(&b.0.gap))?;
                Some((
                    group[0],
                    Finding::Loose {
                        names: group.iter().map(|i| things[*i].name.clone()).collect(),
                        nearest: things[nearest.1].name.clone(),
                        gap: nearest.0.gap,
                        at: nearest.0.at,
                    },
                ))
            })
            .collect();
        loose.sort_by_key(|(first, _)| *first);
        findings.extend(loose.into_iter().map(|(_, finding)| finding));
        findings
    }

    /// The name of a node, or that of the group that it is in.
    pub(crate) fn title(&self, id: NodeId) -> String {
        let up = std::iter::successors(Some(id), |id| self[*id].parent());
        let name = (up.into_iter()).find_map(|id| self[id].name.as_deref().map(str::to_owned));
        name.unwrap_or_else(|| format!("mesh {}", id.index()))
    }
}

/// The triangles of a thing in a tree of boxes.
struct Thing {
    name: String,
    triangles: Vec<[Vec3; 3]>,
    boxes: Vec<Branch>,
    is_closed: bool,
}

/// The box around the triangles `from..to`. Its two halves are the next branch and `other`.
struct Branch {
    bounds: Aabb,
    from: usize,
    to: usize,
    other: Option<usize>,
}

/// How close two things are.
struct Near {
    gap: f32,
    at: Vec3,
    /// Places where they have a surface in the same plane, and where it faces.
    same_plane: Vec<(Vec3, Vec3)>,
}

impl Thing {
    fn new(name: String, mut triangles: Vec<[Vec3; 3]>, is_closed: bool) -> Option<Self> {
        if triangles.is_empty() {
            return None;
        }
        let mut boxes = Vec::new();
        let count = triangles.len();
        grow(&mut triangles, 0, count, &mut boxes);
        Some(Self {
            name,
            triangles,
            boxes,
            is_closed,
        })
    }

    fn bounds(&self) -> Aabb {
        self.boxes[0].bounds
    }

    /// The smallest distance to another thing, when it is less than `most`.
    fn near(&self, other: &Self, most: f32) -> Near {
        let mut best = Near {
            gap: f32::INFINITY,
            at: Vec3::ZERO,
            same_plane: Vec::new(),
        };
        let mut stack = vec![(0, 0)];
        while let Some((i, k)) = stack.pop() {
            let (a, b) = (&self.boxes[i], &other.boxes[k]);
            // Touching things are looked at to the end, for surfaces in the same plane.
            if between(&a.bounds, &b.bounds) > best.gap.min(most).max(TOUCH) {
                continue;
            }
            match (a.other, b.other) {
                (None, None) => {
                    for t in &self.triangles[a.from..a.to] {
                        for u in &other.triangles[b.from..b.to] {
                            let (gap, at) = distance(t, u);
                            if gap < best.gap {
                                (best.gap, best.at) = (gap, at);
                            }
                            if best.same_plane.len() < 500 && gap <= TOUCH {
                                best.same_plane.extend(same_plane(t, u));
                            }
                        }
                    }
                }
                (Some(half), _) if b.other.is_none() || a.to - a.from >= b.to - b.from => {
                    stack.extend([(half, k), (i + 1, k)]);
                }
                (_, half) => stack.extend(
                    half.map(|half| [(i, half), (i, k + 1)])
                        .into_iter()
                        .flatten(),
                ),
            }
        }
        best
    }

    /// Whether another thing that does not touch this one is inside of it.
    fn contains(&self, other: &Self) -> bool {
        self.holds(other.triangles[0][0])
    }

    /// Whether a place is inside of a closed thing.
    fn holds(&self, p: Vec3) -> bool {
        let bounds = self.bounds();
        if p.cmplt(bounds.min).any() || p.cmpgt(bounds.max).any() {
            return false;
        }
        // The sum of the angles that the triangles take of the view around the place
        let angle: f64 = (self.triangles.iter())
            .map(|t| {
                let [a, b, c] = t.map(|v| (v - p).as_dvec3());
                let (la, lb, lc) = (a.length(), b.length(), c.length());
                let below = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
                2.0 * a.dot(b.cross(c)).atan2(below)
            })
            .sum();
        angle > std::f64::consts::TAU
    }
}

/// Sorts the triangles into halves of halves.
fn grow(triangles: &mut [[Vec3; 3]], from: usize, to: usize, boxes: &mut Vec<Branch>) {
    let mut bounds = Aabb::EMPTY;
    for p in triangles[from..to].iter().flatten() {
        bounds.min = bounds.min.min(*p);
        bounds.max = bounds.max.max(*p);
    }
    let own = boxes.len();
    boxes.push(Branch {
        bounds,
        from,
        to,
        other: None,
    });
    if to - from > 4 {
        let size = bounds.size();
        let axis = if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        let middle = usize::midpoint(from, to);
        let place = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
        triangles[from..to]
            .select_nth_unstable_by(middle - from, |a, b| place(a).total_cmp(&place(b)));
        grow(triangles, from, middle, boxes);
        boxes[own].other = Some(boxes.len());
        grow(triangles, middle, to, boxes);
    }
}

fn between(a: &Aabb, b: &Aabb) -> f32 {
    (a.min - b.max).max(b.min - a.max).max(Vec3::ZERO).length()
}

/// The smallest distance of two triangles, and where it is.
fn distance(a: &[Vec3; 3], b: &[Vec3; 3]) -> (f32, Vec3) {
    let mut best = (f32::INFINITY, Vec3::ZERO);
    let mut look = |p: Vec3, q: Vec3| {
        let gap = p.distance(q);
        if gap < best.0 {
            best = (gap, (p + q) / 2.0);
        }
    };
    for (t, u) in [(a, b), (b, a)] {
        for p in t {
            look(*p, closest(*p, u));
        }
        for k in 0..3 {
            if let Some(p) = crossing(t[k], t[(k + 1) % 3], u) {
                look(p, p);
            }
        }
    }
    for i in 0..3 {
        for k in 0..3 {
            let (p, q) = between_edges(a[i], a[(i + 1) % 3], b[k], b[(k + 1) % 3]);
            look(p, q);
        }
    }
    best
}

/// The place in a triangle that is closest to `p`. After C. Ericson, "Real-Time Collision
/// Detection".
fn closest(p: Vec3, [a, b, c]: &[Vec3; 3]) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return *a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return *b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3).max(f32::MIN_POSITIVE));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return *c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6).max(f32::MIN_POSITIVE));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let part = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(f32::MIN_POSITIVE);
        return b + (c - b) * part;
    }
    let sum = (va + vb + vc).max(f32::MIN_POSITIVE);
    a + ab * (vb / sum) + ac * (vc / sum)
}

/// Where the line from `p` to `q` goes through a triangle.
fn crossing(p: Vec3, q: Vec3, [a, b, c]: &[Vec3; 3]) -> Option<Vec3> {
    let n = (b - a).cross(c - a);
    let (dp, dq) = ((p - a).dot(n), (q - a).dot(n));
    if dp * dq > 0.0 || dp == dq {
        return None;
    }
    let at = p + (q - p) * (dp / (dp - dq));
    let sides = [(a, b), (b, c), (c, a)];
    let inside = sides
        .iter()
        .all(|(a, b)| (*b - **a).cross(at - **a).dot(n) >= 0.0);
    inside.then_some(at)
}

/// The closest places of two lines with ends.
fn between_edges(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e) = (d1.length_squared(), d2.length_squared());
    let (b, c, f) = (d1.dot(d2), d1.dot(r), d2.dot(r));
    let below = a * e - b * b;
    let mut s = if below > 1e-12 * a * e && a > 0.0 {
        ((b * f - c * e) / below).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = if e > 0.0 { (b * s + f) / e } else { 0.0 };
    if !(0.0..=1.0).contains(&t) {
        t = t.clamp(0.0, 1.0);
        s = if a > 0.0 {
            ((b * t - c) / a).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// A place where two triangles that face the same way lie on each other.
fn same_plane(a: &[Vec3; 3], b: &[Vec3; 3]) -> Option<(Vec3, Vec3)> {
    // A tenth of a millimeter is enough for the depth of a picture to tell them apart.
    const FLAT: f32 = 1e-4;
    let normal = |t: &[Vec3; 3]| (t[1] - t[0]).cross(t[2] - t[0]).try_normalize();
    let n = normal(a)?;
    if normal(b)?.dot(n) < 0.9999 || b.iter().any(|p| (*p - a[0]).dot(n).abs() > FLAT) {
        return None;
    }
    // What is left of `b` inside the three edges of `a`
    let mut left = b.to_vec();
    for k in 0..3 {
        let (from, to) = (a[k], a[(k + 1) % 3]);
        let inwards = n.cross(to - from);
        let side = |p: &Vec3| (*p - from).dot(inwards);
        let mut next = Vec::new();
        for i in 0..left.len() {
            let (p, q) = (left[i], left[(i + 1) % left.len()]);
            let (dp, dq) = (side(&p), side(&q));
            if dp >= 0.0 {
                next.push(p);
            }
            if dp * dq < 0.0 {
                next.push(p + (q - p) * (dp / (dp - dq)));
            }
        }
        left = next;
        if left.len() < 3 {
            return None;
        }
    }
    let double: Vec3 = (1..left.len() - 1)
        .map(|i| (left[i] - left[0]).cross(left[i + 1] - left[0]))
        .sum();
    // A square of a millimeter
    (double.length() > 2e-6).then(|| (left.iter().sum::<Vec3>() / left.len() as f32, n))
}
