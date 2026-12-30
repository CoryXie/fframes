//! Closed shapes that are joined and cut. The library `manifold-rust` finds the new edges, with
//! exact results. Here, a solid also keeps what its surfaces look like.

use std::ops::{Add, BitAnd, Sub};

use glam::{DAffine3, DMat3, DVec3, Mat4, Quat, Vec2, Vec3, Vec4};
use manifold_rust::linalg::{Mat3x4, Vec3 as V};
use manifold_rust::manifold::Manifold;
use manifold_rust::types::{BooleanEngine, Error, MeshGL64, OpType};

use crate::report::Report;
use crate::surface::places;
use crate::{Geometry, Material, Node, NodeId, Rgb, Scene};

/// What a corner has besides its place: the normal, the texture coordinates, the color and the
/// number of the material.
const NORMAL: usize = 0;
const UV: usize = 3;
const COLOR: usize = 5;
const LOOK: usize = 9;
const VALUES: usize = 10;

/// The reason why a [`Geometry`] is not a [`Solid`].
#[derive(Debug, Clone, PartialEq)]
pub enum SolidError {
    /// It has no triangles.
    Empty,
    /// It has holes in its surface, so it has no inside. One of the holes is near this place.
    Open(Vec3),
    /// A place is not a number, or too far away.
    NotFinite,
}

impl std::fmt::Display for SolidError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the mesh has no triangles"),
            Self::Open(at) => write!(
                f,
                "the mesh is open near ({:.3}, {:.3}, {:.3}), so it has no inside. `Geometry::capped` \
                 closes the ends of tubes. A thin sheet needs some thickness",
                at.x, at.y, at.z
            ),
            Self::NotFinite => write!(f, "a vertex of the mesh is not at a finite place"),
        }
    }
}

impl std::error::Error for SolidError {}

/// A closed shape with an inside, for joining and cutting.
///
/// Each surface keeps its material and its texture. Where a shape is cut, the new surface looks
/// like the cutter: a red ball cut out of a white cake leaves a red hole. Paint the cutter like the
/// cake for a white one.
///
/// ```rust,ignore
/// let wall = Solid::new(&Geometry::cuboid(4.0, 2.5, 0.1))?.paint(Material::standard(0xd9cdae));
/// let window = Solid::new(&Geometry::cuboid(1.2, 1.0, 0.3))?.paint(Material::standard(0x6e4a2c));
/// // three windows with brown frames
/// let house = wall.cut_at(&window, [-1.3, 0.0, 1.3].map(|x| vec3(x, 0.2, 0.0)));
/// println!("{}", house.report()); // closed, 1 piece, 3 holes ...
/// house.add_to(&mut scene, None);
/// ```
///
/// `a + b` joins, `a - b` cuts, and `a & b` is what both share. A cutter has to go all the way
/// through a wall, or a thin skin stays.
#[derive(Clone)]
pub struct Solid {
    body: Manifold,
    looks: Vec<Material>,
}

impl std::fmt::Debug for Solid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Solid({})", self.report())
    }
}

impl Solid {
    /// A solid from a closed mesh, in white. Parts of the mesh can overlap, such as the two balls
    /// and the stick of a barbell: they become one shape.
    pub fn new(geometry: &Geometry) -> Result<Self, SolidError> {
        let g = geometry;
        if g.indices.is_empty() {
            return Err(SolidError::Empty);
        }
        if !g
            .positions
            .iter()
            .all(|p| p.is_finite() && p.abs().max_element() < 1e9)
        {
            return Err(SolidError::NotFinite);
        }
        // The corners of a box are three vertices at one place.
        let (place_of, count) = places(&g.positions);
        let mut first = vec![u64::MAX; count];
        let mut mesh = MeshGL64 {
            num_prop: (3 + VALUES) as u64,
            ..Default::default()
        };
        mesh.vert_properties
            .reserve(g.positions.len() * (3 + VALUES));
        for (i, place) in place_of.iter().enumerate() {
            let first = &mut first[*place as usize];
            if *first == u64::MAX {
                *first = i as u64;
            } else {
                mesh.merge_from_vert.push(i as u64);
                mesh.merge_to_vert.push(*first);
            }
            let p = g.positions[*first as usize];
            let uv = g.uvs.get(i).copied().unwrap_or(Vec2::ZERO);
            let color = g.colors.get(i).copied().unwrap_or(Vec4::ONE);
            let corner = [
                &p.to_array()[..],
                &g.normals[i].to_array(),
                &uv.to_array(),
                &color.to_array(),
                &[0.0],
            ];
            mesh.vert_properties
                .extend(corner.concat().into_iter().map(f64::from));
        }
        let mut faces = 0;
        for t in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| place_of[i as usize]);
            if a != b && b != c && c != a {
                mesh.tri_verts.extend(t.map(u64::from));
                faces += 1;
            }
        }
        if faces == 0 {
            return Err(SolidError::Empty);
        }
        let mut body = Manifold::from_mesh_gl64(&mesh);
        if body.status() != Error::NoError || body.has_self_intersections() {
            // Parts that overlap, or edges with more than two sides
            let rough = Manifold::from_mesh_gl64_robust(&mesh);
            body = rough.rebuild_solid(manifold_rust::types::WindingRule::Nonzero);
        }
        if body.status() != Error::NoError || body.is_empty() {
            return Err(SolidError::Open(
                geometry
                    .report()
                    .open_at
                    .unwrap_or(geometry.bounds().center()),
            ));
        }
        if body.volume() < 0.0 {
            body = body.repair_orientation();
        }
        Ok(Self {
            body,
            looks: vec![Material::standard(Rgb::WHITE)],
        })
    }

    /// All surfaces in one material.
    pub fn paint(mut self, material: Material) -> Self {
        self.looks = vec![material];
        self.change(|new, _| new[LOOK] = 0.0)
    }

    /// Changes the values of all corners.
    fn change(mut self, change: impl Fn(&mut [f64], V)) -> Self {
        self.body = self.body.set_properties(VALUES, |new, at, old| {
            new.copy_from_slice(&old[..VALUES]);
            change(new, at);
        });
        self
    }

    fn combine(&self, other: &Self, op: OpType) -> Self {
        let mut looks = self.looks.clone();
        // Pieces of the same material stay one mesh.
        let places: Vec<f64> = (other.looks.iter())
            .map(|look| {
                let known = looks.iter().position(|l| is_same(l, look));
                known.unwrap_or_else(|| {
                    looks.push(look.clone());
                    looks.len() - 1
                }) as f64
            })
            .collect();
        let other = (other.clone()).change(|new, _| {
            new[LOOK] = places[(new[LOOK].round() as usize).min(places.len() - 1)];
        });
        let body = self
            .body
            .boolean_with_engine(&other.body, op, BooleanEngine::Auto);
        Self { body, looks }
    }

    /// Joins two shapes. What is inside goes away.
    pub fn join(&self, other: &Self) -> Self {
        self.combine(other, OpType::Add)
    }

    /// Cuts `other` out.
    pub fn cut(&self, other: &Self) -> Self {
        self.combine(other, OpType::Subtract)
    }

    /// Cuts `other` out at each of these places.
    pub fn cut_at(&self, other: &Self, places: impl IntoIterator<Item = Vec3>) -> Self {
        let cutters = places
            .into_iter()
            .map(|p| other.clone().translate(p.x, p.y, p.z));
        match Self::join_all(cutters) {
            Some(cutters) => self.cut(&cutters),
            None => self.clone(),
        }
    }

    /// The part that is in both shapes.
    pub fn overlap(&self, other: &Self) -> Self {
        self.combine(other, OpType::Intersect)
    }

    /// Joins many shapes. `None` for no shapes.
    pub fn join_all(solids: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut all: Vec<Self> = solids.into_iter().collect();
        // Two by two, because small shapes join faster.
        while all.len() > 1 {
            all = (all.chunks(2))
                .map(|pair| match pair {
                    [a, b] => a.join(b),
                    _ => pair[0].clone(),
                })
                .collect();
        }
        all.pop()
    }

    /// Cuts the shape with a plane and keeps the side that `normal` points away from. The new
    /// surface has the first material.
    pub fn trim(&self, point: Vec3, normal: Vec3) -> Self {
        let Some(normal) = normal.try_normalize() else {
            return self.clone();
        };
        let bounds = self.bounds();
        let size = bounds.size().length() + point.distance(bounds.center()) + 1e-3;
        let block = Geometry::cuboid(size * 4.0, size * 4.0, size * 2.0)
            .translate(0.0, 0.0, size)
            .rotate(Quat::from_rotation_arc(Vec3::Z, normal))
            .translate(point.x, point.y, point.z);
        match Self::new(&block) {
            Ok(block) => self.cut(&block.paint(self.looks[0].clone())),
            Err(_) => self.clone(),
        }
    }

    /// Rounds all edges that stick out, as if the shape were worn by the sea, with this radius.
    /// Edges that go in stay sharp, and what is thinner than twice the radius goes away. Real things
    /// have round edges, and light shows on them: 1 to 3 mm for wood and clay.
    ///
    /// Round the parts before you join them: the result has the first material only, and shapes with
    /// many small parts take long. It also has no texture coordinates, see [`Geometry::unwrapped`].
    pub fn rounded(&self, radius: f32) -> Self {
        self.worn(radius, 24, 50.0)
    }

    /// Cuts all edges that stick out at an angle, `width` from the edge on both sides. It is for
    /// shapes whose edges go along the axes, as those of boxes.
    pub fn chamfered(&self, width: f32) -> Self {
        self.worn(width, 4, 20.0)
    }

    /// Takes a layer off with a ball and puts it back, which only the ball can reach into the
    /// corners of.
    fn worn(&self, radius: f32, parts: i32, crease: f64) -> Self {
        if self.is_empty() || radius <= 0.0 || !radius.is_finite() {
            return self.clone();
        }
        let ball = Manifold::sphere(f64::from(radius), parts);
        let core = eroded(&self.body, &ball);
        let body = if core.is_empty() {
            core
        } else {
            (core.try_dilate_by_convex(&ball, None, None))
                .unwrap_or_else(|| core.minkowski_sum(&ball))
        };
        self.with_body(&body, crease)
    }

    /// Makes the shape hollow, with walls of this thickness. The inside is closed: use
    /// [`Solid::hollow_open`] for a box or a pot. The new surfaces have the first material.
    pub fn hollow(&self, wall: f32) -> Self {
        let inside = eroded(&self.body, &Manifold::sphere(f64::from(wall.max(1e-6)), 24));
        self.cut(&self.inside(&inside))
    }

    /// Makes the shape hollow and open to one side, `Vec3::Y` for a pot. The opening is as wide as
    /// the inside is there, so that side should be flat.
    pub fn hollow_open(&self, wall: f32, side: Vec3) -> Self {
        let Some(side) = side.try_normalize() else {
            return self.hollow(wall);
        };
        let turn = Mat4::from_quat(Quat::from_rotation_arc(side, Vec3::Z));
        let shape = self.clone().transform(turn);
        let wall = f64::from(wall.max(1e-6));
        let inside = eroded(&shape.body, &Manifold::sphere(wall, 24));
        if inside.is_empty() {
            return self.clone();
        }
        let (top, end) = (inside.bounding_box().max.z, shape.body.bounding_box().max.z);
        let low = inside.bounding_box().min.z;
        let below = top - (top - low) * 1e-4;
        let height = (end - below) + wall;
        let opening = inside.slice(below).to_polygons();
        let opening = Manifold::extrude(
            &opening,
            height,
            0,
            0.0,
            manifold_rust::linalg::Vec2::new(1.0, 1.0),
        )
        .translate(V::new(0.0, 0.0, below));
        // Cut at the same height, so that no ledge is left.
        let inside = inside.trim_by_plane(V::new(0.0, 0.0, -1.0), -below);
        let inside = inside.boolean_with_engine(&opening, OpType::Add, BooleanEngine::Auto);
        shape.cut(&shape.inside(&inside)).transform(turn.inverse())
    }

    fn inside(&self, body: &Manifold) -> Self {
        let first = Self {
            body: self.body.clone(),
            looks: vec![self.looks[0].clone()],
        };
        first.with_body(body, 40.0)
    }

    /// A new shape with the first material of this one. Edges sharper than `crease` degrees stay.
    fn with_body(&self, body: &Manifold, crease: f64) -> Self {
        // The library turns normals in its first slot by itself, and `transform` does it here.
        const SLOT: usize = 3;
        let body = body
            .calculate_normals(SLOT, crease)
            .set_properties(VALUES, |new, _, old| {
                new.fill(0.0);
                new[NORMAL..NORMAL + 3].copy_from_slice(&old[SLOT..SLOT + 3]);
                new[COLOR..COLOR + 4].fill(1.0);
            });
        Self {
            body,
            looks: vec![self.looks[0].clone()],
        }
    }

    /// Moves, turns and scales the shape. A mirrored one keeps its inside.
    pub fn transform(mut self, m: Mat4) -> Self {
        let m = DAffine3::from_mat4(m.as_dmat4());
        let normals: DMat3 = m.matrix3.inverse().transpose();
        let [x, y, z, w] = m.to_cols_array_2d().map(|c| V::new(c[0], c[1], c[2]));
        self.body = self.body.transform(&Mat3x4::from_cols(x, y, z, w));
        self.change(|new, _| {
            let n = normals * DVec3::from_slice(&new[NORMAL..NORMAL + 3]);
            new[NORMAL..NORMAL + 3].copy_from_slice(&n.normalize_or_zero().to_array());
        })
    }

    pub fn translate(self, x: f32, y: f32, z: f32) -> Self {
        self.transform(Mat4::from_translation(Vec3::new(x, y, z)))
    }

    pub fn rotate(self, rotation: Quat) -> Self {
        self.transform(Mat4::from_quat(rotation))
    }

    pub fn scale(self, x: f32, y: f32, z: f32) -> Self {
        self.transform(Mat4::from_scale(Vec3::new(x, y, z)))
    }

    /// In cubic meters.
    pub fn volume(&self) -> f32 {
        self.body.volume() as f32
    }

    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }

    pub fn bounds(&self) -> crate::Aabb {
        let bounds = self.body.bounding_box();
        let vec = |v: V| DVec3::new(v.x, v.y, v.z).as_vec3();
        if self.is_empty() {
            return crate::Aabb::EMPTY;
        }
        crate::Aabb {
            min: vec(bounds.min),
            max: vec(bounds.max),
        }
    }

    /// What the shape is like, as text for people and agents.
    pub fn report(&self) -> Report {
        self.geometry().report()
    }

    /// The whole shape as one mesh, without its materials.
    pub fn geometry(&self) -> Geometry {
        self.mesh_of(None)
    }

    /// The materials and their surfaces.
    pub fn parts(&self) -> Vec<(Material, Geometry)> {
        (self.looks.iter().enumerate())
            .map(|(i, look)| (look.clone(), self.mesh_of(Some(i))))
            .filter(|(_, mesh)| !mesh.indices.is_empty())
            .collect()
    }

    /// The surfaces with a material, or all.
    fn mesh_of(&self, look: Option<usize>) -> Geometry {
        let mesh = self.body.get_mesh_gl64(-1);
        let width = mesh.num_prop as usize;
        if width < 3 + VALUES {
            return Geometry::default();
        }
        let corner = |i: u64| &mesh.vert_properties[i as usize * width..][..width];
        let place = |i: u64| DVec3::from_slice(corner(i));
        let mut new = std::collections::HashMap::new();
        let mut g = Geometry::default();
        for t in mesh.tri_verts.as_chunks::<3>().0 {
            if look.is_some_and(|look| corner(t[0])[3 + LOOK].round() as usize != look) {
                continue;
            }
            let [a, b, c] = t.map(place);
            let face = (b - a).cross(c - a);
            for i in t {
                let values = &corner(*i)[3..];
                let mut n = DVec3::from_slice(&values[NORMAL..]);
                // The surface of a cutter is seen from the other side.
                let flipped = n.dot(face) < 0.0;
                if flipped {
                    n = -n;
                }
                let index = *new.entry((*i, flipped)).or_insert_with(|| {
                    g.positions.push(place(*i).as_vec3());
                    g.normals.push(n.as_vec3().normalize_or(Vec3::Y));
                    let v = |k: usize| values[k] as f32;
                    g.uvs.push(Vec2::new(v(UV), v(UV + 1)));
                    g.colors.push(Vec4::new(
                        v(COLOR),
                        v(COLOR + 1),
                        v(COLOR + 2),
                        v(COLOR + 3),
                    ));
                    g.positions.len() as u32 - 1
                });
                g.indices.push(index);
            }
        }
        if g.colors.iter().all(|c| c.abs_diff_eq(Vec4::ONE, 1e-6)) {
            g.colors.clear();
        }
        g.update_bounds();
        g
    }

    /// Adds the shape below `parent`, or at the root for `None`: a group with a mesh for each
    /// material.
    pub fn add_to(&self, scene: &mut Scene, parent: Option<NodeId>) -> NodeId {
        let group = scene.insert(parent, Node::group());
        for (material, mesh) in self.parts() {
            scene.add_to(group, Node::mesh(mesh, material));
        }
        group
    }
}

/// The places in a shape that a ball around them does not stick out of.
fn eroded(body: &Manifold, ball: &Manifold) -> Manifold {
    (body.try_convex_erosion(ball, None, None))
        .or_else(|| body.try_erode_by_convex(ball, None, None))
        .unwrap_or_else(|| body.minkowski_difference(ball))
}

/// Whether two materials are one. Those with textures are when they share them.
fn is_same(a: &Material, b: &Material) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

macro_rules! operator {
    ($trait:ident, $name:ident, $method:ident) => {
        impl $trait<&Solid> for &Solid {
            type Output = Solid;
            fn $name(self, other: &Solid) -> Solid {
                self.$method(other)
            }
        }
        impl $trait for Solid {
            type Output = Solid;
            fn $name(self, other: Solid) -> Solid {
                self.$method(&other)
            }
        }
        impl $trait<&Solid> for Solid {
            type Output = Solid;
            fn $name(self, other: &Solid) -> Solid {
                (&self).$method(other)
            }
        }
    };
}

operator!(Add, add, join);
operator!(Sub, sub, cut);
operator!(BitAnd, bitand, overlap);
