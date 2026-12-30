//! Things that fall, hit, stack and roll. The film is played once when it loads, so that each frame
//! can show its moment, in any order.

use crate::report::Report;
use crate::surface::places;
use crate::{Aabb, Geometry, Mat4, NodeId, Object, Quat, Scene, Vec3};
use rapier3d::dynamics::RigidBodyHandle;
use rapier3d::geometry::ContactPair;
use rapier3d::parry::mass_properties::MassProperties;
use rapier3d::parry::shape::TriMeshFlags;
use rapier3d::parry::transformation::vhacd::VHACDParameters;
use rapier3d::prelude as phys;
use std::fmt;
use std::sync::Mutex;

/// The steps in a second. Each of them has [`PARTS`] parts.
const RATE: f32 = 240.0;
const PARTS: usize = 4;
/// The part of the friction that is left when a ball rolls.
const ROLL: f32 = 0.02;
/// Slower than this is laying down, not hitting, in m/s.
const SOFT: f32 = 0.05;

/// A thing that falls: a node with everything below it. See [`Falling`].
#[derive(Debug, Clone)]
pub struct Body {
    node: NodeId,
    density: f32,
    friction: f32,
    bounce: f32,
    speed: Vec3,
    spin: Vec3,
    from: f32,
}

impl Body {
    /// Wood that falls from the start.
    pub fn new(node: NodeId) -> Self {
        Self {
            node,
            density: 700.0,
            friction: 0.5,
            bounce: 0.1,
            speed: Vec3::ZERO,
            spin: Vec3::ZERO,
            from: 0.0,
        }
    }

    /// In kilograms for each cubic meter: 700 for wood, 2300 for clay, 7800 for steel, 30 for foam.
    /// It counts when things hit each other. Alone, all things fall the same.
    pub fn density(mut self, density: f32) -> Self {
        self.density = density.max(1e-3);
        self
    }

    /// How much it holds on to what it touches: 0.05 for ice, 0.5 for wood, 1 for rubber. Of two
    /// things that fall, the higher one counts.
    pub fn friction(mut self, friction: f32) -> Self {
        self.friction = friction.max(0.0);
        self
    }

    /// The part of its speed that a hit gives back: 0 for a book, 0.8 for a rubber ball. Of two
    /// things that fall, the higher one counts.
    pub fn bounce(mut self, bounce: f32) -> Self {
        self.bounce = bounce.clamp(0.0, 1.0);
        self
    }

    /// Throws it, in meters each second. It adds to the speed of the hand that lets it go.
    pub fn speed(mut self, x: f32, y: f32, z: f32) -> Self {
        self.speed = Vec3::new(x, y, z);
        self
    }

    /// Turns it around this axis, in radians each second.
    pub fn spin(mut self, x: f32, y: f32, z: f32) -> Self {
        self.spin = Vec3::new(x, y, z);
        self
    }

    /// Falls from this time in seconds. Before, it is where the scene has it, and moves others.
    pub fn from(mut self, time: f32) -> Self {
        self.from = time.max(0.0);
        self
    }
}

/// Two things that hit each other, for a sound at the right moment.
#[derive(Debug, Clone)]
pub struct Hit {
    /// In seconds.
    pub time: f32,
    /// The place in the world.
    pub at: Vec3,
    /// How fast they met, in meters each second. Below 0.5 it is quiet.
    pub speed: f32,
    /// The names of both. The first one falls.
    pub names: [String; 2],
}

/// What became of a thing that falls. Print it: it says where it ends and what is wrong.
#[derive(Debug, Clone)]
pub struct Landing {
    pub name: String,
    /// The time from which on it lies still. `None` when it moves until the end.
    pub rest: Option<f32>,
    /// Where its middle is at the end.
    pub at: Vec3,
    /// When it fell below the whole set, with nothing to stop it.
    pub lost: Option<f32>,
    /// What it is inside of when it begins to fall, and how deep in meters.
    pub starts_in: Option<(String, f32)>,
}

impl Landing {
    /// Whether it begins in the open and comes to rest on something.
    pub fn is_good(&self) -> bool {
        self.rest.is_some() && self.lost.is_none() && self.starts_in.is_none()
    }
}

impl fmt::Display for Landing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { name, at, .. } = self;
        let at = format!("({:.2}, {:.2}, {:.2})", at.x, at.y, at.z);
        if let Some((other, depth)) = &self.starts_in {
            write!(
                f,
                "{name} starts {:.1} mm deep in {other}, so they push each other away. Move it out. ",
                depth * 1e3
            )?;
        }
        match (self.lost, self.rest) {
            (Some(time), _) => write!(
                f,
                "{name} falls out of the set at {time:.2} s. Nothing is below it"
            ),
            (None, Some(time)) => write!(f, "{name} lies still from {time:.2} s at {at}"),
            (None, None) => write!(f, "{name} still moves at the end, at {at}"),
        }
    }
}

/// Things that fall and hit each other and the set, as real ones do.
///
/// Where a thing is depends on all that was before. This plays the film once when it loads, so that
/// each frame can show its moment, in any order. The same scene falls the same way on each computer.
///
/// ```rust,ignore
/// // once
/// let bodies = [
///     Body::new(cup).density(2300.0),
///     Body::new(ball).bounce(0.8).speed(2.0, 1.0, 0.0),
/// ];
/// let falling = Falling::new(&scene, 5.0, bodies);
/// for landing in falling.landings() {
///     println!("{landing}");
/// }
/// // in render_frame
/// let mut scene = self.scene.clone();
/// self.falling.apply(&mut scene, frame.seconds());
/// ```
///
/// All other meshes are the set, and things lie on them. People with a skeleton do not count.
/// Things with a hollow, such as cups, can hold others.
#[derive(Debug, Clone)]
pub struct Falling {
    bodies: Vec<Fallen>,
    /// The places of all bodies at each step.
    places: Vec<(Vec3, Quat)>,
    hits: Vec<Hit>,
    landings: Vec<Landing>,
}

#[derive(Debug, Clone)]
struct Fallen {
    node: NodeId,
    from: f32,
    /// From the body, which has no scale, to the node.
    shape: Mat4,
}

impl Falling {
    /// Lets `bodies` fall for `seconds`, in a set that stands still.
    pub fn new(scene: &Scene, seconds: f32, bodies: impl IntoIterator<Item = Body>) -> Self {
        Self::with_pose(scene, seconds, bodies, |_, _| {})
    }

    /// [`Falling::new`] in a set that moves. `pose` puts it where it is at a time, as for the frame. A
    /// door or a hand pushes what it meets, and a thing that is let go later keeps its speed.
    pub fn with_pose(
        scene: &Scene,
        seconds: f32,
        bodies: impl IntoIterator<Item = Body>,
        pose: impl Fn(&mut Scene, f32),
    ) -> Self {
        let mut bodies: Vec<Body> = bodies.into_iter().collect();
        // A body can be in the group of another one, which has to move first.
        let depth = |id: NodeId| std::iter::successors(Some(id), |id| scene[*id].parent()).count();
        bodies.sort_by_key(|b| depth(b.node));
        bodies.dedup_by_key(|b| b.node);

        let posed = |time: f32| {
            let mut scene = scene.clone();
            pose(&mut scene, time);
            scene
        };
        let steps = (seconds.max(0.0) * RATE).ceil() as usize;
        let first = posed(0.0);
        let mut stage = Stage::new(&first, &bodies);
        let mut falling = Self {
            bodies: (stage.falling.iter().zip(&bodies))
                .map(|(part, body)| Fallen {
                    node: body.node,
                    from: body.from,
                    shape: part.shape,
                })
                .collect(),
            places: Vec::with_capacity((steps + 1) * bodies.len()),
            hits: Vec::new(),
            landings: Vec::new(),
        };
        falling.places.extend(stage.places());
        let mut before = first;
        for i in 1..=steps {
            let (last, time) = ((i - 1) as f32 / RATE, i as f32 / RATE);
            let now = posed(time);
            stage.step(&bodies, &before, &now, last);
            falling.places.extend(stage.places());
            before = now;
        }
        falling.landings = stage.landings(&falling.places, &bodies);
        falling.hits = stage.hits;
        falling
    }

    /// Puts the things where they are at `time`. Call it after the pose of the frame.
    pub fn apply(&self, scene: &mut Scene, time: f32) {
        let count = self.bodies.len();
        if count == 0 {
            return;
        }
        let last = self.places.len() / count - 1;
        let at = (time * RATE).clamp(0.0, last as f32);
        let (before, part) = (at as usize, at.fract());
        let after = (before + 1).min(last);
        for (i, body) in self.bodies.iter().enumerate() {
            if time < body.from {
                continue;
            }
            let [(p, q), (p1, q1)] = [before, after].map(|step| self.places[step * count + i]);
            let world = Mat4::from_rotation_translation(q.slerp(q1, part), p.lerp(p1, part));
            let parent = scene[body.node].parent();
            let parent = parent.map_or(Mat4::IDENTITY, |p| scene.world_matrix(p));
            let local = parent.inverse() * world * body.shape;
            let node = &mut scene[body.node];
            (node.scale, node.rotation, node.position) = local.to_scale_rotation_translation();
        }
    }

    /// The place of a thing that falls at `time`, `None` for others.
    pub fn place(&self, node: NodeId, time: f32) -> Option<Vec3> {
        let count = self.bodies.len();
        let i = self.bodies.iter().position(|b| b.node == node)?;
        let step = ((time * RATE) as usize).min(self.places.len() / count - 1);
        let (at, turn) = self.places[step * count + i];
        Some(at + turn * self.bodies[i].shape.w_axis.truncate())
    }

    /// The things that fall, and from when on.
    pub(crate) fn things(&self) -> impl Iterator<Item = (NodeId, f32)> {
        self.bodies.iter().map(|b| (b.node, b.from))
    }

    /// All hits, in the order of time. Things that lie down or slide do not hit.
    pub fn hits(&self) -> &[Hit] {
        &self.hits
    }

    /// Where the things end, and what went wrong.
    pub fn landings(&self) -> &[Landing] {
        &self.landings
    }
}

fn vector(v: Vec3) -> phys::Vector {
    phys::Vector::from_array(v.to_array())
}

fn vec3_of(v: phys::Vector) -> Vec3 {
    Vec3::from_array(v.to_array())
}

fn pose_of(place: (Vec3, Quat)) -> phys::Pose {
    let turn = phys::Rotation::from_array(place.1.to_array());
    phys::Pose::from_parts(vector(place.0), turn)
}

/// Splits a matrix into a place without scale, and what is left.
fn split(m: Mat4) -> ((Vec3, Quat), Mat4) {
    let (_, turn, at) = m.to_scale_rotation_translation();
    let turn = turn.normalize();
    let shape = Mat4::from_rotation_translation(turn, at).inverse() * m;
    ((at, turn), shape)
}

/// A body in the world of the library.
struct Part {
    handle: RigidBodyHandle,
    node: NodeId,
    name: String,
    shape: Mat4,
    middle: Vec3,
    /// The radius of a ball
    ball: Option<f32>,
}

/// The world of the library, and what is known about it.
struct Stage {
    world: phys::PhysicsWorld,
    falling: Vec<Part>,
    /// The meshes of the set
    set: Vec<Part>,
    lowest: f32,
    hits: Vec<Hit>,
    /// What each thing starts inside of
    starts_in: Vec<Option<(String, f32)>>,
    still_from: Vec<Option<f32>>,
}

impl Stage {
    fn new(scene: &Scene, bodies: &[Body]) -> Self {
        let mut world = phys::PhysicsWorld::new();
        let worlds = scene.world_matrices();
        let visible = scene.visibilities();
        // The body that a node belongs to: the nearest one above.
        let owner = |id: NodeId| {
            let up = std::iter::successors(Some(id), |id| scene[*id].parent());
            (up.into_iter()).find_map(|id| bodies.iter().position(|b| b.node == id))
        };
        let mut meshes: Vec<Vec<(NodeId, Geometry)>> = vec![Vec::new(); bodies.len()];
        let mut set = Vec::new();
        let mut around = Aabb::EMPTY;
        for (id, node) in scene.nodes() {
            let Object::Mesh(mesh) = &node.object else {
                continue;
            };
            if !visible[id.index()] || mesh.skin.is_some() || mesh.geometry.indices.is_empty() {
                continue;
            }
            let owner = owner(id);
            let (place, shape) = split(worlds[owner.map_or(id, |i| bodies[i].node).index()]);
            let own = Mat4::from_rotation_translation(place.1, place.0).inverse();
            let to_body = own * worlds[id.index()];
            let copies: Vec<Mat4> = match mesh.instances.as_deref() {
                Some(all) => all.transforms.iter().map(|t| to_body * *t).collect(),
                None => vec![to_body],
            };
            let parts = copies.into_iter().map(|m| bare(&mesh.geometry, m));
            if let Some(owner) = owner {
                meshes[owner].extend(parts.map(|g| (id, g)));
                continue;
            }
            let body = phys::RigidBodyBuilder::fixed().pose(pose_of(place));
            let handle = world.bodies.insert(body);
            for part in parts {
                around = around.union(part.bounds().transformed(&(own.inverse())));
                for shape in shapes(&part, false) {
                    world.insert_collider(rules(shape, 0.0, 0.0), Some(handle));
                }
            }
            set.push(Part {
                handle,
                node: id,
                name: scene.title(id),
                shape,
                middle: Vec3::ZERO,
                ball: None,
            });
        }

        let mut smallest = f32::INFINITY;
        let mut falling = Vec::new();
        for (body, meshes) in bodies.iter().zip(meshes) {
            let (place, shape) = split(worlds[body.node.index()]);
            let builder = phys::RigidBodyBuilder::kinematic_position_based()
                .pose(pose_of(place))
                .ccd_enabled(true);
            let handle = world.bodies.insert(builder);
            let mut mass = MassProperties::default();
            let mut bounds = Aabb::EMPTY;
            for (_, part) in &meshes {
                bounds = bounds.union(part.bounds());
                let shapes = shapes(part, true);
                mass += mass_of(part, &shapes, body.density);
                for shape in shapes {
                    let collider = rules(shape, body.friction, body.bounce);
                    world.insert_collider(collider, Some(handle));
                }
            }
            if !meshes.is_empty() {
                smallest = smallest.min(bounds.size().length());
                around = around.union(bounds.transformed(&worlds_place(place)));
            }
            world.bodies[handle].set_additional_mass_properties(mass, false);
            falling.push(Part {
                handle,
                node: body.node,
                name: scene.title(body.node),
                shape,
                middle: bounds.center(),
                ball: match meshes.as_slice() {
                    [(_, one)] => ball_of(one, &one.report()),
                    _ => None,
                },
            });
        }
        let settings = &mut world.integration_parameters;
        settings.dt = 1.0 / RATE;
        settings.num_solver_iterations = PARTS;
        settings.length_unit = smallest.clamp(0.01, 1.0);
        // Contacts are springs. Small things need stiffer ones, or they sink into each other.
        let stiff = (60.0 / settings.length_unit.sqrt()).min(200.0);
        settings.contact_softness.natural_frequency = stiff;
        settings.static_contact_softness.natural_frequency = (stiff * 2.0).min(240.0);
        // Fast things do not go through thin ones.
        settings.max_ccd_substeps = 4;
        Self {
            world,
            set,
            lowest: around.min.y,
            hits: Vec::new(),
            starts_in: vec![None; falling.len()],
            still_from: vec![None; falling.len()],
            falling,
        }
    }

    fn places(&self) -> impl Iterator<Item = (Vec3, Quat)> {
        self.falling.iter().map(|part| {
            let pose = self.world.bodies[part.handle].position();
            let turn = Quat::from_array(pose.rotation.to_array());
            (vec3_of(pose.translation), turn.normalize())
        })
    }

    /// Goes from `time` one step on, while the set goes from `before` to `after`.
    fn step(&mut self, bodies: &[Body], before: &Scene, after: &Scene, time: f32) {
        let [old, new] = [before, after].map(Scene::world_matrices);
        let place = |all: &[Mat4], node: NodeId| split(all[node.index()]).0;
        for part in &self.set {
            if old[part.node.index()] != new[part.node.index()] {
                let to = pose_of(place(&new, part.node));
                let rigid = &mut self.world.bodies[part.handle];
                // What stands still holds better.
                rigid.set_body_type(phys::RigidBodyType::KinematicPositionBased, true);
                rigid.set_next_kinematic_position(to);
            }
        }
        let mut released = Vec::new();
        for (i, (part, body)) in self.falling.iter().zip(bodies).enumerate() {
            let rigid = &mut self.world.bodies[part.handle];
            if rigid.is_dynamic() {
                continue;
            }
            let (from, to) = (place(&old, body.node), place(&new, body.node));
            if time + 0.5 / RATE < body.from {
                rigid.set_next_kinematic_position(pose_of(to));
                continue;
            }
            released.push(i);
            let turn = to.1 * from.1.inverse();
            let turn = if turn.w < 0.0 { -turn } else { turn };
            let spin = turn.to_scaled_axis() * RATE + body.spin;
            rigid.set_body_type(phys::RigidBodyType::Dynamic, true);
            rigid.set_position(pose_of(from), true);
            rigid.set_angvel(vector(spin), true);
            // The speed is that of the center of mass, which goes around when the thing turns.
            let arm = vec3_of(rigid.center_of_mass()) - from.0;
            let speed = (to.0 - from.0) * RATE + body.speed + spin.cross(arm);
            rigid.set_linvel(vector(speed), true);
        }

        self.roll(bodies);
        let events = Hits::default();
        self.world.step_with_events(&(), &events);
        for (a, b, at, speed) in events.0.into_inner().unwrap_or_default() {
            self.hit(time, a, b, at, speed);
        }
        for i in released {
            self.starts_in[i] = self.deepest(i);
        }
        for (part, still) in self.falling.iter().zip(&mut self.still_from) {
            let rigid = &self.world.bodies[part.handle];
            if rigid.is_dynamic() && rigid.is_sleeping() {
                still.get_or_insert(time);
            } else {
                *still = None;
            }
        }
    }

    /// Balls that roll become slower, because the ground gives way below them.
    fn roll(&mut self, bodies: &[Body]) {
        for (part, body) in self.falling.iter().zip(bodies) {
            let Some(radius) = part.ball else { continue };
            let rigid = &self.world.bodies[part.handle];
            let touches = (rigid.colliders().iter())
                .flat_map(|c| self.world.narrow_phase.contact_pairs_with(*c))
                .any(ContactPair::has_any_active_contact);
            if !rigid.is_dynamic() || rigid.is_sleeping() || !touches {
                continue;
            }
            let spin = vec3_of(rigid.angvel());
            let less = body.friction * ROLL * 9.81 / (0.4 * radius) / RATE;
            let spin = spin.normalize_or_zero() * (spin.length() - less).max(0.0);
            self.world.bodies[part.handle].set_angvel(vector(spin), false);
        }
    }

    fn name(&self, handle: RigidBodyHandle) -> Option<(&str, bool)> {
        let find = |parts: &'_ [Part]| parts.iter().position(|p| p.handle == handle);
        if let Some(i) = find(&self.falling) {
            return Some((&self.falling[i].name, true));
        }
        find(&self.set).map(|i| (self.set[i].name.as_str(), false))
    }

    fn hit(&mut self, time: f32, a: RigidBodyHandle, b: RigidBodyHandle, at: Vec3, speed: f32) {
        let (Some((a, falls)), Some((b, _))) = (self.name(a), self.name(b)) else {
            return;
        };
        let names = if falls { [a, b] } else { [b, a] }.map(str::to_owned);
        // A thing of many parts touches with each of them.
        let same = |h: &&mut Hit| h.names == names && time - h.time < 0.04;
        if let Some(hit) = self.hits.iter_mut().rev().find(same) {
            if speed > hit.speed {
                (hit.speed, hit.at) = (speed, at);
            }
            return;
        }
        self.hits.push(Hit {
            time,
            at,
            speed,
            names,
        });
    }

    /// What a thing is inside of now.
    fn deepest(&self, i: usize) -> Option<(String, f32)> {
        let handle = self.falling[i].handle;
        let mut deepest: Option<(String, f32)> = None;
        for collider in self.world.bodies[handle].colliders() {
            for pair in self.world.narrow_phase.contact_pairs_with(*collider) {
                let Some((_, contact)) = pair.find_deepest_contact() else {
                    continue;
                };
                let depth = -contact.dist;
                let other = if pair.collider1 == *collider {
                    pair.collider2
                } else {
                    pair.collider1
                };
                let limit = (self.world.integration_parameters.length_unit * 0.02).min(2e-3);
                if depth <= deepest.as_ref().map_or(limit, |d| d.1) {
                    continue;
                }
                let other = self.world.colliders[other].parent();
                if let Some((name, _)) = other.and_then(|o| self.name(o)) {
                    deepest = Some((name.to_owned(), depth));
                }
            }
        }
        deepest
    }

    fn landings(&self, places: &[(Vec3, Quat)], bodies: &[Body]) -> Vec<Landing> {
        let count = self.falling.len();
        (self.falling.iter().zip(bodies).enumerate())
            .map(|(i, (part, body))| {
                let middle = |step: usize| {
                    let (at, turn) = places[step * count + i];
                    at + turn * part.middle
                };
                let steps = places.len() / count;
                let is_lost = |step: &usize| middle(*step).y < self.lowest - 0.5;
                let first = ((body.from * RATE) as usize).min(steps - 1);
                Landing {
                    name: part.name.clone(),
                    rest: self.still_from[i],
                    at: middle(steps - 1),
                    lost: (first..steps).find(is_lost).map(|s| s as f32 / RATE),
                    starts_in: self.starts_in[i].clone(),
                }
            })
            .collect()
    }
}

fn worlds_place(place: (Vec3, Quat)) -> Mat4 {
    Mat4::from_rotation_translation(place.1, place.0)
}

/// Only the places and the triangles.
fn bare(g: &Geometry, m: Mat4) -> Geometry {
    let normals = vec![Vec3::Y; g.positions.len()];
    let bare = Geometry::new(g.positions.clone(), normals, Vec::new(), g.indices.clone());
    bare.transform(m)
}

/// Friction and bounce belong to what falls, and the set takes them over.
fn rules(shape: phys::SharedShape, friction: f32, bounce: f32) -> phys::ColliderBuilder {
    phys::ColliderBuilder::new(shape)
        .density(0.0)
        .friction(friction)
        .friction_combine_rule(phys::CoefficientCombineRule::Max)
        .restitution(bounce)
        .restitution_combine_rule(phys::CoefficientCombineRule::Max)
        .active_events(phys::ActiveEvents::COLLISION_EVENTS)
}

/// The shapes for the library. What falls has to be made of parts without dents, because the library
/// cannot tell the inside of others.
fn shapes(g: &Geometry, falls: bool) -> Vec<phys::SharedShape> {
    let report: Report = g.report();
    // Doubled points would disturb the hull.
    let (place_of, count) = places(&g.positions);
    let mut points = vec![phys::Vector::ZERO; count];
    for (p, i) in g.positions.iter().zip(&place_of) {
        points[*i as usize] = vector(*p);
    }
    let triangles = g.indices.as_chunks::<3>().0.iter();
    let triangles = triangles.map(|t| t.map(|i| place_of[i as usize]));
    let triangles: Vec<[u32; 3]> = (triangles)
        .filter(|[a, b, c]| a != b && b != c && c != a)
        .collect();
    if let Some(radius) = ball_of(g, &report) {
        // A real ball, because one with corners does not roll far.
        let ball = phys::SharedShape::ball(radius);
        return vec![moved(ball, g.bounds().center())];
    }
    let half = g.bounds().size() * 0.5;
    if report.is_closed() && report.volume > half.element_product() * 8.0 * 0.9999 {
        let cuboid = phys::SharedShape::cuboid(half.x, half.y, half.z);
        return vec![moved(cuboid, g.bounds().center())];
    }
    let flat = g.bounds().size().min_element() < g.bounds().size().max_element() * 1e-5;
    let hull = (!flat).then(|| phys::SharedShape::convex_hull(&points));
    let hull = hull.flatten();
    let volume = |shape: &phys::SharedShape| shape.mass_properties(1.0).mass();
    if let Some(hull) = &hull
        && (falls && !report.is_closed()
            || report.is_closed() && report.volume > volume(hull) * 0.98)
    {
        return vec![hull.clone()];
    }
    if falls && report.is_closed() {
        let settings = VHACDParameters {
            concavity: 0.002,
            resolution: 96,
            max_convex_hulls: 64,
            ..VHACDParameters::default()
        };
        let parts =
            phys::SharedShape::convex_decomposition_with_params(&points, &triangles, &settings);
        if let Some(parts) = parts.as_compound() {
            return parts.shapes().iter().map(|(_, s)| s.clone()).collect();
        }
    }
    let flags = if report.is_closed() {
        TriMeshFlags::FIX_INTERNAL_EDGES
    } else {
        TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED
    };
    let mesh = phys::SharedShape::trimesh_with_flags(points, triangles, flags);
    mesh.into_iter().collect()
}

fn moved(shape: phys::SharedShape, to: Vec3) -> phys::SharedShape {
    if to.length() < 1e-6 {
        return shape;
    }
    phys::SharedShape::compound(vec![(phys::Pose::from_translation(vector(to)), shape)])
}

/// The radius of a mesh that is a ball.
fn ball_of(g: &Geometry, report: &Report) -> Option<f32> {
    let center = g.bounds().center();
    let far = (g.positions.iter()).map(|p| p.distance(center));
    let (low, high) = far.fold((f32::INFINITY, 0.0), |(a, b): (f32, f32), d| {
        (a.min(d), b.max(d))
    });
    let whole = 4.0 / 3.0 * std::f32::consts::PI * high.powi(3);
    (report.is_closed() && low > high * 0.995 && report.volume > whole * 0.9).then_some(high)
}

/// From the mesh itself where it is closed: a cup is light, and its handle pulls it to one side.
fn mass_of(g: &Geometry, shapes: &[phys::SharedShape], density: f32) -> MassProperties {
    if g.report().is_closed() {
        let points: Vec<_> = g.positions.iter().map(|p| vector(*p)).collect();
        return MassProperties::from_trimesh(density, &points, g.indices.as_chunks::<3>().0);
    }
    shapes.iter().map(|s| s.mass_properties(density)).sum()
}

/// Two bodies, the place where they meet, and how fast.
type Meeting = (RigidBodyHandle, RigidBodyHandle, Vec3, f32);

/// Collects the hits of a step.
#[derive(Default)]
struct Hits(Mutex<Vec<Meeting>>);

impl phys::EventHandler for Hits {
    fn handle_collision_event(
        &self,
        bodies: &phys::RigidBodySet,
        colliders: &phys::ColliderSet,
        event: phys::CollisionEvent,
        pair: Option<&ContactPair>,
    ) {
        let (true, Some(pair)) = (event.started(), pair) else {
            return;
        };
        let Some((manifold, contact)) = pair.find_deepest_contact() else {
            return;
        };
        let [a, b] = [pair.collider1, pair.collider2].map(|c| &colliders[c]);
        let (Some(first), Some(second)) = (a.parent(), b.parent()) else {
            return;
        };
        // A contact is in the space of the part that touches.
        let place = manifold
            .subshape_pos1()
            .copied()
            .unwrap_or(phys::Pose::IDENTITY);
        let at = *a.position() * place * contact.local_p1;
        let [va, vb] = [first, second].map(|h| bodies[h].velocity_at_point(at));
        let speed = (va - vb).dot(manifold.data.normal).abs();
        if speed > SOFT
            && let Ok(mut all) = self.0.lock()
        {
            all.push((first, second, vec3_of(at), speed));
        }
    }

    fn handle_contact_force_event(
        &self,
        _: f32,
        _: &phys::RigidBodySet,
        _: &phys::ColliderSet,
        _: &ContactPair,
        _: f32,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _: &phys::SoftBodySet, _: &phys::SoftBodyTearEvent) {}
}
