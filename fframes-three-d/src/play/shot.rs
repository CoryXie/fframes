//! Cameras by the names of the shots.

use super::touch::{Part, parts};
use super::{Film, Role};
use crate::{Camera, ModelInstance, Object, Scene, Vec3, vec3};
use rayon::prelude::*;

/// What a camera shows. It finds its place itself: on the side of the audience, in front of the
/// faces, with nothing between.
#[derive(Debug, Clone)]
pub enum Shot {
    /// All actors from head to foot, on all the way that they go in the shot.
    Wide,
    /// Two people from the waist up.
    Two(Role, Role),
    /// One person from the waist up.
    Medium(Role),
    /// A face.
    Close(Role),
    /// Over the shoulder of the first one to the face of the second one.
    Over(Role, Role),
    /// Your own camera.
    Fixed(Camera),
}

/// A shot with its times and its camera.
#[derive(Debug, Clone)]
pub(super) struct Framed {
    pub start: f32,
    pub end: f32,
    pub shot: Shot,
    camera: Camera,
    /// Whom it follows, and where that one was for `camera`
    follows: Option<(Role, Vec3)>,
}

/// A mesh of the set, for lines of sight.
pub(super) struct Wall {
    pub name: String,
    is_closed: bool,
    low: Vec3,
    high: Vec3,
    triangles: Vec<[Vec3; 3]>,
}

impl Wall {
    /// Whether a place is inside of it: a line to the outside goes through it an odd number of times.
    pub fn holds(&self, p: Vec3) -> bool {
        if !self.is_closed || p.cmplt(self.low).any() || p.cmpgt(self.high).any() {
            return false;
        }
        // A direction that hits no edges of boxes
        let way = vec3(0.137, 1.0, 0.0713) * ((self.high - self.low).length() * 2.0);
        self.triangles.iter().filter(|t| crosses(t, p, way)).count() % 2 == 1
    }

    /// Whether it is between two places.
    pub fn hides(&self, from: Vec3, to: Vec3) -> bool {
        let way = to - from;
        let (mut near, mut far) = (0.0f32, 1.0f32);
        for i in 0..3 {
            let step = if way[i].abs() < 1e-9 { 1e-9 } else { way[i] };
            let (a, b) = (
                (self.low[i] - from[i]) / step,
                (self.high[i] - from[i]) / step,
            );
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        near <= far && self.triangles.iter().any(|t| crosses(t, from, way))
    }
}

/// The actors at a time.
pub(super) struct Crowd {
    time: f32,
    people: Vec<Vec<Wall>>,
    /// What everybody has besides the head: arms, clothes, bags
    own: Vec<Vec<[Vec3; 3]>>,
}

/// What can be before a face.
pub(super) struct Things<'a> {
    pub walls: &'a [Wall],
    pub crowds: &'a [Crowd],
}

/// Whether a line goes through a triangle (Möller and Trumbore 1997).
fn crosses([a, b, c]: &[Vec3; 3], from: Vec3, way: Vec3) -> bool {
    let (e, f) = (*b - *a, *c - *a);
    let p = way.cross(f);
    let det = e.dot(p);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = from - *a;
    let u = s.dot(p) / det;
    let q = s.cross(e);
    let v = way.dot(q) / det;
    let t = f.dot(q) / det;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)
}

impl Film {
    /// Where a face is, without the small moves.
    pub(super) fn head(&self, role: Role, time: f32) -> Vec3 {
        use super::World;
        self.eyes_of(role, time)
    }

    /// The meshes that can be in the way.
    pub(super) fn walls(&self) -> Vec<Wall> {
        let set = &self.play.set;
        let (worlds, visible) = (set.world_matrices(), set.visibilities());
        let props: Vec<_> = (self.play.props.iter())
            .flat_map(|p| std::iter::once(p.node).chain(set.descendants(p.node)))
            .collect();
        (set.nodes())
            .filter(|(id, _)| visible[id.index()] && !props.contains(id))
            .filter_map(|(id, node)| {
                let Object::Mesh(mesh) = &node.object else {
                    return None;
                };
                if super::ground::is_water(node.name.as_deref(), mesh) {
                    return None;
                }
                let world = worlds[id.index()];
                let copies = match mesh.instances.as_deref() {
                    Some(all) => all.transforms.iter().map(|t| world * *t).collect(),
                    None => vec![world],
                };
                let g = &mesh.geometry;
                let triangles: Vec<[Vec3; 3]> = (copies.iter())
                    .flat_map(|m| {
                        let all = g.indices.as_chunks::<3>().0.iter();
                        all.map(|t| t.map(|i| m.transform_point3(g.positions[i as usize])))
                    })
                    .collect();
                let all = || triangles.iter().flatten();
                Some(Wall {
                    name: set.title(id),
                    is_closed: g.report().is_closed(),
                    low: all().fold(Vec3::INFINITY, |a, p| a.min(*p)),
                    high: all().fold(Vec3::NEG_INFINITY, |a, p| a.max(*p)),
                    triangles,
                })
            })
            .collect()
    }

    /// The meshes of all actors as they are at a time.
    pub(super) fn crowd(&self, time: f32) -> Crowd {
        let (scene, places) = self.staged(time);
        self.crowd_of(&scene, &places, time)
    }

    pub(super) fn crowd_of(&self, scene: &Scene, places: &[ModelInstance], time: f32) -> Crowd {
        let people = (places.iter())
            .map(|at| {
                let ids = scene.descendants(at.root).into_iter();
                ids.filter(|id| scene[*id].visible)
                    .filter_map(|id| {
                        let g = scene.pose(id)?;
                        let all = g.indices.as_chunks::<3>().0.iter();
                        Some(Wall {
                            name: String::new(),
                            is_closed: false,
                            low: g.bounds().min,
                            high: g.bounds().max,
                            triangles: all.map(|t| t.map(|i| g.positions[i as usize])).collect(),
                        })
                    })
                    .collect()
            })
            .collect();
        let own = (self.play.actors.iter().zip(places).enumerate())
            .map(|(i, (actor, at))| {
                let eyes = self.head(Role(i), time);
                let far = 0.17 * actor.scale();
                let mut all = Vec::new();
                for (id, parts) in parts(&actor.model, scene, at) {
                    let Some(g) = scene.pose(id) else { continue };
                    for t in g.indices.as_chunks::<3>().0 {
                        let p = t.map(|i| g.positions[i as usize]);
                        // Collars and shoulders are always near.
                        let is_own = parts[t[0] as usize] != Part::Head;
                        if is_own && p[0].distance(eyes) > far && p[0].y > eyes.y - 0.5 {
                            all.push(p);
                        }
                    }
                }
                all
            })
            .collect();
        Crowd { time, people, own }
    }

    /// Finds the cameras of all shots.
    pub(super) fn frame_all(&self) -> Vec<Framed> {
        let mut cuts = self.play.cuts.clone();
        if cuts.is_empty() {
            cuts.push((0.0, Shot::Wide));
        }
        cuts[0].0 = 0.0;
        // The last cut of `direct` is of no use when the film ends right after it.
        let is_late = |c: &(f32, Shot)| self.seconds - c.0 < 1.0 && self.play.directed == Some(c.0);
        if cuts.len() > 1 && cuts.last().is_some_and(is_late) {
            cuts.pop();
        }
        let walls = self.walls();
        let ends: Vec<f32> = (cuts.iter().skip(1).map(|c| c.0))
            .chain([self.seconds.max(cuts[cuts.len() - 1].0)])
            .collect();
        (cuts.into_par_iter().zip(ends))
            .map(|((start, shot), end)| self.frame(shot, start, end, &walls))
            .collect()
    }

    fn frame(&self, shot: Shot, start: f32, end: f32, walls: &[Wall]) -> Framed {
        let times: Vec<f32> = (0..=6)
            .map(|i| start + (end - start) * i as f32 / 6.0)
            .collect();
        let crowds: Vec<Crowd> = if matches!(shot, Shot::Fixed(_)) {
            Vec::new()
        } else {
            times.par_iter().map(|t| self.crowd(*t)).collect()
        };
        let walls = &Things {
            walls,
            crowds: &crowds,
        };
        let actor = |role: Role| &self.play.actors[role.0];
        let front = self.play.front;
        let middle = f32::midpoint(start, end);
        // From where an actor is looked at: its face, but from the side of the audience
        let facing = |role: Role| {
            let own = actor(role).way.middle(middle).spot.front();
            (own, own.dot(front))
        };
        let (camera, follows) = match &shot {
            Shot::Fixed(camera) => (*camera, None),
            Shot::Close(role) | Shot::Medium(role) => {
                let is_close = matches!(shot, Shot::Close(_));
                let (up, down) = actor(*role).face();
                let scale = actor(*role).scale();
                let (fov, high, below) = if is_close {
                    (26.0f32, (up + down) * 1.75, 0.1 * (up + down))
                } else {
                    (30.0, 1.05 * scale, 0.25 * scale)
                };
                let eyes = self.head(*role, middle);
                let moves = (times.iter()).any(|t| self.head(*role, *t).distance(eyes) > 0.12);
                let target = eyes - Vec3::Y * below;
                let (own, side) = facing(*role);
                // Three quarters of the face, more of it for the audience
                let turn = if side > 0.8 { 18.0 } else { 38.0 };
                let toward = own.cross(front).y.signum() * turn;
                let camera = self.place(
                    walls,
                    &[(*role, times.as_slice())],
                    target,
                    own,
                    toward,
                    fov,
                    high,
                );
                (camera, moves.then_some((*role, eyes)))
            }
            Shot::Over(near, far_role) => {
                let (a, b) = (self.head(*near, middle), self.head(*far_role, middle));
                let scale = actor(*near).scale();
                let way = (b - a).with_y(0.0).normalize_or(Vec3::Z);
                let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
                let side = if side.dot(front) < 0.0 { -side } else { side };
                let (_, down) = actor(*far_role).face();
                let target = b.lerp(a, 0.12) - Vec3::Y * down * 0.7;
                let aspect = self.play.aspect;
                let mut best: Option<(f32, Camera)> = None;
                for back in [0.5f32, 0.9, 1.3, 0.2] {
                    for out in [0.32f32, 0.45, 0.6, 0.8, 1.0] {
                        let up = Vec3::Y * (0.06 + 0.08 * back);
                        let from = a + (side * out - way * back + up) * scale;
                        // The far one from the breast up
                        let far = from.distance(b);
                        let fov = 2.0 * (0.46 * actor(*far_role).scale() / far).atan();
                        let fov = fov.to_degrees().clamp(17.0, 34.0);
                        let camera = Camera::perspective(fov).position(from).look_at(target);
                        // How much of the picture the near head takes
                        let right = camera.right() * 0.17 * scale;
                        let edges = [a - right, a + right].map(|p| camera.project(p, aspect, 1.0));
                        let cover = if let [Some(l), Some(r)] = edges {
                            (r.x.clamp(0.0, aspect) - l.x.clamp(0.0, aspect)).abs() / aspect
                        } else {
                            0.0
                        };
                        let hidden = self.hidden(walls, from, &[(*far_role, times.as_slice())]);
                        let worse = hidden * 100.0 + (cover - 0.17).abs() * 30.0 + back + out;
                        if best.as_ref().is_none_or(|b| worse < b.0) {
                            best = Some((worse, camera));
                        }
                    }
                }
                (
                    best.map_or_else(|| Camera::perspective(32.0), |b| b.1),
                    None,
                )
            }
            Shot::Two(..) | Shot::Wide => {
                let roles: Vec<Role> = match &shot {
                    Shot::Two(a, b) => vec![*a, *b],
                    _ => (0..self.play.actors.len()).map(Role).collect(),
                };
                self.group(walls, &roles, &times, matches!(shot, Shot::Wide))
            }
        };
        Framed {
            start,
            end,
            shot,
            camera,
            follows,
        }
    }

    /// Several people, from the audience.
    fn group(
        &self,
        walls: &Things<'_>,
        roles: &[Role],
        times: &[f32],
        whole: bool,
    ) -> (Camera, Option<(Role, Vec3)>) {
        let front = self.play.front;
        let mut places = Vec::new();
        for role in roles {
            let actor = &self.play.actors[role.0];
            let (up, down) = actor.face();
            let wide = 0.32 * actor.scale();
            for t in times {
                let eyes = self.head(*role, *t);
                let top = eyes + Vec3::Y * up;
                let ground = actor.way.middle(*t).spot.at.y;
                let low = if whole {
                    eyes.with_y(ground)
                } else {
                    eyes - Vec3::Y * (down + 0.42 * actor.scale())
                };
                let side = Vec3::Y.cross(front) * wide;
                places.extend([top + side, top - side, low + side, low - side]);
            }
        }
        if places.is_empty() {
            places = vec![vec3(-1.0, 0.0, 0.0), vec3(1.0, 1.6, 0.0)];
        }
        let fov: f32 = if whole { 36.0 } else { 30.0 };
        let shown: Vec<(Role, &[f32])> = roles.iter().map(|r| (*r, times)).collect();
        // Two people who talk are seen from the side, all from the front.
        let base = match roles {
            [a, b] if !whole => {
                let way = self.head(*b, times[3]) - self.head(*a, times[3]);
                let side = way.with_y(0.0).cross(Vec3::Y).normalize_or(front);
                if side.dot(front) < 0.0 { -side } else { side }
            }
            _ => front,
        };
        let base = (base + front * 0.6).normalize_or(front);
        let mut best: Option<(f32, Camera)> = None;
        for degrees in [0.0f32, 12.0, -12.0, 25.0, -25.0, 40.0, -40.0] {
            for lift in [6.0f32, 14.0, 24.0] {
                let turn = glam::Quat::from_rotation_y(degrees.to_radians()) * base;
                let from = (turn + Vec3::Y * lift.to_radians().tan()).normalize_or(turn);
                let camera = fitted(&places, from, fov, self.play.aspect, 0.12);
                let hidden = self.hidden(walls, camera.position, &shown);
                let worse = hidden * 100.0 + degrees.abs() * 0.05 + (lift - 6.0) * 0.08;
                if best.as_ref().is_none_or(|b| worse < b.0) {
                    best = Some((worse, camera));
                }
            }
        }
        (best.map_or_else(|| Camera::perspective(fov), |b| b.1), None)
    }

    /// A camera around a face, where nothing is between them.
    #[allow(clippy::too_many_arguments)]
    fn place(
        &self,
        walls: &Things<'_>,
        shown: &[(Role, &[f32])],
        target: Vec3,
        front: Vec3,
        turn: f32,
        fov: f32,
        high: f32,
    ) -> Camera {
        let far = high * 0.5 / (fov.to_radians() * 0.5).tan();
        let mut best: Option<(f32, Camera)> = None;
        for more in [0.0f32, 12.0, -12.0, 25.0, -25.0, -40.0, 40.0, -60.0, -76.0] {
            for lift in [2.0f32, 10.0, -6.0, 20.0] {
                let angle = turn + more * if turn < 0.0 { -1.0 } else { 1.0 };
                let way = glam::Quat::from_rotation_y(angle.to_radians()) * front;
                let way = (way + Vec3::Y * lift.to_radians().tan()).normalize_or(way);
                let from = target + way * far;
                let camera = Camera::perspective(fov).position(from).look_at(target);
                let hidden = self.hidden(walls, from, shown);
                let behind = (-way.dot(self.play.front)).max(0.0) * 12.0;
                let worse = hidden * 100.0 + behind + more.abs() * 0.06 + (lift - 2.0).abs() * 0.12;
                if best.as_ref().is_none_or(|b| worse < b.0) {
                    best = Some((worse, camera));
                }
            }
        }
        best.map_or_else(|| Camera::perspective(fov), |b| b.1)
    }

    /// The part of the faces that a camera at `from` does not see, `0..1`.
    pub(super) fn hidden(&self, things: &Things<'_>, from: Vec3, shown: &[(Role, &[f32])]) -> f32 {
        let (mut all, mut no) = (0.0f32, 0.0f32);
        for (role, times) in shown {
            let actor = &self.play.actors[role.0];
            let (up, down) = actor.face();
            for t in *times {
                let off = |c: &&Crowd| (c.time - *t).abs();
                let crowd = (things.crowds.iter()).min_by(|a, b| off(a).total_cmp(&off(b)));
                let eyes = self.head(*role, *t);
                let spot = actor.way.middle(*t).spot;
                // Before the face, so that its own hair does not count
                let ahead = eyes + spot.front() * 0.04;
                for y in [up * 0.5, 0.0, -down] {
                    all += 1.0;
                    let to = ahead + Vec3::Y * y;
                    let by_people = crowd.is_some_and(|c| {
                        let others = c.people.iter().enumerate().filter(|(i, _)| *i != role.0);
                        let mut meshes = others.flat_map(|(_, meshes)| meshes);
                        meshes.any(|m| m.hides(from, to))
                    });
                    let by_own = crowd
                        .is_some_and(|c| c.own[role.0].iter().any(|t| crosses(t, from, to - from)));
                    if by_own || by_people || things.walls.iter().any(|w| w.hides(from, to)) {
                        no += 1.0;
                    }
                }
            }
        }
        no / all.max(1.0)
    }

    pub(super) fn shot_index(&self, time: f32) -> usize {
        self.shots.partition_point(|s| s.start <= time).max(1) - 1
    }

    /// The camera at a time. Close cameras follow someone who moves, softly.
    pub fn camera_at(&self, time: f32) -> Camera {
        self.view(time + self.play.skip)
    }

    /// The same with the times of the play.
    pub(super) fn view(&self, time: f32) -> Camera {
        let shot = &self.shots[self.shot_index(time)];
        let mut camera = shot.camera;
        if let Some((role, was)) = shot.follows {
            // The middle of a second around now, within the shot
            let mean = (-6..=6)
                .map(|k| self.head(role, (time + k as f32 * 0.09).clamp(shot.start, shot.end)))
                .sum::<Vec3>()
                / 13.0;
            camera.position += mean - was;
            camera.target += mean - was;
        }
        camera
    }

    /// The shots with their start and end in seconds.
    pub fn shots(&self) -> impl Iterator<Item = (f32, f32, &Shot)> {
        let skip = self.play.skip;
        let seen = self.shots.iter().filter(move |s| s.end > skip);
        seen.map(move |s| ((s.start - skip).max(0.0), s.end - skip, &s.shot))
    }
}

/// A camera that looks along `-from` and has all places in its picture, with a margin.
fn fitted(places: &[Vec3], from: Vec3, fov: f32, aspect: f32, margin: f32) -> Camera {
    let forward = -from;
    let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
    let up = right.cross(forward);
    let tall = (fov.to_radians() * 0.5).tan() * (1.0 - margin);
    let wide = tall * aspect;
    // Each side of the picture is a plane that all places are behind. Along each axis the two
    // planes give the place and the distance.
    let edge = |axis: Vec3, slope: f32| {
        let most = |sign: f32| {
            (places.iter())
                .map(|p| sign * p.dot(axis) - slope * p.dot(forward))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let (a, b) = (most(1.0), most(-1.0));
        ((a - b) * 0.5, -(a + b) * 0.5 / slope)
    };
    let ((x, far_x), (y, far_y)) = (edge(right, wide), edge(up, tall));
    let z = far_x.min(far_y);
    let position = right * x + up * y + forward * z;
    let deep = places.iter().map(|p| p.dot(forward)).sum::<f32>() / places.len() as f32 - z;
    Camera::perspective(fov)
        .position(position)
        .look_at(position + forward * deep.max(0.5))
}
