//! Films with actors: they walk to their marks, sit down, take things, look at each other, and
//! cameras show them by the names of the shots.

mod actor;
mod gait;
mod review;
mod shot;
mod talk;

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};

use crate::{Aabb, Body, Camera, Falling, Model, ModelInstance, Motion, NodeId, Scene, Swing};
use actor::{Actor, Goal, Posture, Reach, World};
use gait::{Spot, ease, turned, yaw_of};
pub use review::{Flaw, FlawKind};
pub use shot::Shot;
use talk::Said;
pub use talk::{Line, SoundError, Subtitle};

/// An actor of a [`Play`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Role(pub(crate) usize);

/// A hand of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
}

/// Where a hand holds a thing, see [`Play::bring`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// In front of the chest.
    Chest,
    /// At the mouth.
    Mouth,
}

/// What an actor looks at, with its eyes and its head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Look {
    /// To where the body points. The default.
    Ahead,
    At(Vec3),
    /// Into the eyes of someone.
    Role(Role),
    Camera,
    /// At a thing of the set, wherever it is carried, rolls or falls to.
    Node(NodeId),
}

/// Small moves on top of all others, see [`Play::gesture`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gesture {
    /// Yes.
    Nod,
    /// No.
    Shake,
    /// The head to one side: a question, a doubt.
    Tilt,
    Bow,
    /// With the free hand.
    Wave,
    Point(Vec3),
    /// A hand at the chin.
    Think,
}

/// Why a model cannot act.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CastError {
    /// It is not a VRM character, or this bone is not there.
    NoBone(String),
}

impl std::fmt::Display for CastError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self::NoBone(bone) = self;
        write!(
            f,
            "the model has no bone {bone:?}: actors are VRM characters"
        )
    }
}

impl std::error::Error for CastError {}

/// What becomes of a thing that actors take.
#[derive(Debug, Clone, Copy)]
enum Held {
    By(Role, usize),
    /// Its middle is here, turned by this angle from the start.
    Lies(Vec3, f32),
}

/// A thing of the set that actors take.
#[derive(Debug, Clone)]
struct Prop {
    node: NodeId,
    /// At the start, in the world
    world: Mat4,
    bounds: Aabb,
    /// From when on it is where
    states: Vec<(f32, Held)>,
    /// How far it was away from its new place at each change. It goes there softly.
    gaps: Vec<Vec3>,
}

/// The script of a scene. Each call says who does what from when on, in seconds, and returns when it
/// is done. So the next one can begin then, or earlier.
///
/// ```rust,ignore
/// let mut play = Play::new(room);
/// let aoi = play.cast("Aoi", girl, vec3(-2.0, 0.0, 1.0), table)?;
/// let ren = play.cast("Ren", boy, vec3(2.0, 0.0, 0.0), table)?;
/// play.look(aoi, 0.0, Look::Role(ren));
/// let t = play.walk(aoi, 0.5, &[vec3(-0.6, 0.0, 0.6)]);
/// let t = play.kneel(aoi, t, cushion, table);
/// let t = play.take(aoi, t + 0.5, Hand::Right, cup);
/// let t = play.sip(aoi, t, Hand::Right);
/// play.gesture(ren, t, Gesture::Nod);
/// play.cut(0.0, Shot::Wide);
/// play.cut(t - 3.0, Shot::Close(aoi));
/// let film = play.ready(t + 2.0);
/// // in render_frame
/// let (scene, camera) = film.at(frame.seconds());
/// ```
///
/// Actors are VRM characters. Places are in meters, on the ground where the feet are. Feet do not
/// slide, and hands reach the things, as far as arms are long.
#[derive(Debug, Clone)]
pub struct Play {
    set: Scene,
    actors: Vec<Actor>,
    props: Vec<Prop>,
    cuts: Vec<(f32, Shot)>,
    lines: Vec<Said>,
    bodies: Vec<Body>,
    /// The last cut that `direct` made
    directed: Option<f32>,
    front: Vec3,
    aspect: f32,
}

impl Play {
    /// A play in a set, without actors. Name the nodes of things that actors take.
    pub fn new(set: Scene) -> Self {
        Self {
            set,
            actors: Vec::new(),
            props: Vec::new(),
            cuts: Vec::new(),
            lines: Vec::new(),
            bodies: Vec::new(),
            directed: None,
            front: Vec3::Z,
            aspect: 16.0 / 9.0,
        }
    }

    /// The set, for its nodes: `play.set().find("cup")`.
    pub fn set(&self) -> &Scene {
        &self.set
    }

    /// The side from which the audience looks, where the set is open. Cameras stay on it, so that
    /// left stays left. Default +Z.
    pub fn front(mut self, front: Vec3) -> Self {
        self.front = front.with_y(0.0).normalize_or(Vec3::Z);
        self
    }

    /// The width of the picture divided by its height. Default 16:9.
    pub fn aspect(mut self, aspect: f32) -> Self {
        self.aspect = aspect.max(0.1);
        self
    }

    /// Puts an actor on its first mark, from where it looks toward a place.
    pub fn cast(
        &mut self,
        name: &str,
        model: Model,
        at: Vec3,
        toward: Vec3,
    ) -> Result<Role, CastError> {
        let spot = Spot {
            at,
            yaw: yaw_of(toward - at),
        };
        let seed = self.actors.len() as u32 + 1;
        let actor = Actor::new(name, model, spot, seed).map_err(CastError::NoBone)?;
        self.actors.push(actor);
        Ok(Role(self.actors.len() - 1))
    }

    fn actor(&mut self, role: Role) -> &mut Actor {
        &mut self.actors[role.0]
    }

    /// Walks over these places and stops at the last one. Give places on the way around tables and
    /// people. Someone who sits stands up first.
    pub fn walk(&mut self, role: Role, time: f32, places: &[Vec3]) -> f32 {
        self.walk_at(role, time, places, 1.0)
    }

    /// [`Play::walk`] with a speed: 0.6 for a stroll, 1 for a calm walk of about 1 m/s, 1.6 in a
    /// hurry.
    pub fn walk_at(&mut self, role: Role, time: f32, places: &[Vec3], speed: f32) -> f32 {
        let time = self.stand(role, time);
        self.actor(role).way.walk(time, places, speed)
    }

    /// Turns on the spot until it looks toward a place.
    pub fn turn(&mut self, role: Role, time: f32, toward: Vec3) -> f32 {
        let time = self.stand(role, time);
        let way = &mut self.actor(role).way;
        let yaw = yaw_of(toward - way.end().1.at);
        way.turn(time, yaw)
    }

    /// Goes to a chair and sits down. `seat` is the middle of its upper side.
    pub fn sit(&mut self, role: Role, time: f32, seat: Vec3, toward: Vec3) -> f32 {
        let ground = self.actor(role).way.end().1.at.y;
        let posture = Posture::Sit(seat.y - ground);
        self.settle(role, time, seat.with_y(ground), toward, posture, 1.2)
    }

    /// Goes to a cushion or a place on the ground and kneels down, as people sit in Japan. `place` is
    /// the middle of its upper side.
    pub fn kneel(&mut self, role: Role, time: f32, place: Vec3, toward: Vec3) -> f32 {
        self.settle(role, time, place, toward, Posture::Kneel, 1.9)
    }

    fn settle(
        &mut self,
        role: Role,
        time: f32,
        place: Vec3,
        toward: Vec3,
        posture: Posture,
        long: f32,
    ) -> f32 {
        let time = self.stand(role, time);
        let actor = self.actor(role);
        let front = (toward - place).with_y(0.0).normalize_or(Vec3::Z);
        // The feet stand before a chair, and the toes on a cushion.
        let mark = place + front * actor.before_seat(posture);
        let time = if actor.way.end().1.at.distance(mark) > 0.02 {
            actor.way.walk(time, &[mark], 1.0)
        } else {
            time
        };
        let time = actor.way.turn(time, yaw_of(front));
        actor.postures.push((time, time + long, posture));
        time + long
    }

    /// Stands up. It takes no time when it stands already.
    pub fn stand(&mut self, role: Role, time: f32) -> f32 {
        let actor = self.actor(role);
        let since = actor.postures.last().map_or(0.0, |p| p.1);
        let time = time.max(since).max(actor.way.end().0);
        if actor.last_posture() == Posture::Stand {
            return time;
        }
        let long = if actor.last_posture() == Posture::Kneel {
            1.8
        } else {
            1.1
        };
        actor.postures.push((time, time + long, Posture::Stand));
        time + long
    }

    /// Looks at something from now on.
    pub fn look(&mut self, role: Role, time: f32, look: Look) {
        let looks = &mut self.actor(role).looks;
        let i = looks.partition_point(|(t, _)| *t <= time);
        looks.insert(i, (time, look));
    }

    /// A small move of the head, the back or a free hand.
    pub fn gesture(&mut self, role: Role, time: f32, gesture: Gesture) -> f32 {
        let (long, goal) = match gesture {
            Gesture::Nod => (0.9, None),
            Gesture::Shake => (1.2, None),
            Gesture::Tilt => (1.6, None),
            Gesture::Bow => (2.0, None),
            Gesture::Wave => (2.2, Some(Goal::Wave)),
            Gesture::Point(to) => (1.8, Some(Goal::Point(to))),
            Gesture::Think => (2.6, Some(Goal::Think)),
        };
        let actor = self.actor(role);
        actor.gestures.push((time, time + long, gesture));
        if let Some(goal) = goal {
            let side = actor.free_hand(time);
            let list = &mut actor.hands[side];
            let mut add = |start: f32, end: f32, goal: Goal| {
                list.push(Reach {
                    start,
                    end,
                    goal,
                    holds: false,
                });
            };
            add(time, time + 0.45, goal);
            add(time + long - 0.5, time + long, Goal::Rest);
            list.sort_by(|a, b| a.start.total_cmp(&b.start));
        }
        time + long
    }

    /// Plays a motion of a `.vrma` file over the rest, faded in and out. The feet stay on their marks.
    pub fn perform(&mut self, role: Role, time: f32, motion: &Motion) -> f32 {
        let end = time + motion.duration;
        self.actor(role)
            .motions
            .push((time, Arc::new(motion.clone())));
        end
    }

    /// A mood from now on: `happy`, `sad`, `angry`, `surprised`, `relaxed` with a strength of
    /// `0..1`, see [`Expression::with`](crate::Expression::with). 0 ends it.
    pub fn feel(&mut self, role: Role, time: f32, mood: &str, strength: f32) {
        let moods = &mut self.actor(role).moods;
        let i = moods.partition_point(|(t, _, _)| *t <= time);
        moods.insert(i, (time, mood.to_owned(), strength));
    }

    fn reach(
        &mut self,
        role: Role,
        hand: usize,
        time: f32,
        long: f32,
        goal: Goal,
        holds: bool,
    ) -> f32 {
        let list = &mut self.actor(role).hands[hand];
        let start = time.max(list.last().map_or(0.0, |r| r.end));
        let end = start + long;
        list.push(Reach {
            start,
            end,
            goal,
            holds,
        });
        end
    }

    fn prop(&mut self, node: NodeId) -> usize {
        if let Some(i) = self.props.iter().position(|p| p.node == node) {
            return i;
        }
        let worlds = self.set.world_matrices();
        let mut bounds = Aabb::EMPTY;
        for id in std::iter::once(node).chain(self.set.descendants(node)) {
            if let Some(mesh) = self.set[id].as_mesh() {
                bounds = bounds.union(mesh.bounds(&worlds[id.index()]));
            }
        }
        let world = worlds[node.index()];
        if bounds.min.x > bounds.max.x {
            let at = world.w_axis.truncate();
            bounds = Aabb { min: at, max: at };
        }
        self.props.push(Prop {
            node,
            world,
            bounds,
            states: vec![(f32::NEG_INFINITY, Held::Lies(bounds.center(), 0.0))],
            gaps: Vec::new(),
        });
        self.props.len() - 1
    }

    /// Takes a thing of the set into a hand and holds it before the chest. It has to be near enough:
    /// an arm is about 60 cm long.
    pub fn take(&mut self, role: Role, time: f32, hand: Hand, thing: NodeId) -> f32 {
        let side = hand.side();
        let i = self.prop(thing);
        let before = self.props[i].states.last().map_or(0.0, |s| s.0);
        let place = self.props[i].middle(f32::INFINITY);
        // Someone gives it: the hand comes to where it is then.
        let place = place.unwrap_or(self.props[i].bounds.center());
        let holds = self.reach(role, side, time.max(before), 0.7, Goal::At(place), true);
        self.props[i].states.push((holds, Held::By(role, side)));
        self.reach(role, side, holds + 0.1, 0.7, Goal::Own(Place::Chest), true)
    }

    /// Brings the thing in a hand somewhere else.
    pub fn bring(&mut self, role: Role, time: f32, hand: Hand, place: Place) -> f32 {
        self.reach(role, hand.side(), time, 0.7, Goal::Own(place), true)
    }

    /// Drinks from the cup in a hand, and holds it before the chest again.
    pub fn sip(&mut self, role: Role, time: f32, hand: Hand) -> f32 {
        let there = self.bring(role, time, hand, Place::Mouth);
        self.bring(role, there + 1.1, hand, Place::Chest)
    }

    /// Puts the thing in a hand down. `place` is where its lower side stands.
    pub fn put(&mut self, role: Role, time: f32, hand: Hand, place: Vec3) -> f32 {
        let side = hand.side();
        let holds = |p: &Prop| matches!(p.states.last(), Some((_, Held::By(r, s))) if (*r, *s) == (role, side));
        let Some(i) = self.props.iter().position(holds) else {
            return time;
        };
        let high = self.props[i].bounds.size().y * 0.5;
        let middle = place + Vec3::Y * high;
        let down = self.reach(role, side, time, 0.8, Goal::At(middle), true);
        let turn = self.actors[role.0].way.middle(down).spot.yaw;
        let since = self.props[i].states.last().map_or(down, |s| s.0);
        let turn = turned(self.actors[role.0].way.middle(since).spot.yaw, turn);
        self.props[i].states.push((down, Held::Lies(middle, turn)));
        self.reach(role, side, down + 0.12, 0.7, Goal::Rest, false)
    }

    /// Lets a thing of the set fall, roll or fly, see [`Falling`]: `Body::new(ball).from(12.0)
    /// .speed(2.0, 0.0, 0.0)`. Before [`Body::from`] it is where the set has it. It hits the set and other
    /// things that fall, but not the actors. Let someone look at it with [`Look::Node`].
    pub fn fall(&mut self, body: Body) {
        self.bodies.push(body);
    }

    /// Shows this shot from now on. The first one begins at 0.
    pub fn cut(&mut self, time: f32, shot: Shot) {
        let i = self.cuts.partition_point(|(t, _)| *t <= time);
        self.cuts.insert(i, (time, shot));
    }

    /// Works out the whole film: the cameras, and the hair and the skirts of all actors.
    pub fn ready(self, seconds: f32) -> Film {
        Film::new(self, seconds)
    }
}

impl Prop {
    /// Where its middle is, unless someone holds it.
    fn middle(&self, time: f32) -> Option<Vec3> {
        let i = self.states.partition_point(|(t, _)| *t <= time);
        match self.states[i.max(1) - 1].1 {
            Held::Lies(at, _) => Some(at),
            Held::By(..) => None,
        }
    }
}

/// The moments in a second for which the eyes of all actors are known.
const EYES: f32 = 30.0;

/// A play that is ready to be filmed, see [`Play::ready`].
#[derive(Debug, Clone)]
pub struct Film {
    play: Play,
    seconds: f32,
    /// The eyes of each actor when it looks ahead
    eyes: Vec<Vec<Vec3>>,
    shots: Vec<shot::Framed>,
    swings: Vec<Swing>,
    falling: Falling,
}

impl World for Film {
    fn eyes_of(&self, role: Role, time: f32) -> Vec3 {
        let list = &self.eyes[role.0];
        let at = (time * EYES).clamp(0.0, (list.len() - 1) as f32);
        let i = at as usize;
        list[i].lerp(list[(i + 1).min(list.len() - 1)], at.fract())
    }

    fn node(&self, node: NodeId, time: f32) -> Vec3 {
        // Who holds it is not known here, so it is where the hand took it.
        if let Some(prop) = self.play.props.iter().find(|p| p.node == node) {
            let i = prop.states.partition_point(|(t, _)| *t <= time).max(1) - 1;
            return match prop.states[i].1 {
                Held::Lies(at, _) => at,
                Held::By(role, _) => {
                    let front = self.play.actors[role.0].way.middle(time).spot.front();
                    self.eyes_of(role, time) + front * 0.25 - Vec3::Y * 0.3
                }
            };
        }
        self.falling
            .place(node, time)
            .unwrap_or_else(|| self.play.set.world_position(node))
    }

    fn camera(&self, time: f32) -> Vec3 {
        if self.shots.is_empty() {
            return self.play.front * 3.0 + Vec3::Y * 1.3;
        }
        self.camera_at(time).position
    }
}

impl Film {
    fn new(play: Play, seconds: f32) -> Self {
        let seconds = seconds.max(0.0);
        let falling = Falling::new(&play.set, seconds, play.bodies.iter().cloned());
        let mut film = Self {
            play,
            falling,
            seconds,
            eyes: Vec::new(),
            shots: Vec::new(),
            swings: Vec::new(),
        };
        let count = (seconds * EYES).ceil() as usize + 1;
        film.eyes = (film.play.actors.iter())
            .map(|actor| {
                let mut stage = Scene::new();
                let at = actor.model.add_to(&mut stage, None);
                (0..count)
                    .map(|i| {
                        actor.pose(&mut stage, &at, i as f32 / EYES, None);
                        actor.eyes(&stage, &at)
                    })
                    .collect()
            })
            .collect();
        film.shots = film.frame_all();
        film.swings = (film.play.actors.iter())
            .map(|actor| {
                Swing::new(&actor.model, seconds, |scene, at, time| {
                    actor.pose(scene, at, time, Some(&film));
                })
            })
            .collect();
        film.close_gaps();
        film
    }

    /// Measures how far each thing is from its new place when it changes hands.
    fn close_gaps(&mut self) {
        for i in 0..self.play.props.len() {
            for k in 0..self.play.props[i].states.len() {
                let gap = if k == 0 {
                    Vec3::ZERO
                } else {
                    let prop = &self.play.props[i];
                    let time = prop.states[k].0;
                    let (scene, places) = self.staged(time);
                    let middle = |k: usize| self.middle(&scene, &places, prop, k, time);
                    middle(k - 1) - middle(k)
                };
                self.play.props[i].gaps.push(gap);
            }
        }
    }

    /// The middle of a thing at a time, by its state `i`.
    fn middle(
        &self,
        scene: &Scene,
        places: &[ModelInstance],
        prop: &Prop,
        i: usize,
        time: f32,
    ) -> Vec3 {
        let (since, state) = prop.states[i];
        let at = match state {
            Held::Lies(at, _) => at,
            Held::By(role, side) => self.play.actors[role.0].palm(scene, &places[role.0], side),
        };
        let gap = prop.gaps.get(i).copied().unwrap_or(Vec3::ZERO);
        at + gap * (1.0 - ease((time - since) / 0.35))
    }

    /// What falls, for its [`Falling::hits`] and [`Falling::landings`].
    pub fn falling(&self) -> &Falling {
        &self.falling
    }

    /// The length in seconds.
    pub fn seconds(&self) -> f32 {
        self.seconds
    }

    /// The set with all actors at a time, and the camera.
    pub fn at(&self, time: f32) -> (Scene, Camera) {
        (self.scene(time), self.camera_at(time))
    }

    /// The mouth of an actor at a time, closed when it does not speak.
    pub fn mouth(&self, role: Role, time: f32) -> crate::Mouth {
        let mut lips = self.play.actors[role.0].lips.iter().rev();
        lips.find(|(start, _, lips)| (0.0..=lips.length() + 0.3).contains(&(time - start)))
            .map_or_else(crate::Mouth::default, |(start, _, lips)| {
                lips.at(time - start)
            })
    }

    /// The set with all actors at a time.
    pub fn scene(&self, time: f32) -> Scene {
        self.staged(time).0
    }

    fn staged(&self, time: f32) -> (Scene, Vec<ModelInstance>) {
        let mut scene = self.play.set.clone();
        let mut places = Vec::new();
        for (i, actor) in self.play.actors.iter().enumerate() {
            let at = actor.model.add_to(&mut scene, None);
            scene[at.root].name = Some(actor.name.as_str().into());
            actor.pose(&mut scene, &at, time, Some(self));
            actor
                .model
                .express(&mut scene, &at, &actor.face_at(time, self));
            if let Some(swing) = self.swings.get(i) {
                swing.apply(&mut scene, &at, time);
            }
            actor.model.set_time(&mut scene, &at, time);
            places.push(at);
        }
        self.falling.apply(&mut scene, time);
        for prop in &self.play.props {
            self.carry(&mut scene, &places, prop, time);
        }
        (scene, places)
    }

    /// Puts a thing where it is at a time.
    fn carry(&self, scene: &mut Scene, places: &[ModelInstance], prop: &Prop, time: f32) {
        let i = prop.states.partition_point(|(t, _)| *t <= time).max(1) - 1;
        if i == 0 {
            return;
        }
        // The angle from the start, over all who had it
        let mut yaw = 0.0;
        let (since, state) = prop.states[i];
        for s in &prop.states[..i] {
            if let Held::Lies(_, turn) = s.1 {
                yaw += turn;
            }
        }
        let place = self.middle(scene, places, prop, i, time);
        let (middle, tip) = match state {
            Held::Lies(_, turn) => (place, Quat::from_rotation_y(yaw + turn)),
            Held::By(role, side) => {
                let actor = &self.play.actors[role.0];
                let spot = |t: f32| actor.way.middle(t).spot;
                yaw += turned(spot(since).yaw, spot(time).yaw);
                // A cup at the mouth is tilted toward it.
                let tilt = actor.drinks(side, time) * 0.8;
                let across = spot(time).turn() * Vec3::NEG_X;
                let tip = Quat::from_axis_angle(across, tilt) * Quat::from_rotation_y(yaw);
                (place, tip)
            }
        };
        let center = prop.bounds.center();
        let world = Mat4::from_rotation_translation(tip, middle)
            * Mat4::from_translation(-center)
            * prop.world;
        let parent = scene[prop.node].parent();
        let parent = parent.map_or(Mat4::IDENTITY, |p| scene.world_matrix(p));
        let (scale, turn, at) = (parent.inverse() * world).to_scale_rotation_translation();
        let node = &mut scene[prop.node];
        (node.scale, node.rotation, node.position) = (scale, turn, at);
    }
}

impl Actor {
    /// How far a hand has a cup at the mouth, `0..1`.
    fn drinks(&self, side: usize, time: f32) -> f32 {
        let list = &self.hands[side];
        let i = list.partition_point(|r| r.start <= time);
        let is = |i: usize| {
            let own = i.checked_sub(1).and_then(|i| list.get(i));
            f32::from(u8::from(
                own.is_some_and(|r| matches!(r.goal, Goal::Own(Place::Mouth))),
            ))
        };
        let Some(now) = i.checked_sub(1).map(|i| list[i]) else {
            return 0.0;
        };
        let part = (time - now.start) / (now.end - now.start).max(1e-3);
        // It tilts after it is there, and is upright before it leaves.
        if is(i) > 0.0 {
            ease((part - 0.8) * 1.6)
        } else {
            is(i - 1) * (1.0 - ease(part * 2.5))
        }
    }
}
