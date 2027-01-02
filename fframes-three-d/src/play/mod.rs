//! Films with actors: they walk to their marks, sit down, take things, look at each other, and
//! cameras show them by the names of the shots.

mod actor;
mod bag;
mod band;
mod dance;
mod gait;
mod ground;
mod leap;
mod music;
mod paths;
mod review;
mod shot;
mod stiff;
mod talk;
mod touch;
mod tricks;
#[cfg(not(target_arch = "wasm32"))]
mod voice;
mod whole;

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};

use crate::{Aabb, Body, Camera, Falling, Model, ModelInstance, Motion, NodeId, Scene, Swing};
use actor::{Actor, Goal, Grip, Posture, Reach, World};
pub use dance::{Arm, Blow, Count, Foot, Reply};
use gait::{Spot, ease, turned, yaw_of};
use ground::Ground;
pub use music::{Music, Tune};
pub use review::{Flaw, FlawKind};
pub use shot::Shot;
use talk::Said;
pub use talk::{Line, SoundError, Subtitle};
pub use touch::Dance;
use touch::Torso;
pub use tricks::{Bar, Beam, BeamMove, Exercise, Lift, RingMove, Rings, Trick};
#[cfg(not(target_arch = "wasm32"))]
pub use voice::{Voice, VoiceError, Voices};
pub use whole::{Ladder, Lying, Stroke};

/// An actor of a [`Play`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Role(pub(crate) usize);

/// A hand of an actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
    /// For boxes, trays and bowls.
    Both,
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
    By(Role, Hand),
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
    /// When someone wore it before
    bag: Option<bag::Bag>,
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
/// Actors are VRM characters. Places are in meters, on the ground where the feet are. The ground can
/// be a slope, a stair or a hill of the set: actors find its height themselves. Feet do not slide, and hands reach the things, as far as arms are long.
#[derive(Debug, Clone)]
pub struct Play {
    set: Scene,
    ground: Arc<Ground>,
    actors: Vec<Actor>,
    props: Vec<Prop>,
    hung: Vec<tricks::Hung>,
    cuts: Vec<(f32, Shot)>,
    lines: Vec<Said>,
    bodies: Vec<Body>,
    songs: Vec<music::Played>,
    /// How loud steps and hits are
    noises: f32,
    /// Hits that are heard: when and how hard
    bangs: Vec<(f32, f32)>,
    /// Where the film begins
    skip: f32,
    /// The last cut that `direct` made
    directed: Option<f32>,
    front: Vec3,
    aspect: f32,
}

impl Play {
    /// A play in a set, without actors. Name the nodes of things that actors take.
    pub fn new(set: Scene) -> Self {
        Self {
            ground: Arc::new(Ground::new(&set)),
            set,
            actors: Vec::new(),
            props: Vec::new(),
            hung: Vec::new(),
            cuts: Vec::new(),
            lines: Vec::new(),
            bodies: Vec::new(),
            songs: Vec::new(),
            noises: 0.0,
            bangs: Vec::new(),
            skip: 0.0,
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
        let actor =
            Actor::new(name, model, spot, seed, self.ground.clone()).map_err(CastError::NoBone)?;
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
        self.goes(role, time, places, speed)
    }

    /// Runs over these places, about 3 m/s, and stops at the last one. On stairs and for less than 2 m it
    /// walks fast.
    pub fn run(&mut self, role: Role, time: f32, places: &[Vec3]) -> f32 {
        self.run_at(role, time, places, 1.0)
    }

    /// [`Play::run`] with a speed: 0.7 for a jog, and 1.6 for a sprint.
    pub fn run_at(&mut self, role: Role, time: f32, places: &[Vec3], speed: f32) -> f32 {
        let time = self.stand(role, time);
        let (time, places) = self.around(role, time, places, paths::RUN * speed);
        let way = &mut self.actor(role).way;
        let end = way.run(time, &places, speed);
        way.walks.push((time, end));
        end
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
        let actor = self.actor(role);
        let front = (toward - seat).with_y(0.0).normalize_or(Vec3::Z);
        let before = actor.before_seat(Posture::Sit(0.4));
        let ground = actor.way.ground_at(seat + front * before);
        let posture = Posture::Sit(seat.y - ground);
        self.settle(role, time, seat.with_y(ground), toward, posture, 1.2)
    }

    /// Goes to a cushion or a place on the ground and kneels down, as people sit in Japan. `place` is
    /// the middle of its upper side.
    pub fn kneel(&mut self, role: Role, time: f32, place: Vec3, toward: Vec3) -> f32 {
        self.settle(role, time, place, toward, Posture::Kneel(0.0), 1.9)
    }

    /// Goes to a place on the ground and sits down there with the legs to the front.
    pub fn sit_on_ground(&mut self, role: Role, time: f32, place: Vec3, toward: Vec3) -> f32 {
        self.settle(role, time, place, toward, Posture::Floor(0.0), 1.7)
    }

    /// Goes to a bed or a futon and lies down on the back. `place` is the middle of its upper side, and
    /// `pillow` where the head goes. At a bed it sits down on the nearer side first.
    pub fn lie(&mut self, role: Role, time: f32, place: Vec3, pillow: Vec3) -> f32 {
        let along = (place - pillow).with_y(0.0).normalize_or(Vec3::Z);
        // The head is on the pillow, however tall someone is.
        let place = (pillow + along * self.actors[role.0].trunk()).with_y(place.y);
        let there = Spot {
            at: place,
            yaw: yaw_of(along),
        };
        let time = self.stand(role, time);
        let from = self.actors[role.0].way.end().1.at;
        let low = self
            .ground
            .between(from, f32::MIN, from.y + 0.2)
            .unwrap_or(from.y);
        let sits = if place.y - low < 0.22 {
            self.sit_on_ground(role, time, place, place + along)
        } else {
            // The side of the bed from which it comes
            let side = Vec3::Y.cross(along);
            let side = side * (from - place).dot(side).signum();
            let is_bed = |far: f32| {
                let at = place + side * far;
                self.ground
                    .between(at, place.y - 0.12, place.y + 0.12)
                    .is_some()
            };
            let mut edge = 0.0;
            while edge < 1.5 && is_bed(edge + 0.02) {
                edge += 0.02;
            }
            let seat = place + side * (edge - 0.1).max(0.0);
            self.sit(role, time, seat, seat + side)
        };
        let end = sits + 1.9;
        self.actor(role)
            .postures
            .push((sits, end, Posture::Lie(there)));
        end
    }

    /// Takes off what a character wears: a bag, a hat, glasses, a coat. `part` is a part of the name of
    /// its mesh in the file. It is gone at once, so do it in a cut. [`Play::put_on`] brings it back. Use
    /// [`Play::set_down`] to show how someone takes off a bag.
    pub fn take_off(&mut self, role: Role, time: f32, part: &str) {
        self.wear(role, time, part, false);
    }

    /// The names of all that can be taken off, and of the body itself.
    pub fn wears(&self, role: Role) -> Vec<String> {
        let model = &self.actors[role.0].model;
        let mut scene = Scene::new();
        let at = model.add_to(&mut scene, None);
        (scene.descendants(at.root).into_iter())
            .filter(|id| matches!(scene[*id].object, crate::Object::Mesh(_)))
            .map(|id| actor::names(model, &scene, &at, id))
            .collect()
    }

    /// Puts on again what [`Play::take_off`] took off.
    pub fn put_on(&mut self, role: Role, time: f32, part: &str) {
        self.wear(role, time, part, true);
    }

    fn wear(&mut self, role: Role, time: f32, part: &str, on: bool) {
        let worn = &mut self.actor(role).worn;
        let i = worn.partition_point(|w| w.0 <= time);
        worn.insert(i, (time, part.to_owned(), on));
    }

    /// Closes the eyes until a time.
    pub fn sleep(&mut self, role: Role, time: f32, until: f32) -> f32 {
        self.actor(role).sleeps.push((time, until.max(time)));
        until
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
        let far = (actor.way.end().1.at - mark).with_y(0.0).length();
        let time = if far > 0.02 {
            self.goes(role, time, &[mark], 1.0)
        } else {
            time
        };
        let actor = self.actor(role);
        let time = actor.way.turn(time, yaw_of(front));
        // How high the cushion is above the feet
        let high = place.y - actor.way.end().1.at.y;
        let posture = match posture {
            Posture::Kneel(_) => Posture::Kneel(high),
            Posture::Floor(_) => Posture::Floor(high),
            other => other,
        };
        actor.postures.push((time, time + long, posture));
        time + long
    }

    /// Stands up. It takes no time when it stands already.
    pub fn stand(&mut self, role: Role, time: f32) -> f32 {
        let time = self.calm(role, time);
        let actor = self.actor(role);
        let since = actor.postures.last().map_or(0.0, |p| p.1);
        let time = time.max(since).max(actor.way.end().0);
        if actor.last_posture() == Posture::Stand {
            return time;
        }
        let mut time = time;
        if let (Posture::Lie(_), [.., before, _]) = (actor.last_posture(), &actor.postures[..]) {
            // Up to where it sat before it lay down
            let before = before.2;
            actor.postures.push((time, time + 1.7, before));
            time += 1.7;
        }
        let long = if matches!(actor.last_posture(), Posture::Kneel(_) | Posture::Floor(_)) {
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
                    grip: Grip::default(),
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
            bag: None,
        });
        self.props.len() - 1
    }

    /// Takes a thing of the set into a hand and holds it before the chest. It has to be near enough:
    /// an arm is about 60 cm long. Take what is large or full with [`Hand::Both`]. When someone else has
    /// it, that one gives it, see [`Play::give`].
    pub fn take(&mut self, role: Role, time: f32, hand: Hand, thing: NodeId) -> f32 {
        let i = self.prop(thing);
        let (before, state) = *self.props[i].states.last().expect("a thing is somewhere");
        let place = match state {
            Held::Lies(at, _) => at,
            Held::By(owner, from) if owner != role => {
                return self.give(owner, time, from, role, hand);
            }
            Held::By(..) => self.props[i].bounds.center(),
        };
        let time = time.max(before);
        let grip = self.props[i].grip(self.actors[role.0].way.middle(time).spot, hand);
        let holds = self.reach(role, hand, time, 0.7, Goal::At(place), grip);
        self.props[i].states.push((holds, Held::By(role, hand)));
        let own = Goal::Own(Place::Chest);
        self.reach(role, hand, holds + 0.1, 0.7, own, grip)
    }

    /// Brings the thing in a hand somewhere else.
    pub fn bring(&mut self, role: Role, time: f32, hand: Hand, place: Place) -> f32 {
        let last = self.actors[role.0].hands[hand.side()].last();
        let grip = last.map_or_else(actor::Grip::default, |r| r.grip);
        self.reach(role, hand, time, 0.7, Goal::Own(place), grip)
    }

    /// Drinks from the cup in a hand, and holds it before the chest again.
    pub fn sip(&mut self, role: Role, time: f32, hand: Hand) -> f32 {
        let there = self.bring(role, time, hand, Place::Mouth);
        self.bring(role, there + 1.1, hand, Place::Chest)
    }

    /// Puts the thing in a hand down. `place` is where its lower side stands.
    pub fn put(&mut self, role: Role, time: f32, hand: Hand, place: Vec3) -> f32 {
        let holds = |p: &Prop| matches!(p.states.last(), Some((_, Held::By(r, h))) if (*r, *h) == (role, hand));
        let Some(i) = self.props.iter().position(holds) else {
            return time;
        };
        let high = self.props[i].bounds.size().y * 0.5;
        let middle = place + Vec3::Y * high;
        let last = self.actors[role.0].hands[hand.side()].last();
        let grip = last.map_or_else(actor::Grip::default, |r| r.grip);
        let down = self.reach(role, hand, time, 0.8, Goal::At(middle), grip);
        let turn = self.actors[role.0].way.middle(down).spot.yaw;
        let since = self.props[i].states.last().map_or(down, |s| s.0);
        let turn = turned(self.actors[role.0].way.middle(since).spot.yaw, turn);
        self.props[i].states.push((down, Held::Lies(middle, turn)));
        self.reach(
            role,
            hand,
            down + 0.12,
            0.7,
            Goal::Rest,
            actor::Grip::default(),
        )
    }

    /// Lets a thing of the set fall, roll or fly, see [`Falling`]: `Body::new(ball).from(12.0)
    /// .speed(2.0, 0.0, 0.0)`. Before [`Body::from`] it is where the set has it. It hits the set and other
    /// things that fall, but not the actors. Let someone look at it with [`Look::Node`].
    pub fn fall(&mut self, body: Body) {
        self.bodies.push(body);
    }

    /// Lets the film begin at this time of the play. All before is not seen and not heard, so that someone
    /// is asleep, sits or walks already in the first picture. The times of the calls stay as they are.
    /// The times of the [`Film`] count from here.
    pub fn begin(&mut self, time: f32) {
        self.skip = time.max(0.0);
    }

    /// Shows this shot from now on. The first one begins at 0.
    pub fn cut(&mut self, time: f32, shot: Shot) {
        let i = self.cuts.partition_point(|(t, _)| *t <= time);
        self.cuts.insert(i, (time, shot));
    }

    /// Works out the whole film: the cameras, and the hair and the skirts of all actors.
    pub fn ready(mut self, seconds: f32) -> Film {
        self.give_way();
        Film::new(self, seconds)
    }
}

impl Prop {
    /// How it is held by someone who looks along a spot.
    fn grip(&self, spot: Spot, hand: Hand) -> Grip {
        let half = self.bounds.size() * 0.5;
        let along = |way: Vec3| half.x * way.x.abs() + half.z * way.z.abs();
        let is_both = hand == Hand::Both;
        // One hand goes around the thin side.
        let wide = if is_both {
            along(spot.turn() * Vec3::X)
        } else {
            half.x.min(half.z)
        };
        Grip {
            wide: wide.max(0.004),
            deep: along(spot.front()),
            is_both,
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
    /// The same for their breasts
    torsos: Vec<Vec<Torso>>,
    shots: Vec<shot::Framed>,
    swings: Vec<Swing>,
    falling: Falling,
}

/// A film in which there are no shots yet.
struct Early<'a>(&'a Film);

impl World for Early<'_> {
    fn eyes_of(&self, role: Role, time: f32) -> Vec3 {
        self.0.eyes_of(role, time)
    }

    fn camera(&self, _: f32) -> Vec3 {
        Vec3::new(0.0, 1.4, 6.0)
    }

    fn node(&self, node: NodeId, time: f32) -> Vec3 {
        self.0.node(node, time)
    }

    fn torso(&self, role: Role, time: f32) -> Torso {
        self.0.torso(role, time)
    }

    fn back(&self, role: Role, place: [f32; 3], time: f32) -> f32 {
        self.0.back(role, place, time)
    }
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

    fn back(&self, role: Role, place: [f32; 3], time: f32) -> f32 {
        self.play.actors[role.0].back(place, time)
    }

    fn torso(&self, role: Role, time: f32) -> Torso {
        let list = &self.torsos[role.0];
        let at = (time * EYES).clamp(0.0, (list.len() - 1) as f32);
        let (a, b) = (
            list[at as usize],
            list[(at as usize + 1).min(list.len() - 1)],
        );
        Torso {
            at: a.at.lerp(b.at, at.fract()),
            turn: a.turn.slerp(b.turn, at.fract()),
            ..a
        }
    }

    fn camera(&self, time: f32) -> Vec3 {
        if self.shots.is_empty() {
            return self.play.front * 3.0 + Vec3::Y * 1.3;
        }
        self.view(time).position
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
            torsos: Vec::new(),
            shots: Vec::new(),
            swings: Vec::new(),
        };
        let count = (seconds * EYES).ceil() as usize + 1;
        (film.eyes, film.torsos) = (film.play.actors.iter())
            .map(|actor| {
                let mut stage = Scene::new();
                let at = actor.model.add_to(&mut stage, None);
                (0..count)
                    .map(|i| {
                        actor.pose(&mut stage, &at, i as f32 / EYES, None);
                        (actor.eyes(&stage, &at), actor.torso(&stage, &at))
                    })
                    .unzip()
            })
            .unzip();
        // Who is on a back is where the other one is.
        let all = 0..film.play.actors.len();
        let (high, low): (Vec<usize>, Vec<usize>) =
            all.partition(|i| film.play.actors[*i].rides_high());
        for i in low.into_iter().chain(high) {
            let actor = &film.play.actors[i];
            if !actor.rides_at_all() {
                continue;
            }
            let mut stage = Scene::new();
            let at = actor.model.add_to(&mut stage, None);
            let tracks: (Vec<Vec3>, Vec<Torso>) = (0..count)
                .map(|k| {
                    actor.pose(&mut stage, &at, k as f32 / EYES, Some(&Early(&film)));
                    (actor.eyes(&stage, &at), actor.torso(&stage, &at))
                })
                .unzip();
            (film.eyes[i], film.torsos[i]) = tracks;
        }
        film.shots = film.frame_all();
        let near = film.neighbors(count);
        film.swings = (film.play.actors.iter().enumerate())
            .map(|(i, actor)| {
                // How far the breast is from upright: then hair falls to the bed, and stays on it.
                let tips = |time: f32| {
                    let up = (film.torso(Role(i), time.max(0.0)).turn * Vec3::Y).y;
                    ease((0.75 - up) / 0.6)
                };
                let ground = &film.play.ground;
                Swing::on_ground(
                    &actor.model,
                    seconds,
                    |_, time| {
                        let falls = || Vec3::NEG_Y * 1.3 * tips(time);
                        actor.stream(time).unwrap_or_else(falls)
                    },
                    |at, time| {
                        // What hangs far down also gets to the ground when someone kneels.
                        let low = tips(time) > 0.3 || actor.is_on_knees(time);
                        let near = low && actor.stream(time).is_none();
                        let top = near.then(|| ground.between(at, at.y - 0.05, at.y + 0.3));
                        top.flatten()
                    },
                    |at, radius, time| {
                        let k = (time * EYES).round() as usize;
                        let all = near.get(k)?.iter().filter(|(who, _)| *who != i);
                        let mut out = None;
                        for limb in all.flat_map(|(_, limbs)| limbs) {
                            let p = out.unwrap_or(at);
                            out = limb.push(p, radius).or(out);
                        }
                        out
                    },
                    |scene, at, time| actor.pose(scene, at, time, Some(&film)),
                )
            })
            .collect();
        film.close_gaps();
        film
    }

    /// The bodies of all who are very near to someone, for each moment.
    fn neighbors(&self, count: usize) -> Vec<Vec<(usize, Vec<actor::Solid>)>> {
        let actors = &self.play.actors;
        let mut all = vec![Vec::new(); count];
        for (i, actor) in actors.iter().enumerate() {
            let mut stage = Scene::new();
            let at = actor.model.add_to(&mut stage, None);
            for (k, now) in all.iter_mut().enumerate() {
                let own = self.torsos[i][k].at;
                let is_near =
                    (0..actors.len()).any(|j| j != i && self.torsos[j][k].at.distance(own) < 1.1);
                if is_near {
                    actor.pose(&mut stage, &at, k as f32 / EYES, Some(self));
                    now.push((i, actor.solids(&stage, &at)));
                }
            }
        }
        all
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
            Held::By(role, hand) => {
                let actor = &self.play.actors[role.0];
                let palms = hand.sides().map(|side| {
                    let list = &actor.hands[side];
                    // While it is given on, the hand has already let it go.
                    let now = list[..list.partition_point(|r| r.start <= time)]
                        .iter()
                        .rev();
                    let grip = now.clone().find(|r| r.holds).map(|r| r.grip);
                    actor.palm(scene, &places[role.0], side, grip.unwrap_or_default())
                });
                let below = prop.bag.as_ref().map_or(0.0, |b| b.below);
                palms.sum::<Vec3>() / hand.sides().count() as f32 - Vec3::Y * below
            }
        };
        let gap = prop.gaps.get(i).copied().unwrap_or(Vec3::ZERO);
        let long = if prop.bag.is_some() { bag::SLIDE } else { 0.35 };
        at + gap * (1.0 - ease((time - since) / long))
    }

    /// What falls, for its [`Falling::hits`] and [`Falling::landings`]. Their times are those of the play.
    pub fn falling(&self) -> &Falling {
        &self.falling
    }

    /// The length in seconds, without what is before [`Play::begin`].
    pub fn seconds(&self) -> f32 {
        (self.seconds - self.play.skip).max(0.0)
    }

    /// The set with all actors at a time, and the camera.
    pub fn at(&self, time: f32) -> (Scene, Camera) {
        (self.scene(time), self.camera_at(time))
    }

    /// The mouth of an actor at a time, closed when it does not speak.
    pub fn mouth(&self, role: Role, time: f32) -> crate::Mouth {
        let time = time + self.play.skip;
        let mut lips = self.play.actors[role.0].lips.iter().rev();
        lips.find(|(start, _, lips)| (0.0..=lips.length() + 0.3).contains(&(time - start)))
            .map_or_else(crate::Mouth::default, |(start, _, lips)| {
                lips.at(time - start)
            })
    }

    /// The set with all actors at a time.
    pub fn scene(&self, time: f32) -> Scene {
        self.staged(time + self.play.skip).0
    }

    fn staged(&self, time: f32) -> (Scene, Vec<ModelInstance>) {
        let mut scene = self.play.set.clone();
        let mut places = Vec::new();
        for (i, actor) in self.play.actors.iter().enumerate() {
            let at = actor.model.add_to(&mut scene, None);
            scene[at.root].name = Some(actor.name.as_str().into());
            actor.pose(&mut scene, &at, time, Some(self));
            if !actor.worn.is_empty() {
                for id in scene.descendants(at.root) {
                    let is_mesh = matches!(scene[id].object, crate::Object::Mesh(_));
                    if is_mesh && !actor.wears(&actor::names(&actor.model, &scene, &at, id), time) {
                        scene[id].visible = false;
                    }
                }
            }
            actor
                .model
                .express(&mut scene, &at, &actor.face_at(time, self));
            if let Some(swing) = self.swings.get(i) {
                swing.apply(&mut scene, &at, time);
            }
            let up = (actor.torso(&scene, &at).turn * Vec3::Y).y;
            if actor.stream(time).is_none() && !actor.is_busy_in_air(time) {
                actor.lift(
                    &mut scene,
                    &at,
                    &self.play.ground,
                    actor.is_low(time).max(ease((0.75 - up) / 0.4)),
                );
            }
            actor.model.set_time(&mut scene, &at, time);
            places.push(at);
        }
        self.falling.apply(&mut scene, time);
        for rings in &self.play.hung {
            rings.follow(&mut scene, &self.play, &places, time);
        }
        for prop in &self.play.props {
            if let Some(bag) = &prop.bag {
                bag.show(&mut scene, prop.node, time);
            }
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
                let tilt = actor.drinks(side.side(), time) * 0.8;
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
