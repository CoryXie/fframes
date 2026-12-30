//! The pose of an actor at each moment, from what it has to do.

use super::gait::{Sizes, Spot, Way, ease, turned, yaw_of};
use super::{Gesture, Hand, Look, Place, Role};
use crate::{Expression, LipSync, Model, ModelInstance, Motion, NodeId, Scene, blink};
use glam::{Mat3, Quat, Vec3, vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

const SIDES: [&str; 2] = ["left", "right"];

/// What a hand does.
#[derive(Debug, Clone, Copy)]
pub(super) enum Goal {
    /// It hangs, or lies on the thigh of someone who sits.
    Rest,
    /// The palm is at this place in the world.
    At(Vec3),
    /// In front of the chest, at the mouth
    Own(Place),
    Wave,
    Point(Vec3),
    Think,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Reach {
    pub start: f32,
    pub end: f32,
    pub goal: Goal,
    /// The fingers are closed.
    pub holds: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Posture {
    Stand,
    /// The height of the seat above the feet
    Sit(f32),
    Kneel,
}

/// The sizes that the pose needs besides those of the legs.
#[derive(Debug, Clone)]
struct Build {
    legs: Sizes,
    /// 1 for legs of 0.8 m
    scale: f32,
    /// From the head bone to the top of the hair, and to the eyes
    hair: f32,
    eyes: Vec3,
    arm: f32,
    /// The left shoulder from the hips
    shoulder: Vec3,
}

#[derive(Debug, Clone)]
pub(super) struct Actor {
    pub name: String,
    pub model: Arc<Model>,
    build: Build,
    pub way: Way,
    pub postures: Vec<(f32, f32, Posture)>,
    pub looks: Vec<(f32, Look)>,
    pub hands: [Vec<Reach>; 2],
    pub gestures: Vec<(f32, f32, Gesture)>,
    pub motions: Vec<(f32, Arc<Motion>)>,
    pub moods: Vec<(f32, String, f32)>,
    /// The start, the end and the mouth of each line
    pub lips: Vec<(f32, f32, Arc<LipSync>)>,
    /// Small nods: when, how far in radians, and half of their length
    pub beats: Vec<(f32, f32, f32)>,
    seed: u32,
}

/// What an actor sees of the others.
pub(super) trait World {
    fn eyes_of(&self, role: Role, time: f32) -> Vec3;
    fn camera(&self, time: f32) -> Vec3;
    fn node(&self, node: NodeId, time: f32) -> Vec3;
}

/// The names of the bones that every actor has to have.
const NEEDED: [&str; 15] = [
    "hips",
    "spine",
    "head",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
];

impl Actor {
    /// `Err` has the name of a bone that the model does not have.
    pub fn new(name: &str, model: Model, spot: Spot, seed: u32) -> Result<Self, String> {
        let mut scene = Scene::new();
        let at = model.add_to(&mut scene, None);
        let flip = axes(&model);
        let place = |bone: &str| {
            let id = model.bone(&at, bone)?;
            Some(flip * scene.world_position(id))
        };
        for bone in NEEDED {
            place(bone).ok_or_else(|| bone.to_owned())?;
        }
        let get = |bone: &str| place(bone).unwrap_or_default();
        let (hips, foot) = (get("hips"), get("leftFoot"));
        let (upper, lower) = (get("leftUpperLeg"), get("leftLowerLeg"));
        let bounds = model.bounds();
        // The sole is where the mesh ends, unless the character floats.
        let ground = if (foot.y - bounds.min.y).abs() < 0.25 * hips.y {
            bounds.min.y
        } else {
            0.0
        };
        let ball = place("leftToes").map_or(0.15 * (hips.y - ground), |t| t.z - foot.z);
        let legs = Sizes {
            hips: hips.y - ground,
            joint: upper - hips,
            thigh: upper.distance(lower),
            shin: lower.distance(foot),
            ankle: vec3(foot.x, foot.y - ground, foot.z - hips.z),
            ball: ball.max(0.04),
        };
        let head = get("head");
        let scale = legs.leg() / 0.8;
        let eyes =
            place("leftEye").map_or(vec3(0.0, 0.07, 0.08) * scale, |e| (e - head).with_x(0.0));
        let build = Build {
            scale,
            hair: (bounds.max.y - head.y).clamp(0.12, 0.6),
            eyes,
            arm: get("leftUpperArm").distance(get("leftLowerArm"))
                + get("leftLowerArm").distance(get("leftHand")),
            shoulder: get("leftUpperArm") - hips,
            legs: legs.clone(),
        };
        Ok(Self {
            name: name.to_owned(),
            model: Arc::new(model),
            build,
            way: Way::new(legs, spot),
            postures: Vec::new(),
            looks: vec![(0.0, Look::Ahead)],
            hands: [Vec::new(), Vec::new()],
            gestures: Vec::new(),
            motions: Vec::new(),
            moods: Vec::new(),
            lips: Vec::new(),
            beats: Vec::new(),
            seed,
        })
    }

    /// Where the hips are over a chair or in a kneeling pose, from the spot of the feet.
    fn seat(&self, posture: Posture) -> Vec3 {
        let l = &self.build.legs;
        let joint = l.joint.with_x(0.0);
        match posture {
            Posture::Stand => vec3(0.0, l.hips, 0.0),
            Posture::Sit(height) => {
                vec3(0.0, height + 0.1 * self.build.scale, -0.9 * l.thigh) - joint
            }
            Posture::Kneel => {
                let knee = 0.06 * self.build.scale;
                let high = 0.24 * l.leg();
                let front = l.ankle.z + 2.0 * l.ball + l.shin * 0.99;
                let back = (l.thigh * l.thigh - (high - knee).powi(2)).max(0.0).sqrt();
                vec3(0.0, high, front - back * 0.99) - joint
            }
        }
    }

    /// How far in front of a seat or of the middle of a cushion the feet stand.
    pub fn before_seat(&self, posture: Posture) -> f32 {
        -self.seat(posture).z
    }

    /// The posture before and after, and how far it is.
    fn posture(&self, time: f32) -> (Posture, Posture, f32) {
        let i = self
            .postures
            .partition_point(|(start, _, _)| *start <= time);
        if i == 0 {
            return (Posture::Stand, Posture::Stand, 1.0);
        }
        let (start, end, now) = self.postures[i - 1];
        let before = if i > 1 {
            self.postures[i - 2].2
        } else {
            Posture::Stand
        };
        (
            before,
            now,
            ((time - start) / (end - start)).clamp(0.0, 1.0),
        )
    }

    /// Whether it is on its feet.
    pub fn stands(&self, time: f32) -> bool {
        let (from, to, _) = self.posture(time);
        from == Posture::Stand && to == Posture::Stand
    }

    pub fn last_posture(&self) -> Posture {
        self.postures.last().map_or(Posture::Stand, |p| p.2)
    }

    /// The top of the hair above the eyes, and the chin below them.
    pub fn face(&self) -> (f32, f32) {
        let up = (self.build.hair - self.build.eyes.y).max(0.05);
        (up, self.build.eyes.y.max(0.03) + 0.03 * self.build.scale)
    }

    pub fn scale(&self) -> f32 {
        self.build.scale
    }

    /// Moves all bones. `world` is `None` while the others are not known: then it looks ahead.
    pub fn pose(
        &self,
        scene: &mut Scene,
        at: &ModelInstance,
        time: f32,
        world: Option<&dyn World>,
    ) {
        let (l, scale) = (&self.build.legs, self.build.scale);
        let middle = self.way.middle(time);
        let spot = middle.spot;
        let root = &mut scene[at.root];
        root.position = spot.at;
        root.rotation = spot.turn() * axes(&self.model);

        // The hips: over the feet, or on the way to a seat.
        let (from, to, part) = self.posture(time);
        let sits = {
            let is = |p: Posture| f32::from(u8::from(p != Posture::Stand));
            is(from) + (is(to) - is(from)) * ease(part)
        };
        let kneels = {
            let is = |p: Posture| f32::from(u8::from(p == Posture::Kneel));
            is(from) + (is(to) - is(from)) * ease(part)
        };
        let moves = if from == to { 0.0 } else { (part * PI).sin() };
        let calm = 1.0 - sits;
        let breath = (time * TAU * 0.24 + self.seed as f32).sin();
        let drift = |rate: f32, shift: f32| {
            let x = time * rate + self.seed as f32 * 7.3;
            crate::noise::noise(vec3(x, shift, 0.5))
        };
        let feet = [0, 1].map(|side| self.way.foot(side, time));
        let feet = [0, 1].map(|side| {
            let mut foot = feet[side];
            if kneels > 0.0 {
                // Over the toes, until the top of the foot lies on the ground
                let pitch = kneels * PI * 0.98;
                let sign = if side == 0 { 1.0 } else { -1.0 };
                let ankle = l.ankle * vec3(sign, 1.0, 1.0);
                let under = ((kneels - 0.5) * 2.0).clamp(0.0, 1.0);
                let pivot = vec3(ankle.x, 0.0, ankle.z + l.ball);
                let arm = Quat::from_rotation_x(pitch) * (ankle - pivot);
                let lift = Vec3::Y * ease(under) * (l.ankle.y + 0.045 * scale);
                foot.ankle = spot.at + spot.turn() * (pivot + arm + lift);
                (foot.pitch, foot.yaw) = (pitch, spot.yaw);
            }
            foot
        });
        let mut hips = self.seat(from).lerp(self.seat(to), ease(part));
        let mut sway = 0.0;
        if calm > 0.0 {
            // On one leg the body leans over it. Standing, the weight goes from leg to leg.
            let load = feet[0].stands - feet[1].stands;
            let still = 1.0 - (middle.speed / 0.4).min(1.0);
            sway = (load * 0.022 + drift(0.13, 1.0) * 0.012 * still) * scale * calm;
            hips.x += sway;
            hips.y -= l.leg() * 0.012 * calm;
            // No leg gets longer than it is.
            let mut limit = f32::INFINITY;
            for (side, foot) in feet.iter().enumerate() {
                let sign = if side == 0 { 1.0 } else { -1.0 };
                let joint = hips.with_y(0.0) + l.joint * vec3(sign, 1.0, 1.0);
                let ankle = spot.turn().inverse() * (foot.ankle - spot.at);
                let flat = vec3(ankle.x - joint.x, 0.0, ankle.z - joint.z).length();
                let most = l.leg() * 0.993;
                let high = ankle.y + (most * most - flat * flat).max(0.0).sqrt() - l.joint.y;
                // A soft minimum, so that the hips have no corners
                limit = lower(limit, high, 0.02 * scale);
            }
            let low = lower(hips.y, limit, 0.004 * scale);
            hips.y += (low - hips.y) * calm;
        }

        // The back, as rotations in the space of the actor
        let stride = self.way.stride(time) * calm;
        let brisk = (middle.speed / 1.1).min(1.4);
        let deep = if from == Posture::Kneel || to == Posture::Kneel {
            0.3
        } else {
            0.6
        };
        let mut lean = 0.035 * brisk + moves * deep + drift(0.11, 5.0) * 0.012;
        let (mut nod, mut shake, mut tilt) = (0.0, 0.0, drift(0.17, 9.0) * 0.025);
        for (start, end, gesture) in &self.gestures {
            let x = (time - start) / (end - start);
            if !(0.0..=1.0).contains(&x) {
                continue;
            }
            let window = (x * PI).sin();
            match gesture {
                Gesture::Nod => nod += (x * 2.0 * PI).sin().powi(2) * (1.0 - 0.45 * x) * 0.3,
                Gesture::Shake => shake += (x * 2.5 * TAU).sin() * window * 0.32,
                Gesture::Tilt => tilt += ease(x * 4.0) * ease((1.0 - x) * 4.0) * 0.28,
                Gesture::Bow => {
                    let down = ease(x / 0.35) * ease((1.0 - x) / 0.35);
                    lean += down * 0.6;
                    nod += down * 0.12;
                }
                _ => {}
            }
        }
        for (at, deep, long) in &self.beats {
            let x = (time - at) / long;
            if x.abs() < 1.0 {
                nod += deep * (x * FRAC_PI_2).cos().powi(2);
            }
        }
        let speaks = self.speaks(time);
        tilt += speaks * drift(0.5, 21.0) * 0.07;
        shake += speaks * drift(0.4, 25.0) * 0.08;
        // What is far away needs the back too.
        let twist = -stride * 0.09;
        let mut reach_turn = 0.0;
        for side in 0..2 {
            let (more, turn) = self.stretch(side, time, spot, hips);
            lean += more;
            reach_turn += turn;
            nod -= more * 0.5;
        }
        let hips_turn = Quat::from_rotation_y(twist)
            * Quat::from_rotation_z(-sway * 1.2)
            * Quat::from_rotation_x(lean * 0.35);
        // Bending from the hips moves them back, so that the actor does not fall over.
        hips.z -= (lean - 0.035 * brisk).max(0.0) * 0.16 * scale * calm;
        let back = |part: f32| {
            Quat::from_rotation_y(twist * (1.0 - 2.0 * part) + reach_turn * part)
                * Quat::from_rotation_z(sway * 0.6 * part)
                * Quat::from_rotation_x(lean * (0.35 + 0.65 * part) + breath * 0.008 * part)
        };
        let (spine, chest) = (back(0.5), back(1.0));
        let turn = |scene: &mut Scene, bone: &str, q: Quat| self.model.aim(scene, at, bone, q);
        turn(scene, "hips", hips_turn);
        turn(scene, "spine", spine);
        turn(scene, "chest", chest);
        turn(scene, "upperChest", chest);
        if let Some(id) = self.model.bone(at, "hips") {
            self.move_to(scene, id, spot.at + spot.turn() * hips);
        }

        // The head
        let (yaw, pitch) = self.gaze(scene, at, spot, time, world);
        let head = Quat::from_rotation_y(yaw * 0.8 + shake)
            * Quat::from_rotation_x(pitch * 0.65 + nod)
            * Quat::from_rotation_z(tilt);
        turn(scene, "neck", chest.slerp(head, 0.45));
        turn(scene, "head", head);

        // The arms hang and swing against the legs.
        for (side, name) in SIDES.iter().enumerate() {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let swing = -sign * stride * 0.42 * brisk.min(1.0) + drift(0.2, 3.0 + sign) * 0.02;
            let upper = chest
                * Quat::from_rotation_x(-swing - 0.03)
                * Quat::from_rotation_z(-sign * (1.27 + 0.01 * breath));
            // Hands talk too.
            let talk =
                speaks * (0.3 + 0.35 * drift(0.6, 31.0 + 5.0 * sign)) * (1.0 - brisk.min(1.0));
            let bend = 0.22 + 0.25 * swing.max(0.0) + 0.1 * brisk + talk.max(0.0) * calm;
            let lower = upper * Quat::from_rotation_y(-sign * bend);
            turn(scene, &format!("{name}UpperArm"), upper);
            turn(scene, &format!("{name}LowerArm"), lower);
            turn(
                scene,
                &format!("{name}Hand"),
                lower * Quat::from_rotation_z(-sign * 0.05),
            );
            self.close(scene, at, side, lower, 0.28);
        }

        for (start, motion) in &self.motions {
            let x = time - start;
            let fade = (x / 0.3).min((motion.duration - x) / 0.3).clamp(0.0, 1.0);
            if fade > 0.0 {
                self.model.perform(scene, at, motion, x, ease(fade));
            }
        }

        // The legs, last, because the feet have to stay.
        for (side, name) in SIDES.iter().enumerate() {
            let foot = feet[side];
            let Some(id) = self.model.bone(at, &format!("{name}Foot")) else {
                continue;
            };
            let sign = if side == 0 { 1.0 } else { -1.0 };
            // Knees point where the feet do, a little to the outside.
            let to = Quat::from_rotation_y(foot.yaw) * vec3(sign * 0.12, 0.0, 3.0);
            let hip = foot.ankle.lerp(spot.at + spot.turn() * hips, 0.5);
            let above = ["Upper", "Lower"].map(|p| self.model.bone(at, &format!("{name}{p}Leg")));
            if let [Some(upper), Some(lower)] = above {
                scene.bend_limb([upper, lower, id], foot.ankle, Some(hip + to * scale));
            }
            let own = Quat::from_rotation_y(turned(spot.yaw, foot.yaw));
            turn(
                scene,
                &format!("{name}Foot"),
                own * Quat::from_rotation_x(foot.pitch),
            );
            let toes = foot.pitch.clamp(0.0, 1.0) * (1.0 - ease((kneels - 0.5) * 2.0));
            let toes = own * Quat::from_rotation_x(foot.pitch - toes);
            turn(scene, &format!("{name}Toes"), toes);
        }

        for side in 0..2 {
            self.hand(
                scene,
                at,
                side,
                time,
                sits * calm_hands(part, from, to),
                chest,
                spot,
            );
        }
    }

    /// How much it is in a line, `0..1`.
    fn speaks(&self, time: f32) -> f32 {
        (self.lips.iter())
            .map(|(start, end, _)| {
                ease((time - start + 0.1) / 0.5) * ease((end + 0.4 - time) / 0.5)
            })
            .fold(0.0, f32::max)
    }

    /// How far an actor leans and turns, so that a hand gets to something.
    fn stretch(&self, side: usize, time: f32, spot: Spot, hips: Vec3) -> (f32, f32) {
        let list = &self.hands[side];
        let i = list.partition_point(|r| r.start <= time);
        let own = |i: usize| {
            let Some(Goal::At(to)) = i.checked_sub(1).map(|i| list[i].goal) else {
                return (0.0, 0.0);
            };
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let arm = self.build.shoulder * vec3(sign, 1.0, 1.0);
            let way = spot.turn().inverse() * (to - spot.at) - (hips + arm);
            // The hand itself is as long as the reserve that the elbow keeps.
            let far = way.length() - self.build.arm;
            // Only a part of the back bends.
            let more = (1.6 * far / arm.y.max(0.1)).clamp(0.0, 0.95);
            // The shoulder goes to the front, and to the side where the thing is.
            let turn = sign * -0.5 * more + 0.35 * more.min(0.4) * yaw_of(way);
            (more, turn)
        };
        let part = i.checked_sub(1).map_or(0.0, |i| {
            ease((time - list[i].start) / (list[i].end - list[i].start).max(1e-3))
        });
        let (a, b) = (own(i.saturating_sub(1)), own(i));
        (a.0 + (b.0 - a.0) * part, a.1 + (b.1 - a.1) * part)
    }

    /// Puts a node at a place in the world.
    #[allow(clippy::unused_self)]
    fn move_to(&self, scene: &mut Scene, id: NodeId, to: Vec3) {
        let parent = scene[id].parent();
        let to = parent.map_or(to, |p| scene.world_matrix(p).inverse().transform_point3(to));
        scene[id].position = to;
    }

    /// Bends the fingers of a hand with this rotation.
    fn close(&self, scene: &mut Scene, at: &ModelInstance, side: usize, hand: Quat, bend: f32) {
        let sign = if side == 0 { 1.0 } else { -1.0 };
        for (i, finger) in ["Index", "Middle", "Ring", "Little"]
            .into_iter()
            .enumerate()
        {
            let mut q = hand;
            for part in ["Proximal", "Intermediate", "Distal"] {
                q *= Quat::from_rotation_z(-sign * bend * (1.0 + 0.08 * i as f32));
                self.model
                    .aim(scene, at, &format!("{}{finger}{part}", SIDES[side]), q);
            }
        }
    }

    /// Where the wrist is for a goal, the rotation of the hand in the space of the actor, and how
    /// far the fingers are closed.
    #[allow(clippy::too_many_arguments)]
    fn aim(
        &self,
        scene: &Scene,
        at: &ModelInstance,
        side: usize,
        goal: Goal,
        time: f32,
        rest: (Vec3, Quat),
        chest: Quat,
        spot: Spot,
    ) -> (Vec3, Quat, f32) {
        let scale = self.build.scale;
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let world = spot.turn();
        let bone = |name: &str| {
            let id = self.model.bone(at, name);
            id.map_or(spot.at, |id| scene.world_position(id))
        };
        let shoulder = bone(&format!("{}UpperArm", SIDES[side]));
        // Fingers to the front, thumb up
        let holds = Quat::from_rotation_y(-sign * FRAC_PI_2) * Quat::from_rotation_x(-FRAC_PI_2);
        let palm = vec3(sign * 0.085, -0.035, 0.005) * scale;
        let wrist = |grip: Vec3, hand: Quat| grip - world * (hand * palm);
        let axes = |x: Vec3, y: Vec3| Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)));
        match goal {
            Goal::Rest => (rest.0, rest.1, 0.28),
            Goal::At(grip) => {
                // A hand that reaches down comes from above.
                let way = world.inverse() * (grip - shoulder);
                let yaw = yaw_of(way).clamp(-0.9, 0.9);
                let hand = Quat::from_rotation_y(yaw) * holds;
                (wrist(grip, hand), hand, 0.62)
            }
            Goal::Own(place) => {
                let grip = self.own(scene, at, place, side, chest, spot);
                let hand = Quat::from_rotation_y(-sign * 0.55) * holds;
                (wrist(grip, hand), hand, 0.62)
            }
            Goal::Wave => {
                let beat = (time * TAU * 1.9).sin();
                let to = vec3(sign * (0.3 + 0.05 * beat), 0.12, 0.14) * scale;
                let hand = axes(Vec3::Y * sign, Vec3::NEG_Z);
                let hand = Quat::from_rotation_z(-sign * 0.32 * beat * sign) * hand;
                (shoulder + world * (chest * to), hand, 0.06)
            }
            Goal::Point(target) => {
                let way = (target - shoulder).normalize_or(spot.front());
                let front = Quat::from_rotation_y(-sign * FRAC_PI_2);
                let hand = Quat::from_rotation_arc(Vec3::Z, world.inverse() * way) * front;
                (shoulder + way * self.build.arm * 0.93, hand, 1.2)
            }
            Goal::Think => {
                let head = bone("head");
                let to = vec3(sign * 0.035, -0.11, 0.12) * scale;
                let hand = axes(Vec3::Y * sign, Vec3::Z);
                let hand = Quat::from_rotation_z(sign * 0.5) * hand;
                (head + world * to, hand, 1.0)
            }
        }
    }

    /// The place of a thing in a hand, for places that move with the actor.
    fn own(
        &self,
        scene: &Scene,
        at: &ModelInstance,
        place: Place,
        side: usize,
        chest: Quat,
        spot: Spot,
    ) -> Vec3 {
        let scale = self.build.scale;
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let id = self.model.bone(at, "head");
        let Some(id) = id else { return spot.at };
        let head = scene.world_position(id);
        match place {
            Place::Chest => head + spot.turn() * (chest * vec3(sign * 0.09, -0.3, 0.27) * scale),
            Place::Mouth => {
                let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
                let rest = self.model.rest_of("head").unwrap_or_default();
                let turn = turn * rest.inverse() * axes(&self.model).inverse();
                let mouth = self.build.eyes + vec3(0.0, -0.078, 0.045) * scale;
                head + turn * (mouth + vec3(sign * 0.012, -0.03, 0.035) * scale)
            }
        }
    }

    /// The palm of a hand in the world, where the things are that it holds.
    pub fn palm(&self, scene: &Scene, at: &ModelInstance, side: usize) -> Vec3 {
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let name = format!("{}Hand", SIDES[side]);
        let Some(id) = self.model.bone(at, &name) else {
            return scene.world_position(at.root);
        };
        let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
        let rest = self.model.rest_of(&name).unwrap_or_default();
        let turn = turn * rest.inverse() * axes(&self.model).inverse();
        let palm = vec3(sign * 0.085, -0.035, 0.005) * self.build.scale;
        scene.world_position(id) + turn * palm
    }

    #[allow(clippy::too_many_arguments)]
    fn hand(
        &self,
        scene: &mut Scene,
        at: &ModelInstance,
        side: usize,
        time: f32,
        lap: f32,
        chest: Quat,
        spot: Spot,
    ) {
        let name = SIDES[side];
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let list = &self.hands[side];
        let i = list.partition_point(|r| r.start <= time);
        let resting = Reach {
            start: 0.0,
            end: 0.0,
            goal: Goal::Rest,
            holds: false,
        };
        let now = if i > 0 { list[i - 1] } else { resting };
        let before = if i > 1 { list[i - 2] } else { resting };
        let part = ease((time - now.start) / (now.end - now.start).max(1e-3));
        let is_rest = |r: &Reach| matches!(r.goal, Goal::Rest);
        if is_rest(&now) && (is_rest(&before) || part >= 1.0) && lap <= 0.0 {
            return;
        }
        let [hand, upper, thigh, shin] = ["Hand", "UpperArm", "UpperLeg", "LowerLeg"].map(|part| {
            let id = self.model.bone(at, &format!("{name}{part}"));
            id.unwrap_or(at.root)
        });
        let turn_of = |scene: &Scene, id: NodeId, bone: &str| {
            let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
            let rest = self.model.rest_of(bone).unwrap_or_default();
            let flip = axes(&self.model);
            spot.turn().inverse() * turn * rest.inverse() * flip.inverse()
        };
        // Hanging, or on the thigh
        let hangs = (
            scene.world_position(hand),
            turn_of(scene, hand, &format!("{name}Hand")),
        );
        let on_lap = {
            let (a, b) = (scene.world_position(thigh), scene.world_position(shin));
            let way = b - a;
            let up = (Vec3::Y - way.normalize_or_zero() * way.normalize_or_zero().y)
                .normalize_or(Vec3::Y);
            let palm = a + way * 0.68 + up * 0.075 * self.build.scale;
            let palm = palm - spot.turn() * vec3(sign * 0.02 * self.build.scale, 0.0, 0.0);
            let flat = Quat::from_rotation_y(-sign * (FRAC_PI_2 + 0.35));
            let down = -(way.normalize_or_zero().y).asin();
            let hand = Quat::from_rotation_x(down) * flat;
            let back = vec3(sign * 0.08, 0.0, 0.0) * self.build.scale;
            (palm - spot.turn() * (hand * back), hand)
        };
        let rest = (hangs.0.lerp(on_lap.0, lap), hangs.1.slerp(on_lap.1, lap));
        let [a, b] = [before.goal, now.goal]
            .map(|goal| self.aim(scene, at, side, goal, time, rest, chest, spot));
        // The hand goes in a small arc to the front, not through the body.
        let arc = (part * PI).sin() * 0.05 * self.build.scale;
        let wrist = a.0.lerp(b.0, part) + spot.front() * arc;
        let turn = a.1.slerp(b.1, part);
        let bend = a.2 + (b.2 - a.2) * part;
        let shoulder = scene.world_position(upper);
        // An arm that is raised has its elbow outside, and one that drinks has it below.
        let drinks = [(before.goal, 1.0 - part), (now.goal, part)];
        let drinks: f32 = (drinks.iter())
            .map(|(g, w)| if matches!(g, Goal::Own(_)) { *w } else { 0.0 })
            .sum();
        let raised = ((wrist.y - shoulder.y) / (0.3 * self.build.scale)).clamp(0.0, 1.0);
        let raised = raised * (1.0 - drinks);
        let elbow = vec3(sign * (0.3 + 0.3 * raised), -0.6, -0.12) * self.build.scale;
        if let Some(lower) = self.model.bone(at, &format!("{name}LowerArm")) {
            let bend = shoulder + spot.turn() * elbow;
            scene.bend_limb([upper, lower, hand], wrist, Some(bend));
        }
        self.model.aim(scene, at, &format!("{name}Hand"), turn);
        self.close(scene, at, side, turn, bend);
        if matches!(now.goal, Goal::Point(_)) && part > 0.5 {
            for part in ["Proximal", "Intermediate", "Distal"] {
                self.model
                    .aim(scene, at, &format!("{name}Index{part}"), turn);
            }
        }
    }

    /// The angles of the head to the left and down, before the limits of the neck are shared out.
    fn gaze(
        &self,
        scene: &Scene,
        at: &ModelInstance,
        spot: Spot,
        time: f32,
        world: Option<&dyn World>,
    ) -> (f32, f32) {
        let i = self.looks.partition_point(|(t, _)| *t <= time).max(1);
        let (start, now) = self.looks[i - 1];
        let before = self.looks[i.saturating_sub(2)].1;
        let angles = |look: Look| {
            let Some(target) = self.target(look, time, world) else {
                return (0.0, 0.02);
            };
            let id = self.model.bone(at, "head");
            let from =
                id.map_or(spot.at, |id| scene.world_position(id)) + Vec3::Y * self.build.eyes.y;
            let way = spot.turn().inverse() * (target - from);
            let flat = way.with_y(0.0).length().max(1e-3);
            let yaw = yaw_of(way).clamp(-1.35, 1.35);
            (yaw, (-way.y / flat).atan().clamp(-0.7, 0.9))
        };
        let (a, b) = (angles(before), angles(now));
        let part = ease((time - start) / 0.5);
        (a.0 + (b.0 - a.0) * part, a.1 + (b.1 - a.1) * part)
    }

    fn target(&self, look: Look, time: f32, world: Option<&dyn World>) -> Option<Vec3> {
        match look {
            Look::Ahead => None,
            Look::At(place) => Some(place),
            Look::Role(role) => world.map(|w| w.eyes_of(role, time)),
            Look::Camera => world.map(|w| w.camera(time)),
            Look::Node(node) => world.map(|w| w.node(node, time)),
        }
    }

    /// The face and the eyes at a time.
    pub fn face_at(&self, time: f32, world: &dyn World) -> Expression {
        let mut face = Expression::new().with("blink", blink(time, self.seed));
        let i = self.moods.partition_point(|(t, _, _)| *t <= time);
        if i > 0 {
            let (start, name, weight) = &self.moods[i - 1];
            let part = ease((time - start) / 0.4);
            face = face.with(name, weight * part);
            if i > 1 {
                let (_, name, weight) = &self.moods[i - 2];
                face = face.with(name, weight * (1.0 - part));
            }
        }
        for (start, _, lips) in &self.lips {
            if (0.0..=lips.length() + 0.3).contains(&(time - start)) {
                face = face.mouth(&lips.at(time - start));
            }
        }
        // The eyes are there before the head.
        let i = self.looks.partition_point(|(t, _)| *t <= time + 0.1).max(1);
        match self.target(self.looks[i - 1].1, time, Some(world)) {
            Some(target) => face.look_at(target),
            None => face,
        }
    }

    /// The middle of the eyes in the world.
    pub fn eyes(&self, scene: &Scene, at: &ModelInstance) -> Vec3 {
        let Some(id) = self.model.bone(at, "head") else {
            return scene.world_position(at.root);
        };
        let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
        let rest = self.model.rest_of("head").unwrap_or_default();
        let turn = turn * rest.inverse() * axes(&self.model).inverse();
        scene.world_position(id) + turn * self.build.eyes
    }

    /// The hand that is free, or the right one.
    pub fn free_hand(&self, time: f32) -> usize {
        let is_free = |side: usize| {
            let i = self.hands[side].partition_point(|r| r.start <= time);
            i == 0 || !self.hands[side][i - 1].holds
        };
        usize::from(is_free(1) || !is_free(0))
    }
}

/// The lower one of two numbers, without a corner where they cross. It is a bit lower there.
fn lower(a: f32, b: f32, round: f32) -> f32 {
    a.min(b) - round * (-(a - b).abs() / round).exp().ln_1p()
}

/// While someone sits down, the hands come to the lap at the end.
fn calm_hands(part: f32, from: Posture, to: Posture) -> f32 {
    if from == Posture::Stand && to != Posture::Stand {
        ease((part - 0.3) / 0.7)
    } else {
        1.0
    }
}

/// From the axes of an actor that looks to +Z to those of its file.
fn axes(model: &Model) -> Quat {
    if model.front().z < 0.0 {
        Quat::from_rotation_y(PI)
    } else {
        Quat::IDENTITY
    }
}

impl Hand {
    pub(super) fn side(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
        }
    }
}
