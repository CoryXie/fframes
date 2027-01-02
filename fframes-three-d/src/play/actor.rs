//! The pose of an actor at each moment, from what it has to do.

use super::dance::Arm;
use super::gait::{Sizes, Spot, Way, ease, turned, yaw_of};
use super::ground::Ground;
use super::stiff::{Stiff, split};
use super::touch::{Danced, Join, Moves, Part, Torso, parts};
use super::whole::Bout;
use super::{Gesture, Hand, Look, Place, Role};
use crate::{Expression, LipSync, Model, ModelInstance, Motion, NodeId, Scene, blink};
use glam::{Mat3, Quat, Vec3, vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

pub(super) const SIDES: [&str; 2] = ["left", "right"];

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
    /// The hand of someone else
    Join {
        with: Role,
        kind: Join,
    },
    /// Arms that are open for someone
    Open,
    /// Around the back of someone
    Back(Role),
    /// On the shoulder blade, as in a waltz
    Blade(Role),
    /// On the upper arm of someone
    Shoulder(Role),
    /// As a dance has it
    Pose(Arm),
    /// A fist before the face of someone
    Strike(Role),
}

/// What a hand or two hands hold.
#[derive(Debug, Clone, Copy)]
pub(super) struct Grip {
    /// Half of the width of the thing between the palms, or its radius
    pub wide: f32,
    /// Half of its size from the actor to the front
    pub deep: f32,
    pub is_both: bool,
}

impl Default for Grip {
    fn default() -> Self {
        Self {
            wide: 0.038,
            deep: 0.038,
            is_both: false,
        }
    }
}

impl Grip {
    /// Palm on palm
    pub fn touch() -> Self {
        Self {
            wide: 0.02,
            deep: 0.02,
            is_both: false,
        }
    }

    /// The middle of the thing from the wrist, in the axes of the hand.
    pub fn offset(self, sign: f32, scale: f32) -> Vec3 {
        let palm = if self.is_both { 0.018 } else { -0.003 };
        let along = match self {
            _ if self.is_both => self.deep * 0.4,
            // Hands that shake go as far as the thumbs.
            _ if self.wide <= Self::touch().wide && self.deep == self.wide => -0.025 * scale,
            _ => 0.0,
        };
        let y = -(palm * scale + self.wide.min(0.5));
        vec3(sign * (0.085 * scale + along), y, 0.005 * scale)
    }

    /// How far each part of a finger bends around it.
    pub fn bend(self) -> f32 {
        let round = (0.029 / (self.wide + 0.009)).clamp(0.12, 1.25);
        if self.is_both { round * 0.8 } else { round }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Reach {
    pub start: f32,
    pub end: f32,
    pub goal: Goal,
    /// The hand is not free.
    pub holds: bool,
    pub grip: Grip,
}

/// A part of a body that hair does not go into: all that is nearer to a line than a radius.
#[derive(Debug, Clone, Copy)]
pub(super) struct Solid {
    pub from: Vec3,
    pub to: Vec3,
    pub radius: f32,
}

impl Solid {
    /// Moves a place out that is too near.
    pub fn push(&self, p: Vec3, near: f32) -> Option<Vec3> {
        let way = self.to - self.from;
        let x = (p - self.from).dot(way) / way.length_squared().max(1e-6);
        let on = self.from + way * x.clamp(0.0, 1.0);
        let out = p - on;
        let radius = self.radius + near;
        (out.length_squared() < radius * radius).then(|| on + out.normalize_or(Vec3::Y) * radius)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Posture {
    Stand,
    /// The height of the seat above the feet
    Sit(f32),
    /// The height of the cushion above the feet
    Kneel(f32),
    /// On the ground with the legs to the front, at this height above the feet
    Floor(f32),
    /// On the back, with the hips over this spot
    Lie(Spot),
}

/// The sizes that the pose needs besides those of the legs.
#[derive(Debug, Clone)]
pub(super) struct Build {
    pub legs: Sizes,
    /// 1 for legs of 0.8 m
    pub scale: f32,
    /// From the head bone to the top of the hair, and to the eyes
    hair: f32,
    eyes: Vec3,
    pub arm: f32,
    /// The left shoulder from the hips
    pub shoulder: Vec3,
    /// The bone of the breast from the hips
    pub chest: Vec3,
    /// The bone of the head above the hips
    pub head: f32,
    /// The breast in front of its bone
    pub breast: f32,
    /// How deep the back is behind it for squares of 5 cm, for each mesh: its name, and the squares
    backs: Vec<(String, Squares)>,
    /// The names of the meshes of a bag
    bag: Vec<String>,
    /// For each mesh with a bag or something else on the back: its name, and how far each part of it
    /// is above the hips and behind them
    bags: Vec<(String, Vec<(f32, f32)>)>,
    /// Bones of long things on the body, from the first one on: the bone, its end, and how thick it is
    limbs: Vec<(NodeId, NodeId, f32)>,
    /// Long things without bones
    pub stiff: Vec<Stiff>,
    /// Where the parts of the thumbs point at rest
    thumbs: [[Vec3; 2]; 2],
    /// Points around a foot from its ankle, and around the toes from their joint
    shoe: [Vec<Vec3>; 2],
}

#[derive(Debug, Clone)]
pub(super) struct Actor {
    pub name: String,
    pub model: Arc<Model>,
    pub build: Build,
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
    pub dances: Vec<Danced>,
    /// When it is hit: from where in its own axes, and how hard
    pub jolts: Vec<(f32, f32, f32)>,
    /// When it sleeps
    pub sleeps: Vec<(f32, f32)>,
    /// When it holds someone in its arms
    pub hugs: Vec<(f32, f32)>,
    /// When it is very near to someone, as it should be
    pub touches: Vec<(f32, f32, Role)>,
    /// When it is not on its two feet
    pub bouts: Vec<Bout>,
    /// What it takes off or puts on, and when
    pub worn: Vec<(f32, String, bool)>,
    pub seed: u32,
}

/// What an actor sees of the others.
pub(super) trait World {
    fn eyes_of(&self, role: Role, time: f32) -> Vec3;
    fn camera(&self, time: f32) -> Vec3;
    fn node(&self, node: NodeId, time: f32) -> Vec3;
    fn torso(&self, role: Role, time: f32) -> Torso;
    /// How deep the back of someone is, see [`Actor::back`].
    fn back(&self, role: Role, place: [f32; 3], time: f32) -> f32;
}

/// The squares of the back
const SQUARE: f32 = 0.05;
const ACROSS: usize = 12;
const HIGH: usize = 14;
type Squares = [[f32; ACROSS]; HIGH];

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

impl Build {
    /// How far a foot has to come up so that it touches the ground and nothing of it is below.
    fn stands_on(&self, ankle: Vec3, pitch: f32, kneels: f32) -> Option<f32> {
        let l = &self.legs;
        let toes = Quat::from_rotation_x(pitch - bent_toes(pitch, kneels));
        let foot = Quat::from_rotation_x(pitch);
        let joint = ankle + foot * vec3(0.0, l.toes - l.ankle.y, l.ball);
        let lows = [(ankle, foot), (joint, toes)];
        (lows.iter().zip(&self.shoe))
            .flat_map(|((at, turn), points)| points.iter().map(move |p| (*at + *turn * *p).y))
            .reduce(f32::min)
            .map(|low| -low)
    }
}

impl Actor {
    /// `Err` has the name of a bone that the model does not have.
    pub fn new(
        name: &str,
        mut model: Model,
        spot: Spot,
        seed: u32,
        floor: Arc<Ground>,
    ) -> Result<Self, String> {
        let bag = super::bag::part(&mut model);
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
            toes: place("leftToes").map_or(0.0, |t| (t.y - ground).clamp(0.0, 0.06)),
        };
        let head = get("head");
        let scale = legs.leg() / 0.8;
        let chest = place("chest").unwrap_or(get("spine"));
        let limbs = limbs(&model, &scene, &at);
        let bends: Vec<NodeId> = limbs.iter().flat_map(|l| [l.0, l.1]).collect();
        let mut whole = model.clone();
        let (stiff, thin) = split(&mut whole, scale, &bends);
        let mut backs: Vec<(String, Squares)> = Vec::new();
        let mut bags: Vec<(String, Vec<(f32, f32)>)> = Vec::new();
        let breast = {
            let high = get("leftUpperArm").y;
            let mut front = Vec::new();
            for (id, parts) in parts(&model, &scene, &at) {
                let Some(g) = scene.pose(id) else { continue };
                let mut behind = [0.0f32; HIGH];
                let mut back = [[0.0f32; ACROSS]; HIGH];
                let thin = thin.get(&NodeId(id.0 - at.offset));
                for (i, (p, part)) in g.positions.iter().zip(&parts).enumerate() {
                    if thin.is_some_and(|t| t.contains(&i)) {
                        continue;
                    }
                    let p = flip * *p;
                    if *part != Part::Body {
                        continue;
                    }
                    let own = p - chest;
                    let is_near = p.x.abs() < 0.1 * scale && p.y < high && p.y > high - 0.2 * scale;
                    if is_near && own.z > 0.0 {
                        front.push(own.z);
                    }
                    let over = p - hips;
                    let row = (over.y / SQUARE) as usize;
                    if over.y > 0.0 && row < HIGH && over.x.abs() < 0.2 {
                        behind[row] = behind[row].max(-over.z);
                    }
                    let (row, column) = (own.y / SQUARE + 7.0, own.x / SQUARE + 6.0);
                    let is_on =
                        (0.0..HIGH as f32).contains(&row) && (0.0..ACROSS as f32).contains(&column);
                    // A long arm of a machine or a cape is not a back.
                    if is_on && (0.0..0.35).contains(&-own.z) {
                        let square = &mut back[row as usize][column as usize];
                        *square = square.max(-own.z);
                    }
                }
                if back.iter().flatten().any(|deep| *deep > 0.0) {
                    backs.push((names(&model, &scene, &at, id), back));
                }
                let parts: Vec<(f32, f32)> = (behind.iter().enumerate())
                    .filter(|(_, deep)| **deep > 0.12 * scale)
                    .map(|(i, deep)| ((i as f32 + 0.5) * SQUARE, *deep))
                    .collect();
                if !parts.is_empty() {
                    bags.push((names(&model, &scene, &at, id), parts));
                }
            }
            front.sort_by(f32::total_cmp);
            // Without buttons and bags
            let deep = front
                .get(front.len() * 9 / 10)
                .copied()
                .unwrap_or(0.1 * scale);
            deep.clamp(0.07 * scale, 0.17 * scale)
        };
        let thumbs = SIDES.map(|side| {
            let all =
                ["Metacarpal", "Proximal", "Distal"].map(|p| place(&format!("{side}Thumb{p}")));
            let sign = if side == "left" { 1.0 } else { -1.0 };
            let own = vec3(sign * 0.7, -0.2, 0.7).normalize();
            let way = |a: Option<Vec3>, b: Option<Vec3>| match (a, b) {
                (Some(a), Some(b)) => (b - a).normalize_or(own),
                _ => own,
            };
            [way(all[0], all[1]), way(all[1], all[2])]
        });
        let eyes =
            place("leftEye").map_or(vec3(0.0, 0.07, 0.08) * scale, |e| (e - head).with_x(0.0));
        let shoe = shoe(&model, &scene, &at, flip, 0.06 * scale);
        let build = Build {
            scale,
            hair: (bounds.max.y - head.y).clamp(0.12, 0.6),
            eyes,
            arm: get("leftUpperArm").distance(get("leftLowerArm"))
                + get("leftLowerArm").distance(get("leftHand")),
            shoulder: get("leftUpperArm") - hips,
            chest: chest - hips,
            head: head.y - hips.y,
            breast,
            backs,
            bag: (bag.iter())
                .map(|id| names(&model, &scene, &at, at.node(*id)))
                .collect(),
            bags,
            limbs,
            stiff,
            thumbs,
            shoe,
            legs: legs.clone(),
        };
        Ok(Self {
            name: name.to_owned(),
            model: Arc::new(whole),
            build,
            way: Way::new(legs, spot, floor),
            postures: Vec::new(),
            looks: vec![(0.0, Look::Ahead)],
            hands: [Vec::new(), Vec::new()],
            gestures: Vec::new(),
            motions: Vec::new(),
            moods: Vec::new(),
            lips: Vec::new(),
            beats: Vec::new(),
            dances: Vec::new(),
            jolts: Vec::new(),
            sleeps: Vec::new(),
            hugs: Vec::new(),
            touches: Vec::new(),
            bouts: Vec::new(),
            worn: Vec::new(),
            seed,
        })
    }

    /// Where the hips are over a chair or in a kneeling pose, from the spot of the feet.
    pub fn seat(&self, posture: Posture) -> Vec3 {
        let l = &self.build.legs;
        let joint = l.joint.with_x(0.0);
        match posture {
            Posture::Stand => vec3(0.0, l.hips, 0.0),
            Posture::Sit(height) => {
                vec3(0.0, height + 0.1 * self.build.scale, -0.9 * l.thigh) - joint
            }
            Posture::Floor(high) => {
                vec3(0.0, high + 0.1 * self.build.scale, -0.5 * l.leg()) - joint
            }
            // The hip joints turn with the bones above them.
            Posture::Lie(_) => vec3(0.0, 0.085 * self.build.scale - joint.z, joint.y),
            Posture::Kneel(cushion) => {
                let knee = 0.06 * self.build.scale;
                let high = 0.24 * l.leg();
                let front = l.ankle.z + 2.0 * l.ball + l.shin * 0.99;
                let back = (l.thigh * l.thigh - (high - knee).powi(2)).max(0.0).sqrt();
                vec3(0.0, cushion + high, front - back * 0.99) - joint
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
        from == Posture::Stand && to == Posture::Stand && !self.is_busy(time)
    }

    pub fn last_posture(&self) -> Posture {
        self.postures.last().map_or(Posture::Stand, |p| p.2)
    }

    /// The top of the hair above the eyes, and the chin below them.
    pub fn face(&self) -> (f32, f32) {
        let up = (self.build.hair - self.build.eyes.y).max(0.05);
        (up, self.build.eyes.y.max(0.03) + 0.03 * self.build.scale)
    }

    /// From the soles to the top of the hair.
    pub fn tall(&self) -> f32 {
        self.build.legs.hips + self.build.head + self.build.hair
    }

    /// Whether it wears a part at a time.
    pub fn wears(&self, name: &str, time: f32) -> bool {
        let is = |w: &&(f32, String, bool)| w.0 <= time && name.contains(w.1.as_str());
        self.worn.iter().rev().find(is).is_none_or(|w| w.2)
    }

    /// How much it sits, kneels or lies, `0..1`.
    pub fn is_low(&self, time: f32) -> f32 {
        let (from, to, part) = self.posture(time);
        let is = |p: Posture| f32::from(u8::from(p != Posture::Stand));
        is(from) + (is(to) - is(from)) * ease(part * 1.5)
    }

    /// Whether it kneels or sits on the ground, also on the way there.
    pub fn is_on_knees(&self, time: f32) -> bool {
        let (from, to, _) = self.posture(time);
        let is = |p: Posture| matches!(p, Posture::Kneel(_) | Posture::Floor(_));
        is(from) || is(to)
    }

    /// Keeps long things that it wears above what it lies on. `part` is how much it lies, `0..1`.
    pub fn lift(&self, scene: &mut Scene, at: &ModelInstance, ground: &Ground, part: f32) {
        if part <= 0.0 {
            return;
        }
        for (bone, end, thick) in &self.build.limbs {
            let (bone, end) = (at.node(*bone), at.node(*end));
            let (from, to) = (scene.world_position(bone), scene.world_position(end));
            let Some(top) = ground.between(to, to.y - 0.12, to.y + 0.7) else {
                continue;
            };
            let low = top + thick;
            let long = from.distance(to);
            if to.y >= low || long < 1e-3 {
                continue;
            }
            // As hair: it turns around its start until the end is up.
            let rise = (low - from.y).clamp(-0.98 * long, 0.98 * long);
            let level = (to - from).with_y(0.0).normalize_or(Vec3::X);
            let goal = level * (long * long - rise * rise).max(0.0).sqrt() + Vec3::Y * rise;
            let turn = Quat::from_rotation_arc((to - from) / long, goal / long);
            let turn = Quat::IDENTITY.slerp(turn, part);
            let own = scene.world_matrix(bone).to_scale_rotation_translation().1;
            let above = scene[bone].parent().map_or(Quat::IDENTITY, |p| {
                scene.world_matrix(p).to_scale_rotation_translation().1
            });
            scene[bone].rotation = (above.inverse() * turn * own).normalize();
        }
        self.turn_up(scene, at, ground, part);
    }

    /// How far the back leans against a bag when it lies on it, in radians.
    fn recline(&self, time: f32) -> f32 {
        let low = 0.085 * self.build.scale + 0.03;
        let worn = self.build.bags.iter().filter(|b| self.wears(&b.0, time));
        worn.map(|b| leans(&b.1, low)).fold(0.0, f32::max)
    }

    pub fn scale(&self) -> f32 {
        self.build.scale
    }

    /// From the hips to the middle of the head.
    pub fn trunk(&self) -> f32 {
        self.build.head + 0.08 * self.build.scale
    }

    pub fn leg(&self) -> f32 {
        self.build.legs.leg()
    }

    pub fn arm(&self) -> f32 {
        self.build.arm
    }

    /// How far the breast is in front of the middle of the body.
    pub fn breast(&self) -> f32 {
        self.build.breast
    }

    /// The middle of a closed hand, in a scene in which it has its pose.
    pub fn fist(&self, scene: &Scene, at: &ModelInstance, side: usize) -> Vec3 {
        let bone = |name: &str| {
            let id = self.model.bone(at, &format!("{}{name}", SIDES[side]));
            scene.world_position(id.unwrap_or(at.root))
        };
        let (elbow, wrist) = (bone("LowerArm"), bone("Hand"));
        wrist + (wrist - elbow).normalize_or(Vec3::NEG_Y) * 0.08 * self.build.scale
    }

    /// The trunk, the head and the limbs, in a scene in which it has its pose.
    pub fn solids(&self, scene: &Scene, at: &ModelInstance) -> Vec<Solid> {
        let scale = self.build.scale;
        let place = |bone: &str| {
            let id = self.model.bone(at, bone)?;
            Some(scene.world_position(id))
        };
        let mut all = Vec::new();
        let mut add = |from: Option<Vec3>, to: Option<Vec3>, radius: f32| {
            if let (Some(from), Some(to)) = (from, to) {
                let radius = radius * scale;
                all.push(Solid { from, to, radius });
            }
        };
        let neck = place("neck").or_else(|| place("head"));
        add(place("hips"), place("chest").or(neck), 0.105);
        add(place("chest"), neck, 0.095);
        let up = self.torso(scene, at).turn * Vec3::Y * 0.09 * scale;
        add(place("head"), place("head").map(|p| p + up), 0.095);
        for side in SIDES {
            let bone = |name: &str| place(&format!("{side}{name}"));
            add(bone("UpperArm"), bone("LowerArm"), 0.045);
            add(bone("LowerArm"), bone("Hand"), 0.035);
            add(bone("UpperLeg"), bone("LowerLeg"), 0.07);
            add(bone("LowerLeg"), bone("Foot"), 0.05);
        }
        all
    }

    /// Places in the middle of a hand and its fingers, in a scene in which it has its pose.
    pub fn hand_places(&self, scene: &Scene, at: &ModelInstance, side: usize) -> Vec<Vec3> {
        let bones = [
            "Hand",
            "MiddleProximal",
            "IndexDistal",
            "MiddleDistal",
            "LittleDistal",
        ];
        (bones.iter())
            .filter_map(|b| self.model.bone(at, &format!("{}{b}", SIDES[side])))
            .map(|id| scene.world_position(id))
            .collect()
    }

    /// The breast in the world, in a scene in which it has its pose.
    pub fn torso(&self, scene: &Scene, at: &ModelInstance) -> Torso {
        let find = |name: &'static str| Some((name, self.model.bone(at, name)?));
        let (name, id) = (find("chest").or_else(|| find("spine"))).unwrap_or(("hips", at.root));
        let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
        let rest = self.model.rest_of(name).unwrap_or_default();
        Torso {
            at: scene.world_position(id),
            turn: turn * rest.inverse() * axes(&self.model).inverse(),
            scale: self.build.scale,
        }
    }

    /// How deep the back is behind the bone of the breast, under a hand. Its wrist is at this place
    /// from the bone, and its fingers reach so far to the spine: `[x, y, reach]`. With all that it wears
    /// at a time.
    pub fn back(&self, [x, y, reach]: [f32; 3], time: f32) -> f32 {
        let part = |v: f32, count: usize| {
            ((v / SQUARE + count as f32 / 2.0).max(0.0) as usize).min(count - 1)
        };
        let tip = x - x.signum() * reach * self.build.scale;
        let (left, right) = (x.min(tip) - 0.02, x.max(tip) + 0.02);
        let worn = (self.build.backs.iter()).filter(|(name, _)| self.wears(name, time));
        let rows = worn.flat_map(|(_, all)| &all[part(y - 0.05, HIGH)..=part(y + 0.1, HIGH)]);
        let near = rows.flat_map(|r| &r[part(left, ACROSS)..=part(right, ACROSS)]);
        near.copied().fold(0.07 * self.build.scale, f32::max)
    }

    /// The meshes of a bag on the back that it wears at a time.
    pub fn bag(&self, time: f32) -> Vec<String> {
        let is_deep = |all: &Squares| {
            let deep = all.iter().flatten().copied().fold(0.0, f32::max);
            deep > 0.24 * self.build.scale
        };

        let all = self.build.backs.iter();
        let deep = all.filter(|(_, squares)| is_deep(squares)).map(|b| &b.0);
        let mut names: Vec<String> = deep.chain(&self.build.bag).cloned().collect();
        names.sort();
        names.dedup();
        names.retain(|name| self.wears(name, time));
        names
    }

    /// What it dances at a time.
    fn moves(&self, time: f32) -> Moves {
        let now = |d: &&Danced| (d.start..=d.end).contains(&time);
        (self.dances.iter().find(now)).map_or_else(Moves::default, |d| d.at(time))
    }

    /// How the body goes back from a hit: the lean, and the turn of the head.
    fn jolt(&self, time: f32) -> (f32, f32) {
        let one = |(start, side, hard): &(f32, f32, f32)| {
            let x = (time - start) / 0.7;
            if !(0.0..1.0).contains(&x) {
                return (0.0, 0.0);
            }
            let far = if x < 0.15 {
                ease(x / 0.15)
            } else {
                1.0 - ease((x - 0.15) / 0.85)
            };
            (-0.38 * hard * far, 0.5 * side * hard * far)
        };
        let all = self.jolts.iter().map(one);
        all.fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// Whether it lies at a time, or is on the way.
    pub fn lies(&self, time: f32) -> bool {
        let (from, to, part) = self.posture(time);
        matches!(to, Posture::Lie(_)) || (matches!(from, Posture::Lie(_)) && part < 1.0)
    }

    /// How much it has someone in its arms, `0..1`.
    fn hugs(&self, time: f32) -> f32 {
        let part =
            |(start, end): &(f32, f32)| ease((time - start) / 0.6) * ease((end - time) / 0.6);
        self.hugs.iter().map(part).fold(0.0, f32::max)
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
        let (from, to, part) = self.posture(time);
        let share = |is: fn(Posture) -> bool| {
            let is = |p: Posture| f32::from(u8::from(is(p)));
            is(from) + (is(to) - is(from)) * ease(part)
        };
        let lies = share(|p| matches!(p, Posture::Lie(_)));
        let flat = share(|p| matches!(p, Posture::Lie(_) | Posture::Floor(_)));
        let mut spot = middle.spot;
        for posture in [from, to] {
            if let Posture::Lie(there) = posture
                && lies > 0.0
            {
                spot.at = spot.at.lerp(there.at, lies);
                spot.yaw += turned(spot.yaw, there.yaw) * lies;
            }
        }
        let root = &mut scene[at.root];
        root.position = spot.at;
        root.rotation = spot.turn() * axes(&self.model);

        // The hips: over the feet, or on the way to a seat.
        let dance = self.moves(time);
        let roll = dance.roll * dance.part;
        let sits = {
            let is = |p: Posture| f32::from(u8::from(p != Posture::Stand));
            is(from) + (is(to) - is(from)) * ease(part)
        };
        let kneels = {
            let is = |p: Posture| f32::from(u8::from(matches!(p, Posture::Kneel(_))));
            is(from) + (is(to) - is(from)) * ease(part)
        };
        let cushion = {
            let high = |p: Posture| match p {
                Posture::Kneel(high) => high,
                _ => 0.0,
            };
            high(from) + (high(to) - high(from)) * ease(part)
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
                let pivot = vec3(ankle.x, l.toes, ankle.z + l.ball);
                let arm = Quat::from_rotation_x(pitch) * (ankle - pivot);
                let lies = ease(under) * (l.ankle.y + 0.045 * scale - 2.0 * l.toes);
                // The tips of the toes do not go through the ground.
                let tips = 0.06 * scale * (pitch - bent_toes(pitch, kneels)).sin();
                let up = self.build.stands_on(pivot + arm, pitch, kneels);
                let up = up.unwrap_or(lies.max(tips - 0.6 * l.toes));
                let lift = Vec3::Y * (up + cushion);
                foot.ankle = spot.at + spot.turn() * (pivot + arm + lift);
                (foot.pitch, foot.yaw) = (pitch, spot.yaw);
                foot.tilt = Quat::IDENTITY;
            }
            if flat > 0.0 {
                // Heels on the ground, as far as the legs are long
                let sign = if side == 0 { 1.0 } else { -1.0 };
                let seat = |p: Posture| match p {
                    Posture::Lie(_) => vec3(0.0, 0.0, 0.0),
                    Posture::Floor(high) => vec3(0.0, high, self.seat(p).z),
                    other => self.seat(other).with_y(0.0),
                };
                let seat = seat(from).lerp(seat(to), ease(part));
                let bent = 0.997 - 0.067 * (1.0 - lies);
                let there = seat
                    + vec3(
                        sign * l.ankle.x.abs() * 1.1,
                        0.06 * scale,
                        l.joint.z * (1.0 - lies) + l.leg() * bent,
                    );
                let there = spot.at + spot.turn() * there;
                let lift = Vec3::Y * (flat * PI).sin() * 0.08 * scale;
                foot.ankle = foot.ankle.lerp(there, flat) + lift;
                foot.pitch += (-1.15 - foot.pitch) * flat;
                foot.yaw = foot.yaw + turned(foot.yaw, spot.yaw + sign * 0.2) * flat;
                foot.tilt = foot.tilt.slerp(Quat::IDENTITY, flat);
            }
            foot
        });
        let (runs, phase) = self.way.runs(time);
        let mut hips = self.seat(from).lerp(self.seat(to), ease(part));
        // On the ball of a foot, and up between two of them
        hips.y -= runs * (0.03 + 0.035 * (phase * TAU - 0.9).cos()) * scale;
        let hugs = self.hugs(time);
        hips.y -= dance.down * dance.part * scale;
        hips.y -= calm * (self.crouch(0, time, spot)).max(self.crouch(1, time, spot));
        let mut sway = 0.0;
        if calm > 0.0 {
            // On one leg the body leans over it. Standing, the weight goes from leg to leg.
            let load = feet[0].stands - feet[1].stands;
            let still = 1.0 - (middle.speed / 0.4).min(1.0);
            sway = (load * 0.022 + drift(0.13, 1.0) * 0.012 * still) * scale * calm;
            hips.x += sway;
            hips.y -= l.leg() * 0.012 * calm;
            let mut low = self.limit(hips, spot, &feet);
            // On a stair and in a run the longest leg changes at once. The body knows it before.
            let ahead = |dt: f32, is_run: bool| {
                let near: Vec<f32> = (-6..=6)
                    .map(|i| {
                        let time = time + i as f32 * dt;
                        let there = self.way.middle(time).spot;
                        let mut feet = [0, 1].map(|side| self.way.foot(side, time));
                        if is_run && feet[0].stands.max(feet[1].stands) > 0.0 {
                            // A foot in the air does not hold the body.
                            let down = usize::from(feet[1].stands > feet[0].stands);
                            feet[1 - down] = feet[down];
                        } else if is_run {
                            return there.at.y + hips.y;
                        }
                        there.at.y + self.limit(hips, there, &feet)
                    })
                    .collect();
                let least = near
                    .windows(7)
                    .map(|w| w.iter().copied().fold(f32::MAX, f32::min));
                least.sum::<f32>() / 7.0 - spot.at.y
            };
            let steep = self.steep(time);
            if steep > 0.0 {
                low += (ahead(0.03, false) - low) * steep;
            }
            if runs > 0.0 {
                low += (ahead(0.015, true) - low) * runs;
            }
            hips.y += (low - hips.y) * calm;
        }

        // The back, as rotations in the space of the actor
        let stride = self.way.stride(time) * calm;
        let brisk = (middle.speed / 1.1).min(1.4);
        let deep = if lies > 0.0 {
            0.15
        } else if kneels > 0.0 {
            0.3
        } else {
            0.6
        };
        let jolt = self.jolt(time);
        // Uphill the body leans to the front, and downhill a bit to the back.
        let climb = (middle.climb * 0.3).clamp(-0.06, 0.16) * calm;
        let mut lean = climb
            + runs * 0.16
            + jolt.0
            + dance.lean * dance.part
            + hugs * 0.09
            + 0.035 * brisk
            + moves * deep
            + drift(0.11, 5.0) * 0.012;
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
        shake += jolt.1;
        // Past the head of the other one
        shake -= hugs * 0.25;
        tilt += hugs * 0.16 + dance.tilt * dance.part;
        let speaks = self.speaks(time);
        tilt += speaks * drift(0.5, 21.0) * 0.07;
        shake += speaks * drift(0.4, 25.0) * 0.08;
        // What is far away needs the back too.
        let twist = -stride * 0.09 + dance.twist * dance.part;
        let mut reach_turn = 0.0;
        for side in 0..2 {
            let (more, turn) = self.stretch(side, time, spot, hips);
            lean += more;
            reach_turn += turn;
            nod -= more * 0.5;
        }
        // Someone who lies has all of this in the axes of the bed.
        let bed = Quat::from_rotation_x(-FRAC_PI_2 * lies - 0.12 * (flat - lies));
        let hips_turn = bed
            * Quat::from_rotation_y(twist)
            * Quat::from_rotation_z(-sway * 1.2 - roll * 0.35)
            * Quat::from_rotation_x(lean * 0.35);
        // Bending from the hips moves them back, so that the actor does not fall over.
        hips.z -= (lean - 0.035 * brisk).max(0.0) * 0.16 * scale * calm;
        let back = |part: f32| {
            bed * Quat::from_rotation_y(twist * (1.0 - 2.0 * part) + reach_turn * part)
                * Quat::from_rotation_z(sway * 0.6 * part - roll * part)
                * Quat::from_rotation_x(lean * (0.35 + 0.65 * part) + breath * 0.008 * part)
        };
        // On a bag the back is not flat.
        let recline = if lies > 0.0 {
            Quat::from_rotation_x(self.recline(time) * lies)
        } else {
            Quat::IDENTITY
        };
        let (spine, chest) = (recline * back(0.5), recline * back(1.0));
        let bed = recline * bed;
        let turn = |scene: &mut Scene, bone: &str, q: Quat| self.model.aim(scene, at, bone, q);
        turn(scene, "hips", hips_turn);
        turn(scene, "spine", spine);
        turn(scene, "chest", chest);
        turn(scene, "upperChest", chest);
        if let Some(id) = self.model.bone(at, "hips") {
            self.move_to(scene, id, spot.at + spot.turn() * hips);
        }

        // The head
        let (yaw, pitch) = self.gaze(scene, at, spot, bed, time, world);
        // The pillow
        let head = bed
            * Quat::from_rotation_x(0.22 * lies)
            * Quat::from_rotation_y(yaw * 0.8 + shake)
            * Quat::from_rotation_x(pitch * 0.65 + nod)
            * Quat::from_rotation_z(tilt);
        turn(scene, "neck", chest.slerp(head, 0.45));
        turn(scene, "head", head);

        // The arms hang and swing against the legs.
        for (side, name) in SIDES.iter().enumerate() {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let swing = -sign * stride * 0.42 * brisk.min(1.0) + drift(0.2, 3.0 + sign) * 0.02;
            let (up, front, elbow) = dance.arms[side];
            let hangs = 1.27 - 0.2 * lies + 0.01 * breath - up * dance.part * 2.2;
            let swing = swing * (1.0 + 0.7 * runs) + 0.1 * runs;
            let swing = swing + (front - swing) * dance.part;
            let upper =
                chest * Quat::from_rotation_x(-swing - 0.03) * Quat::from_rotation_z(-sign * hangs);
            // Hands talk too.
            let talk =
                speaks * (0.3 + 0.35 * drift(0.6, 31.0 + 5.0 * sign)) * (1.0 - brisk.min(1.0));
            let bend = 0.22 + 0.25 * swing.max(0.0) + 0.1 * brisk + talk.max(0.0) * calm;
            let bend = bend + (elbow - bend) * dance.part;
            let bend = bend + (1.5 + 0.25 * swing - bend) * runs;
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
            let to =
                Quat::from_rotation_y(foot.yaw) * vec3(sign * 0.12, 3.0 * flat, 3.0 * (1.0 - flat));
            let hip = foot.ankle.lerp(spot.at + spot.turn() * hips, 0.5);
            let above = ["Upper", "Lower"].map(|p| self.model.bone(at, &format!("{name}{p}Leg")));
            if let [Some(upper), Some(lower)] = above {
                scene.bend_limb([upper, lower, id], foot.ankle, Some(hip + to * scale));
            }
            let tilt = spot.turn().inverse() * foot.tilt * spot.turn();
            let own = tilt * Quat::from_rotation_y(turned(spot.yaw, foot.yaw));
            turn(
                scene,
                &format!("{name}Foot"),
                own * Quat::from_rotation_x(foot.pitch),
            );
            let toes = foot.pitch - bent_toes(foot.pitch, kneels);
            let toes = own * Quat::from_rotation_x(toes);
            turn(scene, &format!("{name}Toes"), toes);
        }

        for side in 0..2 {
            self.hand(
                scene,
                at,
                side,
                time,
                sits * calm_hands(part, from, to) * (1.0 - lies),
                chest,
                spot,
                world,
            );
        }
        self.whole(scene, at, time, |role| Some(world?.torso(role, time)));
    }

    /// How high the hips can be, so that no leg gets longer than it is. All in the space of the actor.
    fn limit(&self, hips: Vec3, spot: Spot, feet: &[super::gait::Foot; 2]) -> f32 {
        let (l, scale) = (&self.build.legs, self.build.scale);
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
        lower(hips.y, limit, 0.004 * scale)
    }

    /// Whether the ground goes up or down around a time, `0..1`.
    fn steep(&self, time: f32) -> f32 {
        let high = |i: i32| self.way.middle(time + i as f32 * 0.2).spot.at.y;
        let (low, top) = (-2..=2).fold((f32::MAX, f32::MIN), |(a, b), i| {
            (a.min(high(i)), b.max(high(i)))
        });
        ease((top - low) / 0.06)
    }

    /// How much it is in a line, `0..1`.
    fn speaks(&self, time: f32) -> f32 {
        (self.lips.iter())
            .map(|(start, end, _)| {
                ease((time - start + 0.1) / 0.5) * ease((end + 0.4 - time) / 0.5)
            })
            .fold(0.0, f32::max)
    }

    /// How far the knees bend for a hand that takes something low.
    fn crouch(&self, side: usize, time: f32, spot: Spot) -> f32 {
        let list = &self.hands[side];
        let i = list.partition_point(|r| r.start <= time);
        let own = |i: usize| {
            let Some(Goal::At(to)) = i.checked_sub(1).map(|i| list[i].goal) else {
                return 0.0;
            };
            let legs = &self.build.legs;
            let shoulder = spot.at.y + legs.hips + self.build.shoulder.y;
            // To the side an arm gets less far down.
            let own = spot.turn() * vec3(self.build.shoulder.x * [1.0, -1.0][side], 0.0, 0.0);
            let aside = (to - spot.at - own).with_y(0.0).length();
            let aside = aside.min(0.6 * self.build.arm);
            let low = shoulder - to.y - (self.build.arm.powi(2) - aside * aside).sqrt();
            (0.95 * low).clamp(0.0, 0.72 * legs.leg())
        };
        let part = i.checked_sub(1).map_or(1.0, |i| {
            ease((time - list[i].start) / (list[i].end - list[i].start).max(1e-3))
        });
        let (a, b) = (own(i.saturating_sub(1)), own(i));
        a + (b - a) * part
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
            // Two hands share it.
            let more = if list[i - 1].grip.is_both {
                more * 0.65
            } else {
                more
            };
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
    pub fn move_to(&self, scene: &mut Scene, id: NodeId, to: Vec3) {
        let parent = scene[id].parent();
        let to = parent.map_or(to, |p| scene.world_matrix(p).inverse().transform_point3(to));
        scene[id].position = to;
    }

    /// Bends the fingers of a hand with this rotation.
    pub fn close(&self, scene: &mut Scene, at: &ModelInstance, side: usize, hand: Quat, bend: f32) {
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
        // The thumb goes around from the other side.
        let closed = ((bend - 0.3) / 0.25).clamp(0.0, 1.0);
        let rest = self.build.thumbs[side];
        let ways = if bend > 0.95 {
            // Over the fingers of a fist
            [
                vec3(0.62, -0.5, 0.6),
                vec3(0.55, -0.75, -0.35),
                vec3(0.2, -0.5, -0.85),
            ]
        } else {
            [
                vec3(0.45, -0.62, 0.64),
                vec3(0.4, -0.9, 0.15),
                vec3(0.8, -0.6, -0.05),
            ]
        };
        for (i, part) in ["Metacarpal", "Proximal", "Distal"].into_iter().enumerate() {
            let to = (ways[i] * vec3(sign, 1.0, 1.0)).normalize();
            let arc = Quat::from_rotation_arc(rest[i.min(1)], to);
            let q = hand * Quat::IDENTITY.slerp(arc, closed);
            self.model
                .aim(scene, at, &format!("{}Thumb{part}", SIDES[side]), q);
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
        (goal, grip): (Goal, Grip),
        time: f32,
        rest: (Vec3, Quat),
        chest: Quat,
        spot: Spot,
        others: Option<&dyn World>,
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
        let palm = grip.offset(sign, scale);
        let wrist = |grip: Vec3, hand: Quat| grip - world * (hand * palm);
        let axes = |x: Vec3, y: Vec3| Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)));
        let resting = (rest.0, rest.1, 0.28);
        match goal {
            Goal::Rest => resting,
            Goal::At(place) => {
                // A hand that reaches down comes from above.
                let way = world.inverse() * (place - shoulder);
                let yaw = if grip.is_both {
                    0.0
                } else {
                    yaw_of(way).clamp(-0.9, 0.9)
                };
                let hand = Quat::from_rotation_y(yaw) * holds;
                (wrist(place, hand), hand, grip.bend())
            }
            Goal::Own(place) => {
                let place = self.own(scene, at, place, side, chest, spot, grip);
                let turn = if grip.is_both { 0.0 } else { -sign * 0.55 };
                let hand = Quat::from_rotation_y(turn) * holds;
                (wrist(place, hand), hand, grip.bend())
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
            Goal::Pose(arm) => {
                let (to, way, back, bend) = arm.pose(self.build.shoulder.x / self.build.arm);
                let out = vec3(sign, 1.0, 1.0);
                let (way, back) = (way.normalize() * out, back * out);
                let back = (back - way * back.dot(way)).normalize_or(Vec3::Y);
                let hand = chest * axes(way * sign, back);
                let to = chest * (to * out * self.build.arm);
                (shoulder + world * to, hand, bend)
            }
            Goal::Strike(role) => {
                let Some(others) = others else { return resting };
                let to = others.eyes_of(role, time) - Vec3::Y * 0.05 * scale;
                let way = (to - shoulder).normalize_or(spot.front());
                let front = Quat::from_rotation_y(-sign * FRAC_PI_2);
                let hand = Quat::from_rotation_arc(Vec3::Z, world.inverse() * way) * front;
                // It stops a hand before the skin.
                let far = ((to - shoulder).length() - 0.2 * scale).min(self.build.arm * 0.985);
                (shoulder + way * far, hand, 1.25)
            }
            Goal::Open => {
                let to = vec3(sign * 0.2, -0.1, 0.36) * scale;
                let hand = Quat::from_rotation_y(sign * 0.25) * holds;
                (shoulder + world * (chest * to), hand, 0.15)
            }
            Goal::Back(role) | Goal::Blade(role) => {
                let Some(they) = others.map(|w| w.torso(role, time)) else {
                    return resting;
                };
                // The right arm is over, and the left one under the arm of the other one, who has
                // the left side at the right of this one.
                let (x, y) = match goal {
                    Goal::Blade(_) => (0.12, 0.05),
                    _ if side == 1 => (0.11, 0.08),
                    _ => (0.12, -0.13),
                };
                // Next to a bag, not over it: with the fingers to the spine, or up along the side
                let ways = [(0.35, 0.17), (1.35, 0.05)];
                let places = [0.0, 0.05, 0.1]
                    .into_iter()
                    .flat_map(|dx| [0.0, -0.07, 0.07, -0.14, 0.14].map(|dy| (dx, dy)));
                let all = ways
                    .iter()
                    .flat_map(|way| places.clone().map(move |p| (*way, p)));
                let look = |((up, reach), (dx, dy)): ((f32, f32), (f32, f32))| {
                    let to = vec3(-sign * (x + dx), y + dy, 0.0) * they.scale;
                    let back = others.map_or(0.1, |w| w.back(role, [to.x, to.y, reach], time));
                    (to, back, up)
                };
                let mut best = look(((0.35, 0.17), (0.0, 0.0)));
                for one in all {
                    if best.1 < 0.16 * they.scale {
                        break;
                    }
                    let next = look(one);
                    if next.1 < best.1 - 0.01 {
                        best = next;
                    }
                }
                let (to, back, up) = best;
                let to = to - Vec3::Z * (back + 0.03 * scale);
                // The palm is on the back.
                let hand = axes(Vec3::NEG_X, Vec3::Z);
                let hand = Quat::from_rotation_z(-sign * up) * hand;
                (they.at + they.turn * to, hand, 0.2)
            }
            Goal::Shoulder(role) => {
                let Some(they) = others.map(|w| w.torso(role, time)) else {
                    return resting;
                };
                let to = vec3(-sign * 0.17, 0.14, 0.05) * they.scale;
                // From outside, with the fingers to the back
                let hand = axes(Vec3::Z * sign, vec3(sign * 0.8, 0.6, 0.0));
                (they.at + they.turn * to, hand, 0.3)
            }
            Goal::Join { with, kind } => {
                let Some(they) = others.map(|w| w.torso(with, time)) else {
                    return resting;
                };
                let own = self.torso(scene, at);
                let middle = (own.at + they.at) * 0.5;
                let size = f32::midpoint(own.scale, they.scale);
                match kind {
                    Join::Shake | Join::Facing => {
                        let is_shake = kind == Join::Shake;
                        let beat = if is_shake {
                            (time * TAU * 2.0).sin() * 0.025
                        } else {
                            0.0
                        };
                        let low = if is_shake { -0.1 } else { -0.22 };
                        let aside = if is_shake { 0.0 } else { 0.12 };
                        let out = (own.turn * vec3(sign, 0.0, 0.0)).with_y(0.0) * aside;
                        let place = middle + (Vec3::Y * (low + beat) + out) * size;
                        let way = world.inverse() * (place - shoulder);
                        let hand = Quat::from_rotation_y(yaw_of(way).clamp(-0.7, 0.7)) * holds;
                        (wrist(place, hand), hand, 0.56)
                    }
                    Join::Hang => {
                        let place = middle - Vec3::Y * 0.4 * size + spot.front() * 0.04;
                        // One palm looks to the back and the other one to the front.
                        let turn = if with.0 > self.seed as usize - 1 {
                            -1.0
                        } else {
                            1.0
                        };
                        let hand = Quat::from_rotation_y(turn * sign * FRAC_PI_2) * rest.1;
                        (wrist(place, hand), hand, 0.5)
                    }
                    Join::Waltz => {
                        let out = own.turn * (Vec3::X * sign) - they.turn * (Vec3::X * sign);
                        let out = out.with_y(0.0).normalize_or(world * Vec3::X * sign);
                        let place = middle + (out * 0.42 + Vec3::Y * 0.1) * size;
                        let front = world.inverse() * out;
                        let hand = Quat::from_rotation_y(yaw_of(front)) * holds;
                        (wrist(place, hand), hand, 0.45)
                    }
                }
            }
        }
    }

    /// The place of a thing in a hand, for places that move with the actor.
    #[allow(clippy::too_many_arguments)]
    fn own(
        &self,
        scene: &Scene,
        at: &ModelInstance,
        place: Place,
        side: usize,
        chest: Quat,
        spot: Spot,
        grip: Grip,
    ) -> Vec3 {
        let scale = self.build.scale;
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let id = self.model.bone(at, "head");
        let Some(id) = id else { return spot.at };
        let head = scene.world_position(id);
        match place {
            Place::Chest if grip.is_both => {
                let front = 0.15 * scale + self.build.breast + grip.deep;
                head + spot.turn() * (chest * vec3(0.0, -0.33 * scale, front))
            }
            Place::Chest => head + spot.turn() * (chest * vec3(sign * 0.09, -0.3, 0.27) * scale),
            Place::Mouth => {
                let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
                let rest = self.model.rest_of("head").unwrap_or_default();
                let turn = turn * rest.inverse() * axes(&self.model).inverse();
                let mouth = self.build.eyes + vec3(0.0, -0.078, 0.045) * scale;
                let aside = if grip.is_both { 0.0 } else { sign * 0.012 };
                let deep = (grip.deep - 0.038).max(-0.02);
                head + turn * (mouth + vec3(aside, -0.03, 0.035) * scale + Vec3::Z * deep)
            }
        }
    }

    /// The palm of a hand in the world, where the things are that it holds.
    pub fn palm(&self, scene: &Scene, at: &ModelInstance, side: usize, grip: Grip) -> Vec3 {
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let name = format!("{}Hand", SIDES[side]);
        let Some(id) = self.model.bone(at, &name) else {
            return scene.world_position(at.root);
        };
        let turn = scene.world_matrix(id).to_scale_rotation_translation().1;
        let rest = self.model.rest_of(&name).unwrap_or_default();
        let turn = turn * rest.inverse() * axes(&self.model).inverse();
        scene.world_position(id) + turn * grip.offset(sign, self.build.scale)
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
        others: Option<&dyn World>,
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
            grip: Grip::default(),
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
            // On stretched legs the clothes lie higher.
            let (from, to, part) = self.posture(time);
            let is = |p: Posture| f32::from(u8::from(matches!(p, Posture::Floor(_))));
            let floor = is(from) + (is(to) - is(from)) * ease(part);
            let high = 0.075 + 0.045 * floor;
            let palm = a + way * 0.68 + up * high * self.build.scale;
            let palm = palm - spot.turn() * vec3(sign * 0.02 * self.build.scale, 0.0, 0.0);
            let flat = Quat::from_rotation_y(-sign * (FRAC_PI_2 + 0.35));
            let down = -(way.normalize_or_zero().y).asin();
            let hand = Quat::from_rotation_x(down) * flat;
            let back = vec3(sign * 0.08, 0.0, 0.0) * self.build.scale;
            (palm - spot.turn() * (hand * back), hand)
        };
        // Around the thigh, not through it
        let (from, to, _) = self.posture(time);
        let kneels = [from, to].iter().any(|p| matches!(p, Posture::Kneel(_)));
        // Someone may kneel beside.
        let way = if kneels {
            vec3(0.3 * sign, 0.0, 0.5)
        } else {
            vec3(sign, 0.0, 0.0)
        };
        let out = spot.turn() * way * lap * (1.0 - lap) * self.build.scale;
        let rest = (
            hangs.0.lerp(on_lap.0, lap) + out,
            hangs.1.slerp(on_lap.1, lap),
        );
        let [a, b] = [before, now].map(|r| {
            let what = (r.goal, r.grip);
            self.aim(scene, at, side, what, time, rest, chest, spot, others)
        });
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
        // Arms around someone go around, not through.
        let around = [(before.goal, 1.0 - part), (now.goal, part)];
        let around: f32 = (around.iter())
            .filter(|(g, _)| matches!(g, Goal::Back(_) | Goal::Blade(_) | Goal::Open))
            .map(|(_, w)| w)
            .sum();
        let elbow = vec3(
            sign * (0.3 + 0.3 * raised + 0.7 * around),
            -0.6 + 0.3 * around,
            -0.12,
        ) * self.build.scale;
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
        bed: Quat,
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
            let way = (spot.turn() * bed).inverse() * (target - from);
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
            // A mouth that laughs or is astonished cannot speak as well.
            let calm = 1.0 - 0.5 * self.speaks(time);
            face = face.with(name, weight * part * calm);
            if i > 1 {
                let (_, name, weight) = &self.moods[i - 2];
                face = face.with(name, weight * (1.0 - part));
            }
        }
        for (start, end) in &self.sleeps {
            let part = ease((time - start) / 0.9) * ease((end - time) / 0.6);
            if part > 0.0 {
                face = face.with("blink", part.max(blink(time, self.seed)));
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
pub(super) fn lower(a: f32, b: f32, round: f32) -> f32 {
    a.min(b) - round * (-(a - b).abs() / round).exp().ln_1p()
}

/// The outermost points of the left foot and of its toes up to `above` the ankle, from their joints.
fn shoe(
    model: &Model,
    scene: &Scene,
    at: &ModelInstance,
    flip: Quat,
    above: f32,
) -> [Vec<Vec3>; 2] {
    let bones = ["leftFoot", "leftToes"].map(|b| model.bone(at, b));
    let Some(ankle) = bones[0].map(|b| flip * scene.world_position(b)) else {
        return Default::default();
    };
    let which = |id: NodeId| bones.iter().position(|b| *b == Some(id));
    let mut all = [Vec::new(), Vec::new()];
    for id in scene.descendants(at.root) {
        let crate::Object::Mesh(mesh) = &scene[id].object else {
            continue;
        };
        if let (Some(skin), Some(weights)) = (&mesh.skin, &mesh.geometry.skin) {
            let Some(g) = scene.pose(id) else {
                continue;
            };
            for (p, (j, w)) in (g.positions.iter()).zip(weights.joints.iter().zip(&weights.weights))
            {
                let strong = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
                let joint = skin.joints.get(usize::from(j[strong]));
                if let Some(part) = joint.and_then(|j| which(*j)) {
                    all[part].push(flip * *p);
                }
            }
            continue;
        }
        // A shoe that hangs on the bone
        let mut top = Some(id);
        while let Some(node) = top.filter(|n| which(*n).is_none()) {
            top = scene[node].parent();
        }
        if let Some(part) = top.and_then(which) {
            let world = scene.world_matrix(id);
            let points = mesh.geometry.positions.iter();
            all[part].extend(points.map(|p| flip * world.transform_point3(*p)));
        }
    }
    let mut part = 0;
    all.map(|mut points| {
        let joint = bones[part].map_or(ankle, |b| flip * scene.world_position(b));
        part += 1;
        points.retain(|p| p.y < ankle.y + above);
        // It only turns around X.
        let mut far: Vec<Vec3> = Vec::new();
        for i in 0..24 {
            let (up, front) = (i as f32 / 24.0 * TAU).sin_cos();
            let way = vec3(0.0, up, front);
            let best = (points.iter()).max_by(|a, b| a.dot(way).total_cmp(&b.dot(way)));
            far.extend(best.map(|p| *p - joint).filter(|p| !far.contains(p)));
        }
        far
    })
}

/// How far the toes are bent up from a foot that stands on them, and not when it lies on its back.
fn bent_toes(pitch: f32, kneels: f32) -> f32 {
    pitch.clamp(0.0, 1.0) * (1.0 - ease((kneels - 0.5) * 2.0))
}

/// While someone sits down, the hands come to the lap at the end.
fn calm_hands(part: f32, from: Posture, to: Posture) -> f32 {
    if from == Posture::Stand && to != Posture::Stand {
        ease((part - 0.3) / 0.7)
    } else {
        1.0
    }
}

/// The bones of arms of machines, wings and tails that have no name of their own and do not swing.
fn limbs(model: &Model, scene: &Scene, at: &ModelInstance) -> Vec<(NodeId, NodeId, f32)> {
    let own = |id: NodeId| NodeId(id.0 - at.offset);
    let mut used: Vec<(NodeId, Vec<Vec3>)> = Vec::new();
    for id in scene.descendants(at.root) {
        let crate::Object::Mesh(mesh) = &scene[id].object else {
            continue;
        };
        let (Some(skin), Some(weights), Some(g)) =
            (&mesh.skin, &mesh.geometry.skin, scene.pose(id))
        else {
            continue;
        };
        let first = used.len();
        used.extend(skin.joints.iter().map(|j| (*j, Vec::new())));
        for (p, (j, w)) in (g.positions.iter()).zip(weights.joints.iter().zip(&weights.weights)) {
            let strong = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
            if let Some(list) = used.get_mut(first + usize::from(j[strong])) {
                list.1.push(*p);
            }
        }
    }
    let free = |id: NodeId| id != at.root && !model.is_named(own(id)) && !model.swings(own(id));
    // How far such bones go on, and whether they begin at the trunk
    let trunk = ["hips", "spine", "chest", "upperChest"].map(|b| model.bone(at, b));
    let mut all = Vec::new();
    for id in scene.descendants(at.root) {
        let mut top = id;
        let mut far = 0.0f32;
        let place = scene.world_position(id);
        while free(top) {
            far = far.max(place.distance(scene.world_position(top)));
            let Some(above) = scene[top].parent() else {
                break;
            };
            top = above;
        }
        if !free(id) || !trunk.contains(&Some(top)) {
            continue;
        }
        let ends = scene[id].children().iter().copied().filter(|c| free(*c));
        let length = |c: &NodeId| scene.world_position(*c).distance(place);
        let Some(end) = ends.max_by(|a, b| length(a).total_cmp(&length(b))) else {
            continue;
        };
        let reach = far + length(&end);
        if reach < 0.3 || length(&end) < 0.02 {
            continue;
        }
        let way = (scene.world_position(end) - place).normalize_or(Vec3::Y);
        let mut wide: Vec<f32> = (used.iter().filter(|u| u.0 == id).flat_map(|u| &u.1))
            .map(|p| (*p - place).reject_from_normalized(way).length())
            .collect();
        wide.sort_by(f32::total_cmp);
        let thick = wide.get(wide.len() * 4 / 5).copied().unwrap_or(0.02);
        all.push((own(id), own(end), thick.min(0.12)));
    }
    all
}

/// The angle at which the lowest place of a bag comes up to the bed, which is `low` below the hips. The
/// parts of the bag are so far above the hips and behind them.
fn leans(parts: &[(f32, f32)], low: f32) -> f32 {
    let one = |(high, deep): &(f32, f32)| {
        let far = high.hypot(*deep).max(1e-3);
        deep.atan2(*high) - (low / far).min(1.0).asin()
    };
    parts.iter().map(one).fold(0.0, f32::max).min(0.85)
}

/// The names of a mesh, of what is above it, and of its material.
pub(super) fn names(model: &Model, scene: &Scene, at: &ModelInstance, id: NodeId) -> String {
    let above = scene[id].parent().filter(|p| *p != at.root);
    let of = |id: NodeId| scene[id].name.as_deref();
    let material = (model.materials.iter()).find(|(own, _)| at.node(**own) == id);
    let material = material.map(|(_, name)| name.as_str());
    let all = [above.and_then(of), of(id), material];
    let known = all.into_iter().flatten().filter(|n| !n.is_empty());
    known.collect::<Vec<_>>().join(" ")
}

/// From the axes of an actor that looks to +Z to those of its file.
pub(super) fn axes(model: &Model) -> Quat {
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
            Self::Right | Self::Both => 1,
        }
    }

    pub(super) fn sides(self) -> std::ops::RangeInclusive<usize> {
        match self {
            Self::Left => 0..=0,
            Self::Right => 1..=1,
            Self::Both => 0..=1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_back_leans_on_its_bag() {
        assert_eq!(leans(&[], 0.1), 0.0);
        assert_eq!(leans(&[(0.3, 0.09)], 0.1), 0.0);
        for (high, deep) in [(0.35, 0.25), (0.2, 0.18), (0.5, 0.3)] {
            let angle = leans(&[(high, deep)], 0.1);
            assert!(angle > 0.1, "{angle}");
            // Turned by it, this place is on the bed.
            let y = high * angle.sin() - deep * angle.cos();
            assert!((y + 0.1).abs() < 1e-4, "{y}");
        }
    }
}
