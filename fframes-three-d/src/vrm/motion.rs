//! Motions for all characters, `VRMC_vrm_animation` in `.vrma` files.

use std::collections::{HashMap, HashSet};

use glam::{EulerRot, Quat, Vec2, Vec3};
use gltf::json::Value;

use super::{index, rotation};
use crate::animation::Keyframes;
use crate::{AnimationClip, Expression, Model, ModelError, ModelInstance, NodeId, Scene};

/// The nodes of a motion file that stand for expressions and for the eyes.
#[derive(Debug, Clone, Default)]
pub(super) struct Script {
    expressions: Vec<(String, NodeId)>,
    gaze: Option<NodeId>,
}

impl Script {
    pub fn load(value: &Value, ids: &HashMap<usize, NodeId>) -> Self {
        let node = |v: &Value| ids.get(&index(v, "node")?).copied();
        let all = value.get("expressions");
        let groups = ["preset", "custom"].map(|k| all.and_then(|a| a.get(k)?.as_object()));
        Self {
            expressions: (groups.into_iter().flatten().flatten())
                .filter_map(|(name, v)| Some((name.clone(), node(v)?)))
                .collect(),
            gaze: value.get("lookAt").and_then(node),
        }
    }
}

/// A walk, a bow or a dance from a `.vrma` file, for each VRM character of any size, see
/// [`Model::perform`]. A file can also move the face, see [`Motion::face`].
///
/// ```rust,ignore
/// let wave = Motion::from_vrma(include_bytes!("wave.vrma"))?;
///
/// // in render_frame
/// self.girl.perform(&mut scene, &girl, &self.wave, time, 1.0);
/// self.girl.express(&mut scene, &girl, &self.wave.face(time, 1.0));
/// ```
#[derive(Debug, Clone)]
pub struct Motion {
    pub name: String,
    /// The length in seconds.
    pub duration: f32,
    /// The bones that it was made with.
    skeleton: Model,
    clip: AnimationClip,
    /// The bones that it turns.
    turned: HashSet<NodeId>,
    moves_hips: bool,
}

impl Motion {
    /// Loads the first motion of a `.vrma` file.
    pub fn from_vrma(bytes: &[u8]) -> Result<Self, ModelError> {
        let first = Self::all_from_vrma(bytes)?.into_iter().next();
        first.ok_or(ModelError::NoMotion)
    }

    /// Loads all motions of a `.vrma` file. Most files have one.
    pub fn all_from_vrma(bytes: &[u8]) -> Result<Vec<Self>, ModelError> {
        let mut skeleton = Model::from_gltf(bytes)?;
        let clips = std::mem::take(&mut skeleton.animations);
        let character = skeleton.character.clone();
        let character = character.filter(|c| c.script.is_some());
        let character = character.ok_or(ModelError::NoMotion)?;
        let hips = character.bones.get("hips").copied();
        let motions = clips.into_iter().map(|clip| {
            let channels = || clip.channels.iter();
            let turns = |k: &Keyframes| matches!(k, Keyframes::Rotation(_));
            let moves = |k: &Keyframes| matches!(k, Keyframes::Translation(_));
            Self {
                name: clip.name.clone(),
                duration: clip.duration,
                turned: (channels().filter(|c| turns(&c.keyframes)))
                    .map(|c| c.node)
                    .collect(),
                moves_hips: channels().any(|c| Some(c.node) == hips && moves(&c.keyframes)),
                skeleton: skeleton.clone(),
                clip,
            }
        });
        Ok(motions.collect())
    }

    /// The skeleton at a time.
    fn at(&self, time: f32) -> Scene {
        let mut scene = self.skeleton.scene.clone();
        self.clip.apply(&mut scene, 0, time, 1.0);
        scene
    }

    /// The expressions and the eyes of the motion at `time`, for [`Model::express`]. It holds its
    /// last face. `weight` is how much of it there is, `0..1`. More can come on top, such as a
    /// speaking mouth.
    pub fn face(&self, time: f32, weight: f32) -> Expression {
        let mut look = Expression::new();
        let script = self.skeleton.character.as_deref();
        let Some(script) = script.and_then(|c| c.script.as_ref()) else {
            return look;
        };
        let scene = self.at(time);
        for (name, node) in &script.expressions {
            let much = scene[*node].position.x.clamp(0.0, 1.0);
            look = look.with(name, much * weight);
        }
        if let Some(node) = script.gaze.filter(|node| self.turned.contains(node)) {
            let (yaw, pitch, _) = scene[node].rotation.to_euler(EulerRot::YXZ);
            let angles = Vec2::new(yaw.to_degrees(), pitch.to_degrees());
            look.angles = Some(angles * weight);
        }
        look
    }
}

impl Model {
    /// Puts a VRM character into the pose that a motion has at `time` seconds. It holds its last
    /// pose, so give `time % motion.duration` to repeat a walk.
    ///
    /// `weight` blends it over the pose before: 1 replaces it. Let it go from 0 to 1 and back to
    /// fade a gesture in and out. Bones that the motion does not have keep their pose. The steps are
    /// as long as the legs of the character allow. A motion moves the hips, and not the root of the
    /// instance.
    pub fn perform(
        &self,
        scene: &mut Scene,
        instance: &ModelInstance,
        motion: &Motion,
        time: f32,
        weight: f32,
    ) {
        let actor = motion.skeleton.character.as_deref();
        let (Some(character), Some(actor)) = (self.character.as_deref(), actor) else {
            return;
        };
        let skeleton = motion.at(time);
        let worlds = skeleton.world_matrices();
        let axes = character.axes();
        let mut bones: Vec<(NodeId, NodeId)> = (actor.bones.iter())
            .filter_map(|(name, from)| Some((*from, *character.bones.get(name)?)))
            .collect();
        // Each bone after those above it.
        let depth = |id: NodeId| {
            std::iter::successors(self.scene[id].parent(), |p| self.scene[*p].parent())
        };
        bones.sort_by_key(|(_, to)| (depth(*to).count(), to.index()));
        let shared: HashSet<NodeId> = bones.iter().map(|(from, _)| *from).collect();

        // The new rotations of the bones from their parents.
        let mut turns: HashMap<NodeId, Quat> = HashMap::new();
        for (from, to) in bones {
            // A bone that this character does not have turns those below it.
            let own = std::iter::successors(Some(from), |n| {
                skeleton[*n].parent().filter(|p| !shared.contains(p))
            });
            if !own.into_iter().any(|n| motion.turned.contains(&n)) {
                continue;
            }
            let turn = rotation(&worlds[from.index()]) * actor.rest(from).inverse();
            let world = axes * turn * axes.inverse() * character.rest(to);
            let mut above = Quat::IDENTITY;
            for node in depth(to) {
                let own = turns.get(&node).copied();
                above = own.unwrap_or(self.scene[node].rotation) * above;
            }
            turns.insert(to, (above.inverse() * world).normalize());
        }
        for (id, turn) in turns {
            let node = &mut scene[instance.node(id)];
            node.rotation = node.rotation.slerp(turn, weight).normalize();
        }

        let hips = (actor.bones.get("hips")).zip(character.bones.get("hips"));
        if let Some((from, to)) = hips.filter(|_| motion.moves_hips) {
            let [was, own] = [&actor.rest[from.index()], &character.rest[to.index()]]
                .map(|m| m.w_axis.truncate());
            // The legs are as long as the hips are high.
            let size = if was.y > 1e-3 && own.y > 1e-3 {
                own.y / was.y
            } else {
                1.0
            };
            let way: Vec3 = worlds[from.index()].w_axis.truncate() - was;
            let place = own + axes * way * size;
            let above = self.scene[*to].parent();
            let place = above.map_or(place, |p| {
                character.rest[p.index()].inverse().transform_point3(place)
            });
            let node = &mut scene[instance.node(*to)];
            node.position = node.position.lerp(place, weight);
        }
    }
}
