//! Gymnastic rings.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec3, vec3};

use super::bar::Grasp;
use super::{Hold, Pose, Script, Stunt};
use crate::play::gait::{Spot, ease, yaw_of};
use crate::play::whole::sign;
use crate::play::{Play, Role};
use crate::{Geometry, Material, ModelInstance, Node, NodeId, Scene};

/// Two rings on straps, see [`Play::on_rings`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rings {
    /// Between both, where the straps are fixed
    top: Vec3,
    along: Vec3,
    long: f32,
}

/// What someone does on [`Rings`], in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RingMove {
    /// On straight arms, with the hands beside the hips.
    Support(f32),
    /// The same with the legs straight to the front.
    LSit(f32),
    /// With the arms straight to the sides.
    Cross(f32),
    /// Down, and so many swings to the front and the back in the hang, higher each time. What holds itself
    /// above the rings after that pulls up again.
    Swings(usize),
    /// From the swings all around so many times, feet first, with straight arms. The beam over the rings has to
    /// be 1.3 times as high above them as someone is tall, as for a [`RingMove::Handstand`].
    Giants(usize),
    /// Upside down above the rings on straight arms.
    Handstand(f32),
}

const RADIUS: f32 = 0.09;
const TUBE: f32 = 0.014;

impl Rings {
    /// Rings over a place on the ground, whose lower ends are at a height: 1.25 to 1.5 times that of someone.
    /// `along` goes from one ring to the other, and `top` is the height of the beam from which they hang.
    pub fn new(ground: Vec3, along: Vec3, high: f32, top: f32) -> Self {
        Self {
            top: ground + Vec3::Y * top,
            along: along.with_y(0.0).normalize_or(Vec3::X),
            long: (top - high).max(0.4),
        }
    }

    /// Adds the rings with their straps and a frame of 2.8 m to a set that has its ground at a height. Do it
    /// before [`Play::new`].
    pub fn add_to(&self, set: &mut Scene, ground: f32, material: &Material) -> NodeId {
        let strap = Material::standard(0x3a3f4a);
        let mut group = Node::group().with_position(self.top).named("rings");
        group.rotation = Quat::from_rotation_arc(Vec3::X, self.along);
        let group = set.add(group);
        let steel = Material::standard(0x8a93a3);
        let tall = self.top.y - ground;
        let g = Geometry::cuboid(2.86, 0.06, 0.06);
        let beam = Node::mesh(g, steel.clone()).at(0.0, 0.03, 0.0);
        let mut frame = vec![beam];
        for x in [-1.4, 1.4] {
            let g = Geometry::cuboid(0.06, tall, 0.06);
            frame.push(Node::mesh(g, steel.clone()).at(x, -0.5 * tall, 0.0));
            let g = Geometry::cuboid(0.08, 0.04, 1.0);
            frame.push(Node::mesh(g, steel.clone()).at(x, 0.02 - tall, 0.0));
        }
        for side in 0..2 {
            let g = Geometry::cylinder(0.008, 0.008, 1.0, 10);
            set.add_to(group, Node::mesh(g, strap.clone()).named("strap"));
            let g = Geometry::torus(RADIUS, TUBE, 12, 40);
            set.add_to(group, Node::mesh(g, material.clone()).named("ring"));
            place(set, group, side, self.still(side));
        }
        for node in frame {
            set.add_to(group, node.named("frame"));
        }
        group
    }

    /// The lower end of a ring that nobody holds, in the space of the group.
    fn still(&self, side: usize) -> Vec3 {
        vec3(sign(side) * 0.25, -self.long, 0.0)
    }
}

/// Puts a ring where its lower end is, with its strap.
fn place(scene: &mut Scene, group: NodeId, side: usize, low: Vec3) {
    let parts = scene[group].children();
    let (strap, ring) = (parts[2 * side], parts[2 * side + 1]);
    let from = Vec3::X * sign(side) * 0.25;
    let way = (low - from).normalize_or(Vec3::NEG_Y);
    let middle = low - way * RADIUS;
    let end = middle - way * RADIUS;
    let turn = Quat::from_rotation_arc(Vec3::NEG_Y, way);
    let node = &mut scene[strap];
    node.position = (from + end) * 0.5;
    node.rotation = turn;
    node.scale = vec3(1.0, from.distance(end), 1.0);
    let node = &mut scene[ring];
    node.position = middle;
    node.rotation = turn * Quat::from_rotation_y(FRAC_PI_2);
}

/// Rings in the hands of someone.
#[derive(Debug, Clone)]
pub(in crate::play) struct Hung {
    rings: Rings,
    group: NodeId,
    role: Role,
    /// When the hands take them and let them go
    times: (f32, f32),
}

impl Hung {
    /// Brings the rings to the hands. `at` has all actors.
    pub fn follow(&self, scene: &mut Scene, play: &Play, at: &[ModelInstance], time: f32) {
        // They swing a bit when they are free again.
        let after = time - self.times.1;
        let part = if after > 0.0 {
            (-3.0 * after).exp() * (after * 5.5).cos()
        } else {
            ease((time - self.times.0) / 0.12 + 1.0)
        };
        if part.abs() < 1e-3 {
            return;
        }
        let back = scene.world_matrix(self.group).inverse();
        let actor = &play.actors[self.role.0];
        let hold = if after > 0.0 { 0.0 } else { 1.0 };
        for side in 0..2 {
            let still = self.rings.still(side);
            let low = if hold > 0.0 {
                back.transform_point3(actor.fist(scene, &at[self.role.0], side))
            } else {
                still + vec3(0.0, 0.0, 0.14)
            };
            // The left hand of someone who looks the other way is at the other ring.
            let own = if hold > 0.0 {
                usize::from(low.x < 0.0)
            } else {
                side
            };
            let still = self.rings.still(own);
            place(scene, self.group, own, still.lerp(low, part));
        }
    }
}

impl Stunt {
    /// Up onto straight arms: a pull, the breast over the hands, and a push.
    fn pulls_up(s: &mut Script, t: &mut f32) {
        s.at(*t + 0.75, |p| {
            (p.raise, p.arm, p.angle) = ([2.15; 2], [0.42; 2], -0.12);
            (p.flex, p.leg, p.open) = ([0.35; 2], [0.96; 2], [0.5; 2]);
        })
        .at(*t + 1.15, |p| {
            (p.raise, p.arm, p.angle) = ([1.2; 2], [0.42; 2], 0.42);
            (p.flex, p.look) = ([0.6; 2], 0.0);
        })
        .at(*t + 1.5, |p| {
            (p.raise, p.arm, p.angle) = ([0.5; 2], [0.44; 2], 0.36);
            p.flex = [0.45; 2];
        })
        .at(*t + 2.15, |p| {
            (p.raise, p.arm, p.angle) = ([0.12; 2], [0.985; 2], 0.03);
            (p.open, p.flex, p.leg) = ([0.25; 2], [0.06; 2], [0.995; 2]);
        });
        *t += 2.15;
    }

    /// The same way down into the hang.
    fn comes_down(s: &mut Script, t: &mut f32) {
        s.at(*t + 0.6, |p| {
            (p.raise, p.arm, p.angle) = ([0.6; 2], [0.46; 2], 0.34);
            (p.flex, p.open) = ([0.4; 2], [0.5; 2]);
        })
        .at(*t + 0.95, |p| {
            (p.raise, p.arm, p.angle) = ([1.3; 2], [0.42; 2], 0.3);
        })
        .at(*t + 1.3, |p| {
            (p.raise, p.arm, p.angle) = ([2.1; 2], [0.45; 2], -0.05);
        })
        .at(*t + 2.0, |p| {
            (p.raise, p.arm, p.angle) = ([3.06; 2], [0.985; 2], 0.0);
            (p.flex, p.open) = ([0.04; 2], [0.05; 2]);
        });
        *t += 2.0;
    }

    fn swings(s: &mut Script, t: &mut f32, count: usize) {
        for i in 0..count.max(1) * 2 {
            let far = 0.35 + 0.75 * (i as f32 / 4.0).min(1.0);
            // With the feet to the front at first
            let way = if i % 2 == 0 { -1.0 } else { 1.0 };
            *t += if i == 0 { 0.65 } else { 0.95 + 0.1 * far };
            s.at(*t, |p| {
                p.angle = way * far;
                p.flex = [if way < 0.0 { 0.45 * far } else { -0.3 * far }; 2];
                p.curl = if way < 0.0 { 0.12 } else { -0.1 };
            });
        }
        for far in [-0.35, 0.12, 0.0] {
            *t += 0.9;
            s.at(*t, |p| {
                (p.angle, p.curl, p.flex) = (far, 0.0, [0.04 - 0.4 * far; 2]);
            });
        }
    }

    fn on_rings(moves: &[RingMove], spot: Spot, grasp: Grasp) -> Self {
        let mut s = Script::new();
        let mut stunt = Self::empty(spot);
        stunt.grasp = Some(grasp);
        s.at(0.4, |p| {
            (p.angle, p.leg, p.raise) = (0.12, [0.82; 2], [1.2; 2]);
            p.legs(0.12, 0.12);
            p.look = -0.35;
        })
        .at(0.66, |p| {
            (p.angle, p.leg, p.raise) = (0.0, [0.995; 2], [2.95; 2]);
            (p.open, p.arm) = ([0.05; 2], [0.985; 2]);
            p.flex = [0.0; 2];
        })
        .at(1.25, |p| {
            (p.raise, p.flex, p.look) = ([3.06; 2], [0.04; 2], -0.1);
        });
        let mut t = 1.25;
        let mut is_up = false;
        for m in moves {
            // Nobody is quite still on rings.
            let stay = |s: &mut Script, t: &mut f32, seconds: f32| {
                let count = (seconds.max(0.3) / 0.45).ceil() as usize;
                for i in 0..count {
                    *t += seconds.max(0.3) / count as f32;
                    let by = [0.02, -0.015][i % 2];
                    s.at(*t, |p| p.angle = 0.03 + by);
                }
            };
            let hangs = matches!(m, RingMove::Swings(_) | RingMove::Giants(_));
            if hangs == is_up {
                if hangs {
                    Self::comes_down(&mut s, &mut t);
                } else {
                    Self::pulls_up(&mut s, &mut t);
                }
                is_up = !hangs;
            }
            match *m {
                RingMove::Swings(count) => Self::swings(&mut s, &mut t, count),
                RingMove::Giants(count) => {
                    let end = s.giants(&mut t, count);
                    s.1 += end;
                }
                RingMove::Handstand(seconds) => {
                    // The hips go up first, with small legs.
                    let ups = [
                        (0.7, 0.55, 0.62, 0.66, 1.5, 0.55),
                        (1.4, 1.35, 1.5, 0.62, 2.0, 0.45),
                        (2.1, 2.35, 2.5, 0.72, 1.7, 0.5),
                        (2.8, 2.95, 3.0, 0.88, 0.75, 0.85),
                        (3.4, PI, 3.08, 0.985, 0.0, 0.997),
                    ];
                    let pose = |p: &mut Pose, k: (f32, f32, f32, f32, f32, f32)| {
                        (p.angle, p.raise, p.arm) = (k.1, [k.2; 2], [k.3; 2]);
                        (p.flex, p.leg) = ([k.4; 2], [k.5; 2]);
                        p.look = -0.4 * ease(k.1 - 1.0);
                        // Around the knees
                        p.open = [0.1 + 0.4 * (1.0 - ease(k.1 - 1.9)); 2];
                    };
                    for k in ups {
                        s.at(t + k.0, |p| pose(p, k));
                    }
                    t += 3.4;
                    let count = (seconds.max(0.3) / 0.6).ceil() as usize;
                    for i in 0..count {
                        t += seconds.max(0.3) / count as f32;
                        let by = [0.02, -0.02][i % 2];
                        s.at(t, |p| (p.angle, p.flex) = (PI + by, [1.5 * by; 2]));
                    }
                    for k in ups.iter().rev().skip(1) {
                        s.at(t + 3.4 - k.0, |p| pose(p, *k));
                    }
                    t += 3.4;
                    s.at(t, |p| {
                        (p.raise, p.arm, p.angle) = ([0.12; 2], [0.985; 2], 0.03);
                        (p.open, p.flex, p.leg) = ([0.3; 2], [0.06; 2], [0.995; 2]);
                        p.look = 0.0;
                    });
                }
                RingMove::Support(seconds) => stay(&mut s, &mut t, seconds),
                RingMove::LSit(seconds) => {
                    t += 0.7;
                    s.at(t, |p| (p.flex, p.angle) = ([1.5; 2], 0.03));
                    stay(&mut s, &mut t, seconds);
                    t += 0.7;
                    s.at(t, |p| p.flex = [0.06; 2]);
                }
                RingMove::Cross(seconds) => {
                    t += 1.1;
                    s.at(t, |p| {
                        (p.open, p.raise, p.look) = ([1.5; 2], [0.05; 2], 0.0);
                        (p.arm, p.flex) = ([0.99; 2], [0.02; 2]);
                    });
                    stay(&mut s, &mut t, seconds);
                    t += 1.1;
                    s.at(t, |p| {
                        (p.open, p.raise) = ([0.25; 2], [0.12; 2]);
                        p.arm = [0.985; 2];
                    });
                }
            }
        }
        if is_up {
            Self::comes_down(&mut s, &mut t);
        }
        let last = t + 0.3;
        s.at(last, |_| ())
            .at(last + 0.35, |p| {
                (p.flex, p.leg, p.raise) = ([0.12; 2], [0.96; 2], [2.6; 2]);
                p.arm = [0.95; 2];
            })
            .at(last + 0.58, |p| {
                (p.angle, p.leg, p.raise) = (0.25, [0.78; 2], [1.3; 2]);
                p.flex = [0.55; 2];
            })
            .at(last + 1.2, |p| *p = Pose::STAND);
        let hold = |limb: usize, from: f32, to: f32| -> Hold { Self::hold(limb, from, to) };
        stunt.holds = vec![
            hold(0, 0.0, 0.68),
            hold(1, 0.0, 0.68),
            hold(2, 0.94, last + 0.12),
            hold(3, 0.94, last + 0.12),
            hold(0, last + 0.4, last + 19.0),
            hold(1, last + 0.4, last + 19.0),
        ];
        stunt.keys = s.0;
        stunt
    }
}

impl Play {
    /// Goes below the rings, jumps up, and pushes up onto straight arms. Then it does these moves one after
    /// the other, and comes down again.
    pub fn on_rings(&mut self, role: Role, time: f32, rings: &Rings, moves: &[RingMove]) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role);
        let (scale, wide, reach) = {
            let a = &self.actors[role.0];
            let l = &a.build.legs;
            let reach = l.hips + a.build.shoulder.y + a.build.arm + 0.08 * a.scale();
            (a.scale(), a.build.shoulder.x.abs(), reach)
        };
        let across = Vec3::Y.cross(rings.along);
        let front = across * start.front().dot(across).signum();
        let below = rings.top - front * 0.02 * scale;
        let floor = self.ground.between(below, f32::MIN, below.y - 0.5);
        let below = below.with_y(floor.unwrap_or(start.at.y));
        let time = if (start.at - below).with_y(0.0).length() > 0.03 {
            self.goes(role, time, &[below], 1.0)
        } else {
            time
        };
        let time = self.actor(role).way.turn(time, yaw_of(front));
        let spot = self.mark(role);
        let high = rings.top.y - rings.long - spot.at.y;
        let grasp = Grasp {
            at: vec3(
                0.0,
                high.clamp(reach + 0.06 * scale, reach + 0.45 * scale),
                0.02 * scale,
            ),
            wide,
            is_low: false,
            is_ring: true,
        };
        let stunt = Stunt::on_rings(moves, spot, grasp);
        let hands: Vec<(f32, f32)> = (stunt.holds.iter().filter(|h| h.limb > 1))
            .map(|h| (h.from, h.to))
            .collect();
        let end = self.perform_stunt(role, time, stunt);
        let pace = scale.sqrt();
        let is_it = |id: &NodeId| {
            let node = &self.set[*id];
            node.name.as_deref() == Some("rings") && node.position.distance(rings.top) < 1e-3
        };
        let group = self.set.nodes().map(|(id, _)| id).find(is_it);
        if let (Some(group), Some((from, to))) = (group, hands.first()) {
            self.hung.push(Hung {
                rings: *rings,
                group,
                role,
                times: (time + from * pace, time + to * pace),
            });
        }
        end
    }
}
