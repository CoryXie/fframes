//! Exercises on a bar.

use std::f32::consts::TAU;

use glam::{Quat, Vec3, vec3};

use super::{Hold, Pose, Script, Stunt};
use crate::play::gait::{Spot, ease, yaw_of};
use crate::play::whole::{axes, flat, sign};
use crate::play::{Play, Role};
use crate::{Geometry, Material, Node, NodeId, Scene};

/// A bar on two posts, see [`Play::exercise`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bar {
    middle: Vec3,
    along: Vec3,
    half: f32,
}

/// What someone does on a [`Bar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exercise {
    /// Hangs and pulls the chin over the bar so many times. For a bar 1.25 to 1.35 times as high as someone.
    PullUps(usize),
    /// Hangs and swings to the front and back so many times, higher each time. For the same bar.
    Swings(usize),
    /// Swings higher and higher, and goes so many times all around the bar with a straight body, feet
    /// first. For a bar 1.35 to 1.5 times as high as someone.
    Giants(usize),
    /// Once around a bar at the height of the belly, feet first and backward, up onto straight arms and
    /// down again. For a bar 0.55 to 0.65 times as high as someone.
    BackHipCircle,
}

impl Bar {
    /// A bar over a place on the ground, so high and so long. People look across it, at right angles to
    /// `along`.
    pub fn new(ground: Vec3, along: Vec3, high: f32, long: f32) -> Self {
        Self {
            middle: ground + Vec3::Y * high,
            along: along.with_y(0.0).normalize_or(Vec3::X),
            half: 0.5 * long.max(1.0),
        }
    }

    /// Adds the bar and its posts to a set.
    pub fn add_to(&self, set: &mut Scene, ground: f32, material: &Material) -> NodeId {
        let group = set.add(Node::group().named("bar"));
        let mut rod = |a: Vec3, b: Vec3, thick: f32| {
            let g = Geometry::cylinder(thick, thick, a.distance(b), 20);
            let mut node = Node::mesh(g, material.clone()).with_position((a + b) * 0.5);
            node.rotation = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize_or(Vec3::Y));
            set.add_to(group, node.named("rod"));
        };
        let ends = [-1.0, 1.0].map(|x| self.middle + self.along * self.half * x);
        rod(ends[0], ends[1], 0.014);
        for end in ends {
            rod(end.with_y(ground), end + Vec3::Y * 0.03, 0.03);
        }
        group
    }
}

/// How hands hold a bar.
#[derive(Debug, Clone, Copy)]
pub(super) struct Grasp {
    /// The bar from the start, and how far each hand is from its middle
    pub at: Vec3,
    pub wide: f32,
    /// The hands come from above, and not from below.
    pub is_low: bool,
    /// Each hand has a ring, which goes to the side with it.
    pub is_ring: bool,
}

impl Grasp {
    /// The wrist and the turn of a hand. `hips` is the turn of the body, and the arm goes from one place
    /// to another one.
    pub fn hand(
        &self,
        side: usize,
        hips: Quat,
        (from, to): (Vec3, Vec3),
        scale: f32,
    ) -> (Vec3, Quat) {
        let arm = arm_way(from, to);
        if self.is_ring {
            let x = sign(side);
            let out = (Vec3::X * x + Vec3::Y * 0.3).reject_from_normalized(arm);
            let turn = axes(arm * x, out.normalize_or(Vec3::Y));
            // The straps give way to the side of the body when it swings.
            let gives = Vec3::NEG_Z * arm.z * arm.y.max(0.0) * 0.16 * scale;
            let at = self.at.with_x(to.x) + gives;
            return (at - arm.with_x(0.0) * 0.08 * scale, turn);
        }
        let on = self.at + Vec3::X * sign(side) * self.wide;
        if self.is_low {
            let turn = hips * Quat::from_rotation_x(0.5) * flat(side);
            (on + hips * vec3(0.0, 0.06, -0.03) * scale, turn)
        } else {
            let pitch = (-arm.y).atan2(arm.z);
            (
                on - arm * 0.08 * scale,
                Quat::from_rotation_x(pitch) * flat(side),
            )
        }
    }
}

impl Stunt {
    fn on_bar(exercise: Exercise, spot: Spot, grasp: Grasp) -> Self {
        let hold = Self::hold;
        let mut s = Script::new();
        let mut stunt = Self::empty(spot);
        stunt.grasp = Some(grasp);
        // The way up to a higher bar takes longer.
        let more = if matches!(exercise, Exercise::Giants(_)) {
            0.16
        } else {
            0.0
        };
        let high = |s: &mut Script| {
            s.at(0.4, |p| {
                (p.angle, p.leg, p.raise) = (0.12, [0.86; 2], [1.2; 2]);
                p.legs(0.12, 0.12);
                p.look = -0.35;
            })
            .at(0.62, |p| {
                (p.angle, p.leg, p.raise) = (0.0, [0.995; 2], [2.95; 2]);
                (p.open, p.arm) = ([0.05; 2], [0.985; 2]);
                p.flex = [0.0; 2];
            })
            .at(1.05 + more, |p| {
                (p.raise, p.flex, p.look) = ([3.06; 2], [0.04; 2], -0.1);
            });
        };
        // Where the body is upright at the end
        let mut turn = 0.0;
        let last = match exercise {
            Exercise::PullUps(count) => {
                high(&mut s);
                let mut t = 1.05;
                for _ in 0..count.max(1) {
                    s.at(t + 0.85, |p| {
                        (p.raise, p.arm) = ([2.2; 2], [0.36; 2]);
                        (p.flex, p.leg, p.angle) = ([0.3; 2], [0.94; 2], -0.14);
                        p.look = -0.15;
                    })
                    .at(t + 1.05, |_| ())
                    .at(t + 1.95, |p| {
                        (p.raise, p.arm) = ([3.06; 2], [0.985; 2]);
                        (p.flex, p.leg, p.angle) = ([0.04; 2], [0.99; 2], 0.0);
                        p.look = -0.1;
                    });
                    t += 2.1;
                    s.at(t, |_| ());
                }
                t
            }
            Exercise::Swings(count) => {
                high(&mut s);
                let count = count.max(1);
                let mut t = 1.05;
                for i in 0..count * 2 {
                    let far = 0.3 + 0.55 * (i as f32 / 3.0).min(1.0);
                    // With the feet to the front at first
                    let way = if i % 2 == 0 { -1.0 } else { 1.0 };
                    t += if i == 0 { 0.6 } else { 0.92 };
                    s.at(t, |p| {
                        p.angle = way * far;
                        p.flex = [if way < 0.0 { 0.45 * far } else { -0.3 * far }; 2];
                        p.curl = if way < 0.0 { 0.12 } else { -0.1 };
                    });
                }
                for far in [-0.3, 0.12, 0.0] {
                    t += 0.85;
                    s.at(t, |p| {
                        (p.angle, p.curl, p.flex) = (far, 0.0, [0.04 - 0.4 * far; 2]);
                    });
                }
                t
            }
            Exercise::Giants(count) => {
                high(&mut s);
                let mut t = 1.05 + more;
                // Long swings take more time.
                let swings = [(-0.7, 0.72), (1.15, 1.0), (-1.6, 1.12), (2.1, 1.35)];
                for (far, long) in swings {
                    t += long;
                    s.at(t, |p| {
                        p.angle = far;
                        let size = far.abs().min(1.2);
                        p.flex = [if far < 0.0 { 0.35 } else { -0.22 } * size; 2];
                        p.curl = if far < 0.0 { 0.12 } else { -0.1 };
                    });
                }
                // Around: slow over the bar, and as fast below it as a body falls
                let end = -TAU * count.max(1) as f32;
                let mut angle = 2.1f32;
                while angle > end - 1.5 {
                    let step = 0.35f32.min(angle - (end - 1.5) + 1e-3);
                    // From the lowest place
                    let low = (angle - 0.5 * step).cos();
                    let last = ease((end + 1.2 - angle) / 2.0);
                    let speed = (3.2 + 13.5 * (1.0 + low)).sqrt();
                    let start = ease((2.35 - angle) / 0.9);
                    t += step / (speed * start.max(0.35)).max(0.8) * (1.0 + 0.6 * last);
                    angle -= step;
                    s.at(t, |p| {
                        p.angle = angle;
                        // Bent a bit when it goes up, and long when it falls
                        let up = (-angle.sin()).max(0.0) * -angle.cos().min(0.0);
                        let after = (-angle).sin().max(0.0) * angle.cos().max(0.0);
                        p.flex = [0.03 + 0.5 * after + 0.15 * up; 2];
                        p.curl = 0.12 * after;
                    });
                }
                for (far, long) in [
                    (1.0, 1.15),
                    (-0.6, 1.0),
                    (0.28, 0.9),
                    (-0.08, 0.85),
                    (0.0, 0.5),
                ] {
                    t += long;
                    s.at(t, |p| {
                        (p.angle, p.curl) = (end + far, 0.0);
                        p.flex = [if far < 0.0 { -0.4 * far } else { -0.15 * far } + 0.03; 2];
                    });
                }
                turn = end;
                t
            }
            Exercise::BackHipCircle => {
                s.at(0.45, |p| {
                    (p.raise, p.arm, p.open) = ([1.0; 2], [0.72; 2], [0.05; 2]);
                    p.look = 0.15;
                })
                .at(0.95, |p| {
                    // One leg back to take a swing
                    (p.angle, p.curl) = (0.1, 0.1);
                    p.legs(0.12, -0.6);
                    p.leg = [0.95, 0.98];
                    (p.raise, p.arm) = ([1.1; 2], [0.72; 2]);
                })
                .at(1.3, |p| {
                    p.angle = -0.5;
                    p.legs(-0.1, 0.95);
                    p.leg = [0.97, 0.97];
                    (p.raise, p.arm, p.look) = ([0.95; 2], [0.72; 2], 0.45);
                })
                .at(1.62, |p| {
                    (p.angle, p.curl) = (-1.6, 0.35);
                    (p.flex, p.leg) = ([0.95, 1.35], [0.95, 0.97]);
                    (p.raise, p.arm) = ([0.55; 2], [0.8; 2]);
                })
                .at(1.95, |p| {
                    p.angle = -2.9;
                    (p.flex, p.leg) = ([1.45; 2], [0.97; 2]);
                    (p.raise, p.arm) = ([0.42; 2], [0.86; 2]);
                })
                .at(2.35, |p| {
                    p.angle = -4.5;
                    p.flex = [1.25; 2];
                })
                .at(2.8, |p| {
                    (p.angle, p.curl, p.look) = (-TAU + 0.35, 0.1, 0.0);
                    p.flex = [0.2; 2];
                    (p.raise, p.arm) = ([0.35; 2], [0.94; 2]);
                })
                .at(3.15, |p| {
                    (p.angle, p.curl, p.look) = (-TAU + 0.12, -0.08, -0.05);
                    (p.flex, p.leg) = ([-0.12; 2], [0.99; 2]);
                })
                .at(3.85, |_| ())
                .at(4.1, |p| {
                    (p.angle, p.curl) = (-TAU + 0.4, 0.2);
                    p.flex = [0.45; 2];
                })
                .at(4.35, |p| {
                    p.angle = -TAU + 0.55;
                    p.flex = [0.12; 2];
                    (p.raise, p.arm) = ([0.95; 2], [0.9; 2]);
                })
                .at(4.62, |p| {
                    (p.angle, p.curl) = (-TAU + 0.3, 0.1);
                    (p.flex, p.leg) = ([0.45; 2], [0.84; 2]);
                    (p.raise, p.arm) = ([1.2; 2], [0.8; 2]);
                })
                .at(5.4, |p| {
                    *p = Pose {
                        angle: -TAU,
                        ..Pose::STAND
                    }
                });
                stunt.holds = vec![
                    hold(0, 0.0, 1.38),
                    hold(1, 0.0, 1.0),
                    hold(2, 0.45, 4.7),
                    hold(3, 0.45, 4.7),
                    hold(0, 4.42, 19.0),
                    hold(1, 4.42, 19.0),
                ];
                stunt.belly = Some((1.6, 4.0));
                stunt.keys = s.0;
                return stunt;
            }
        };
        s.at(last + 0.35, |p| {
            (p.flex, p.leg, p.raise) = ([0.12; 2], [0.96; 2], [2.6; 2]);
            p.arm = [0.95; 2];
        })
        .at(last + 0.58, |p| {
            (p.angle, p.leg, p.raise) = (turn + 0.25, [0.78; 2], [1.3; 2]);
            p.flex = [0.55; 2];
        })
        .at(last + 1.2, |p| {
            *p = Pose {
                angle: turn,
                ..Pose::STAND
            }
        });
        stunt.holds = vec![
            hold(0, 0.0, 0.66),
            hold(1, 0.0, 0.66),
            hold(2, 0.8 + more, last + 0.12),
            hold(3, 0.8 + more, last + 0.12),
            hold(0, last + 0.4, last + 19.0),
            hold(1, last + 0.4, last + 19.0),
        ];
        stunt.keys = s.0;
        stunt
    }

    /// Where the hips are when the belly is at the bar.
    pub(super) fn at_bar(&self, hips: Quat, breast: f32, scale: f32) -> Option<Vec3> {
        let grasp = self.grasp?;
        Some(grasp.at - hips * vec3(0.0, -0.01 * scale, breast.min(0.13 * scale) + 0.03))
    }

    pub(super) fn holds_bar(&self, h: &Hold) -> Option<Grasp> {
        self.grasp.filter(|_| h.limb > 1)
    }
}

/// Where the arm of a pose points to, as [`Stunt::parts`] has it.
fn arm_way(from: Vec3, to: Vec3) -> Vec3 {
    (to - from).normalize_or(Vec3::Y)
}

impl Play {
    /// Goes to a bar and does an exercise on it. Returns when both feet stand below it again. Hands take
    /// hold of the bar where it is, so its height has to fit, see [`Exercise`].
    pub fn exercise(&mut self, role: Role, time: f32, bar: &Bar, exercise: Exercise) -> f32 {
        let time = self.stand(role, time);
        let start = self.mark(role);
        let (scale, wide, reach) = {
            let a = &self.actors[role.0];
            let l = &a.build.legs;
            let reach = l.hips + a.build.shoulder.y + a.build.arm + 0.08 * a.scale();
            (
                a.scale(),
                a.build.shoulder.x.abs() + 0.05 * a.scale(),
                reach,
            )
        };
        let is_low = exercise == Exercise::BackHipCircle;
        let across = Vec3::Y.cross(bar.along);
        let front = if is_low {
            // From the side on which someone is
            across * (bar.middle - start.at).dot(across).signum()
        } else {
            across * start.front().dot(across).signum()
        };
        let back = if is_low { 0.24 } else { 0.04 } * scale;
        let below = bar.middle - front * back;
        let floor = self.ground.between(below, f32::MIN, below.y - 0.2);
        let below = below.with_y(floor.unwrap_or(start.at.y));
        let time = if (start.at - below).with_y(0.0).length() > 0.03 {
            self.goes(role, time, &[below], 1.0)
        } else {
            time
        };
        let time = self.actor(role).way.turn(time, yaw_of(front));
        let spot = self.mark(role);
        let high = bar.middle.y - spot.at.y;
        let high = if is_low {
            high
        } else {
            // Nobody jumps higher than 45 cm, or hangs with the feet on the ground.
            high.clamp(reach + 0.06 * scale, reach + 0.45 * scale)
        };
        let grasp = Grasp {
            at: vec3(0.0, high, back),
            wide: wide + if is_low { 0.07 * scale } else { 0.0 },
            is_low,
            is_ring: false,
        };
        let stunt = Stunt::on_bar(exercise, spot, grasp);
        self.perform_stunt(role, time, stunt)
    }
}
