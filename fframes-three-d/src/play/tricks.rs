//! Acrobatics: rolls, cartwheels, handstands and somersaults.
//!
//! A trick is a list of poses with angles for all limbs, and of times in which hands and feet are on the
//! ground. The way of the hips comes from these: they are where the limbs that hold can hold them, in the
//! air they fall, and on the back they roll.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use glam::{Quat, Vec3, vec3};

use super::actor::{Actor, Build};
use super::gait::{Spot, ease};
use super::whole::{Bout, Frame, Kind, Limb, flat, sign};
use super::{Hand, Play, Role};

mod bar;
mod beam;
mod lift;
mod pair;
mod pyramid;
mod rings;
mod tower;

use bar::Grasp;
pub use bar::{Bar, Exercise};
pub use beam::{Beam, BeamMove};
pub(super) use beam::{around, stagger, to_line};
pub use lift::Lift;
pub(super) use lift::Lifted;
pub(super) use pair::Bears;
pub(super) use pyramid::Stack;
pub(super) use rings::Hung;
pub use rings::{RingMove, Rings};
pub(super) use tower::Tower;

const G: f32 = 9.81;
/// Samples of the way in a second
const RATE: f32 = 120.0;

/// What [`Play::trick`] can do. Each one begins and ends on both feet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Trick {
    /// Over the back on the ground, about 1.6 m to the front.
    Roll,
    /// To the side of this hand, about 3 m, seen best from the front or the back.
    Cartwheel(Hand),
    /// On both hands for so many seconds, and down again to the same place.
    Handstand(f32),
    /// A whole turn in the air to the front, about 0.7 m far.
    Somersault,
    /// A whole turn in the air to the back.
    Backflip,
    /// A jump with a whole turn around the long axis, to the left.
    Spin,
    /// A whole turn to the back with a straight body, and at the same time one around the long axis.
    Twist,
    /// [`Trick::Twist`] with two turns around the long axis. It needs 3.2 m of height.
    DoubleTwist,
    /// Two whole turns in the air to the back. It needs 3.2 m of height.
    DoubleBackflip,
}

/// The angles of a pose. Pairs are for the left side and the right side.
#[derive(Debug, Clone, Copy)]
struct Pose {
    /// Of the whole body: to the front, or to the side of a cartwheel
    angle: f32,
    /// Around its own long axis, to the left
    spin: f32,
    /// How far the breast bends to the front from the hips, and the chin to the breast
    curl: f32,
    look: f32,
    /// Legs from the hips to the front and to the outside, and their length from hip to ankle, 1 is straight
    flex: [f32; 2],
    wide: [f32; 2],
    leg: [f32; 2],
    /// Arms over the front, up to pi over the head, and to the outside, and their length
    raise: [f32; 2],
    open: [f32; 2],
    arm: [f32; 2],
}

const SIZE: usize = 16;

impl Pose {
    const STAND: Self = Self {
        angle: 0.0,
        spin: 0.0,
        curl: 0.0,
        look: 0.05,
        flex: [0.0; 2],
        wide: [0.0; 2],
        leg: [0.985; 2],
        raise: [0.12; 2],
        open: [0.14; 2],
        arm: [0.96; 2],
    };

    fn list(self) -> [f32; SIZE] {
        let p = self;
        let [a, b, c, d, e, f] = [p.flex, p.wide, p.leg, p.raise, p.open, p.arm];
        [
            p.angle, p.curl, p.look, a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1], e[0], e[1],
            f[0], f[1], p.spin,
        ]
    }

    fn of(v: [f32; SIZE]) -> Self {
        Self {
            angle: v[0],
            curl: v[1],
            look: v[2],
            flex: [v[3], v[4]],
            wide: [v[5], v[6]],
            leg: [v[7], v[8]],
            raise: [v[9], v[10]],
            open: [v[11], v[12]],
            arm: [v[13], v[14]],
            spin: v[15],
        }
    }

    /// The pose at the same time before the end of a cartwheel.
    fn mirrored(self) -> Self {
        let swap = |v: [f32; 2]| [v[1], v[0]];
        Self {
            angle: TAU - self.angle,
            flex: swap(self.flex),
            wide: swap(self.wide),
            leg: swap(self.leg),
            raise: swap(self.raise),
            open: swap(self.open),
            arm: swap(self.arm),
            ..self
        }
    }

    /// With the angle of the legs from straight down in the world, to the front.
    fn legs(&mut self, left: f32, right: f32) {
        self.flex = [left + self.angle, right + self.angle];
    }
}

/// A time in which a hand or a foot is on the ground.
#[derive(Debug, Clone, Copy)]
struct Hold {
    /// The left foot, the right foot, the left hand, the right hand
    limb: usize,
    from: f32,
    to: f32,
    /// The ankle or the wrist, from the start
    place: Vec3,
    /// The place is known from the start.
    is_given: bool,
}

/// Where all parts are, from the hips.
struct Parts {
    /// The hips and the breast
    turns: [Quat; 2],
    /// Where the legs and the arms begin and end
    roots: [Vec3; 4],
    ends: [Vec3; 4],
}

/// How a body is on a beam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Line {
    Side,
    Front,
}

#[derive(Debug, Clone)]
pub(super) struct Stunt {
    keys: Vec<(f32, Pose)>,
    holds: Vec<Hold>,
    /// On the back, and in the air
    back: Option<(f32, f32)>,
    air: Option<(f32, f32)>,
    /// The bar for the hands, and when the belly is at it
    grasp: Option<Grasp>,
    belly: Option<(f32, f32)>,
    /// The way down is that up in a mirror, or the same way back. This is the middle.
    middle: Option<f32>,
    /// All limbs are on one line, on a beam: to the side, or to the front.
    line: Option<Line>,
    /// How far it flies
    far: f32,
    /// A cartwheel turns to the side, to the left with 1 and to the right with -1.
    side: Option<f32>,
    spot: Spot,
    /// The height of the ground where it rolls
    level: f32,
    /// The hips from the start, for each 1/120 s
    way: Vec<Vec3>,
    pub long: f32,
}

/// Between keys, without going beyond them.
fn between(keys: &[(f32, Pose)], time: f32) -> Pose {
    let last = keys.len() - 1;
    let i = keys.partition_point(|k| k.0 <= time);
    if i == 0 {
        return keys[0].1;
    }
    if i > last {
        return keys[last].1;
    }
    let all = |k: usize| keys[k].1.list();
    let (a, b) = (all(i - 1), all(i));
    let long = keys[i].0 - keys[i - 1].0;
    let x = (time - keys[i - 1].0) / long;
    let slope = |k: usize, n: usize| {
        if k == 0 || k == last {
            return 0.0;
        }
        let (h, m) = (keys[k].0 - keys[k - 1].0, keys[k + 1].0 - keys[k].0);
        let u = (all(k)[n] - all(k - 1)[n]) / h;
        let v = (all(k + 1)[n] - all(k)[n]) / m;
        if u * v <= 0.0 {
            return 0.0;
        }
        let (p, q) = (2.0 * m + h, m + 2.0 * h);
        (p + q) / (p / u + q / v)
    };
    let (x2, x3) = (x * x, x * x * x);
    Pose::of(std::array::from_fn(|n| {
        a[n] * (2.0 * x3 - 3.0 * x2 + 1.0)
            + slope(i - 1, n) * long * (x3 - 2.0 * x2 + x)
            + b[n] * (3.0 * x2 - 2.0 * x3)
            + slope(i, n) * long * (x3 - x2)
    }))
}

/// A list of poses in which each one is a change of the one before, and the angle of all whole turns before
/// them.
struct Script(Vec<(f32, Pose)>, f32);

impl Script {
    /// Another length of the legs on the way between two poses.
    fn leg(&mut self, time: f32, leg: f32) {
        let mut pose = between(&self.0, time);
        pose.leg = [leg; 2];
        let i = self.0.partition_point(|k| k.0 < time);
        self.0.insert(i, (time, pose));
    }

    fn new() -> Self {
        Self(vec![(0.0, Pose::STAND)], 0.0)
    }

    fn at(&mut self, time: f32, change: impl FnOnce(&mut Pose)) -> &mut Self {
        let mut pose = self.0[self.0.len() - 1].1;
        pose.angle -= self.1;
        change(&mut pose);
        pose.angle += self.1;
        self.0.push((time, pose));
        self
    }
}

impl Stunt {
    fn hold(limb: usize, from: f32, to: f32) -> Hold {
        Hold {
            limb,
            from,
            to,
            place: Vec3::ZERO,
            is_given: false,
        }
    }

    fn empty(spot: Spot) -> Self {
        Self {
            keys: Vec::new(),
            holds: Vec::new(),
            back: None,
            air: None,
            grasp: None,
            belly: None,
            middle: None,
            line: None,
            far: 0.0,
            side: None,
            spot,
            level: 0.0,
            way: Vec::new(),
            long: 0.0,
        }
    }

    fn plan(trick: Trick, spot: Spot) -> Self {
        let hold = Self::hold;
        let mut s = Script::new();
        let mut stunt = Self::empty(spot);
        match trick {
            Trick::Roll => {
                s.at(0.5, |p| {
                    (p.angle, p.curl, p.look) = (0.95, 0.45, 0.2);
                    p.legs(0.3, 0.3);
                    (p.leg, p.raise, p.arm) = ([0.5; 2], [1.65; 2], [0.93; 2]);
                })
                .at(0.78, |p| {
                    (p.angle, p.curl, p.look) = (1.5, 0.55, 0.6);
                    p.legs(0.12, 0.12);
                    (p.leg, p.raise, p.arm) = ([0.7; 2], [2.0; 2], [0.9; 2]);
                })
                .at(1.05, |p| {
                    (p.angle, p.curl, p.look) = (2.25, 0.75, 1.0);
                    p.legs(-0.35, -0.35);
                    (p.leg, p.raise, p.arm) = ([0.86; 2], [2.5; 2], [0.62; 2]);
                })
                .at(1.3, |p| {
                    (p.angle, p.look) = (3.35, 1.0);
                    p.flex = [1.9; 2];
                    (p.leg, p.raise, p.arm) = ([0.75; 2], [2.0; 2], [0.7; 2]);
                })
                .at(1.52, |p| {
                    (p.angle, p.curl, p.look) = (4.55, 0.8, 0.8);
                    p.flex = [1.75; 2];
                    (p.leg, p.raise, p.arm) = ([0.5; 2], [1.3; 2], [0.8; 2]);
                })
                .at(1.76, |p| {
                    (p.angle, p.curl, p.look) = (TAU - 0.7, 0.85, 0.3);
                    p.flex = [0.72; 2];
                    (p.leg, p.raise, p.arm) = ([0.52; 2], [1.5; 2], [0.9; 2]);
                })
                .at(2.15, |p| {
                    (p.angle, p.curl, p.look) = (TAU + 0.6, 0.35, -0.2);
                    p.flex = [0.95; 2];
                    (p.leg, p.raise, p.arm) = ([0.5; 2], [1.3; 2], [0.9; 2]);
                })
                .at(2.8, |p| {
                    *p = Pose {
                        angle: TAU,
                        ..Pose::STAND
                    }
                });
                stunt.holds = vec![
                    hold(0, 0.0, 1.05),
                    hold(1, 0.0, 1.05),
                    hold(2, 0.78, 1.22),
                    hold(3, 0.78, 1.22),
                    hold(0, 1.76, 9.0),
                    hold(1, 1.76, 9.0),
                ];
                stunt.back = Some((1.12, 1.84));
            }
            Trick::Cartwheel(hand) => {
                stunt.side = Some(if hand == Hand::Right { -1.0 } else { 1.0 });
                s.at(0.5, |p| {
                    (p.raise, p.open) = ([3.0; 2], [0.4; 2]);
                    (p.flex[0], p.wide[0], p.leg[0]) = (0.35, 0.45, 0.9);
                    p.angle = -0.04;
                })
                .at(0.88, |p| {
                    p.angle = 0.3;
                    (p.flex[0], p.wide, p.leg[0]) = (0.05, [0.62, 0.05], 0.95);
                })
                .at(1.3, |p| {
                    p.angle = 1.85;
                    (p.flex, p.wide, p.leg) = ([0.1, 0.0], [1.35, 0.3], [0.84, 0.995]);
                    (p.open, p.arm) = ([0.85, 0.3], [0.97; 2]);
                    p.look = -0.15;
                })
                .at(1.5, |p| {
                    p.angle = 2.5;
                    (p.wide, p.leg) = ([1.25, 0.6], [0.95, 0.995]);
                    p.open = [0.45, 0.2];
                })
                .at(1.72, |p| {
                    p.angle = PI;
                    (p.flex, p.wide, p.leg) = ([0.0; 2], [0.8; 2], [0.995; 2]);
                    (p.raise, p.open) = ([3.0; 2], [0.22; 2]);
                });
                stunt.holds = vec![
                    hold(0, 0.0, 0.08),
                    hold(1, 0.0, 1.02),
                    hold(0, 0.88, 1.42),
                    hold(2, 1.3, 1.85),
                    hold(3, 1.56, 2.14),
                ];
                stunt.middle = Some(1.72);
            }
            Trick::Handstand(seconds) => {
                s.at(0.45, |p| {
                    (p.raise, p.open) = ([2.9; 2], [0.15; 2]);
                    (p.flex[0], p.leg[0]) = (0.3, 0.93);
                    p.angle = -0.03;
                })
                .at(0.92, |p| {
                    p.angle = 0.4;
                    p.legs(0.42, -0.42);
                    p.leg = [0.93, 0.98];
                })
                .at(1.4, |p| {
                    (p.angle, p.look) = (1.95, -0.35);
                    p.legs(-0.05, -1.55);
                    p.leg = [0.7, 0.996];
                    (p.raise, p.open, p.arm) = ([2.45; 2], [0.05; 2], [0.93; 2]);
                })
                .at(1.75, |p| {
                    p.angle = 2.6;
                    p.legs(-0.85, -2.5);
                    p.leg = [0.94, 0.996];
                    p.raise = [2.85; 2];
                })
                .at(2.15, |p| {
                    (p.angle, p.look) = (PI, -0.5);
                    (p.flex, p.leg) = ([0.0; 2], [0.997; 2]);
                    p.raise = [3.1; 2];
                });
                let up = 2.15;
                // Nobody stands on hands without moving.
                let half = 0.5 * seconds.max(0.1);
                let count = (half / 0.7).ceil() as usize;
                for i in 1..=count {
                    let by = if i % 2 == 0 { 0.022 } else { -0.022 };
                    s.at(up + half * i as f32 / count as f32, |p| {
                        p.angle = PI + by;
                        p.flex = [2.0 * by, 1.2 * by];
                    });
                }
                let end = 2.0 * (up + half);
                stunt.holds = vec![
                    hold(0, 0.0, 0.08),
                    hold(1, 0.0, 1.05),
                    hold(0, 0.92, 1.52),
                    hold(2, 1.4, end - 1.4),
                    hold(3, 1.4, end - 1.4),
                ];
                stunt.middle = Some(up + half);
            }
            Trick::Spin | Trick::Twist | Trick::DoubleTwist => {
                let is_twist = trick != Trick::Spin;
                let is_double = trick == Trick::DoubleTwist;
                let air = match trick {
                    Trick::Spin => 0.56,
                    Trick::Twist => 0.72,
                    _ => 0.96,
                };
                let up = 0.66;
                let around = if is_double { 2.0 * TAU } else { TAU };
                // It has to begin sooner and to end later to get around twice.
                let parts = if is_double {
                    [(0.22, 0.12), (0.77, 0.9), (0.88, 0.985)]
                } else {
                    [(0.32, 0.2), (0.7, 0.86), (0.84, 0.985)]
                };
                let down = up + air;
                let turn = if is_twist { -TAU } else { 0.0 };
                stunt.far = if is_twist { -0.5 } else { 0.0 };
                s.at(0.42, |p| {
                    (p.angle, p.curl) = (0.42, 0.12);
                    p.legs(0.38, 0.38);
                    (p.leg, p.raise, p.look) =
                        ([if is_double { 0.58 } else { 0.67 }; 2], [-0.7; 2], -0.2);
                })
                .at(0.56, |p| {
                    (p.angle, p.curl) = (0.15, 0.1);
                    let lean = if is_twist { 0.18 } else { 0.12 };
                    p.legs(lean, lean);
                    (p.leg, p.raise) = ([if is_double { 0.66 } else { 0.75 }; 2], [0.9; 2]);
                })
                .at(up, |p| {
                    (p.angle, p.curl) = if is_twist { (-0.22, -0.15) } else { (0.0, 0.0) };
                    let lean = if is_twist { 0.16 } else { 0.0 };
                    p.legs(lean, lean);
                    (p.leg, p.raise, p.look) = ([0.995; 2], [2.7; 2], 0.0);
                    p.open = [0.25; 2];
                });
                // Arms at the breast turn the body faster.
                let at = |x: f32| up + x * air;
                s.at(at(parts[0].0), |p| {
                    p.angle = turn * (parts[0].0 - 0.02);
                    p.spin = around * parts[0].1;
                    (p.curl, p.flex, p.leg) = (0.0, [0.02; 2], [0.995; 2]);
                    (p.raise, p.open, p.arm) = ([1.7, 1.5], [-0.5; 2], [0.62; 2]);
                })
                .at(at(parts[1].0), |p| {
                    p.angle = turn * (parts[1].0 + 0.04);
                    p.spin = around * parts[1].1;
                })
                .at(at(parts[2].0), |p| {
                    p.angle = turn * (parts[2].0 + 0.045);
                    p.spin = around * parts[2].1;
                    (p.raise, p.open, p.arm) = ([1.4; 2], [0.6; 2], [0.95; 2]);
                    p.flex = [0.12; 2];
                })
                .at(down, |p| {
                    (p.angle, p.spin) = (turn + if is_twist { 0.25 } else { 0.06 }, around);
                    p.flex = [p.angle - turn + 0.1; 2];
                    (p.leg, p.raise, p.open) = ([0.95; 2], [1.1; 2], [0.4; 2]);
                })
                .at(down + 0.2, |p| {
                    (p.angle, p.curl) = (turn + 0.45, 0.15);
                    p.flex = [0.82; 2];
                    (p.leg, p.raise) = ([if is_double { 0.6 } else { 0.7 }; 2], [1.3; 2]);
                })
                .at(down + 0.8, |p| {
                    *p = Pose {
                        angle: turn,
                        spin: around,
                        ..Pose::STAND
                    }
                });
                stunt.holds = vec![
                    hold(0, 0.0, up),
                    hold(1, 0.0, up),
                    hold(0, down, 9.0),
                    hold(1, down, 9.0),
                ];
                let [push, land] = if is_double {
                    [0.81, 0.74]
                } else {
                    [0.865, 0.81]
                };
                for (time, leg) in [
                    (up - 0.04, push),
                    (up + 0.04, 1.08),
                    (down - 0.04, 1.07),
                    (down + 0.06, land),
                ] {
                    s.leg(time, leg);
                }
                stunt.air = Some((up, down));
            }
            Trick::Somersault | Trick::Backflip | Trick::DoubleBackflip => {
                let is_double = trick == Trick::DoubleBackflip;
                let to = if trick == Trick::Somersault {
                    1.0
                } else {
                    -1.0
                };
                let is_front = to > 0.0;
                stunt.far = if is_front { 0.7 } else { -0.35 };
                let (up, more) = (0.66, if is_double { 0.38 } else { 0.0 });
                let down = up + 0.68 + more;
                let twice = if is_double { TAU } else { 0.0 };
                let turn = to * (TAU + twice);
                s.at(0.42, |p| {
                    (p.angle, p.curl) = (0.5, 0.15);
                    p.legs(0.42, 0.42);
                    (p.leg, p.raise, p.look) =
                        ([if is_double { 0.58 } else { 0.7 }; 2], [-0.75; 2], -0.2);
                })
                .at(0.56, |p| {
                    (p.angle, p.curl) = (if is_front { 0.3 } else { 0.15 }, 0.1);
                    let lean = if is_front { -0.02 } else { 0.18 };
                    p.legs(lean, lean);
                    (p.leg, p.raise) = ([if is_double { 0.68 } else { 0.8 }; 2], [0.9; 2]);
                })
                .at(up, |p| {
                    (p.angle, p.curl) = (to * 0.2, if is_front { 0.1 } else { -0.15 });
                    let lean = if is_front { -0.18 } else { 0.15 };
                    p.legs(lean, lean);
                    (p.leg, p.raise, p.look) = ([0.995; 2], [2.6; 2], 0.1);
                })
                .at(up + 0.12, |p| {
                    (p.angle, p.curl) = (to * 0.95, 0.2);
                    (p.flex, p.leg, p.raise) = ([0.7; 2], [0.9; 2], [2.3; 2]);
                })
                .at(up + 0.26, |p| {
                    (p.angle, p.curl) = (to * 2.35, 0.55);
                    (p.flex, p.leg) = ([1.6; 2], [0.48; 2]);
                    (p.raise, p.arm, p.look) = ([1.0; 2], [0.86; 2], 0.45);
                })
                .at(up + 0.42 + more, |p| p.angle = to * (4.15 + twice))
                .at(up + 0.56 + more, |p| {
                    (p.angle, p.curl, p.look) = (to * (5.4 + twice), 0.3, 0.2);
                    (p.flex, p.leg) = ([1.0; 2], [0.8; 2]);
                    (p.raise, p.arm) = ([1.1; 2], [0.92; 2]);
                })
                .at(down, |p| {
                    p.angle = turn + if is_front { -0.12 } else { 0.3 };
                    let ahead = p.angle - turn;
                    p.flex = [ahead + if is_front { 0.3 } else { 0.12 }; 2];
                    p.leg = [0.95; 2];
                    (p.curl, p.open) = (0.1, [0.3; 2]);
                })
                .at(down + 0.2, |p| {
                    (p.angle, p.curl, p.look) = (turn + 0.5, 0.2, -0.15);
                    p.flex = [if is_front { 0.78 } else { 0.9 }; 2];
                    (p.leg, p.raise) = ([if is_double { 0.58 } else { 0.68 }; 2], [1.35; 2]);
                })
                .at(down + 0.8, |p| {
                    *p = Pose {
                        angle: turn,
                        ..Pose::STAND
                    }
                });
                stunt.holds = vec![
                    hold(0, 0.0, up),
                    hold(1, 0.0, up),
                    hold(0, down, 9.0),
                    hold(1, down, 9.0),
                ];
                // Fast to the end of the push, and when they give way
                let [push, land] = if is_double {
                    [0.81, 0.73]
                } else {
                    [0.89, 0.81]
                };
                for (time, leg) in [
                    (up - 0.04, push),
                    (up + 0.04, 1.08),
                    (down - 0.04, 1.07),
                    (down + 0.06, land),
                ] {
                    s.leg(time, leg);
                }
                stunt.air = Some((up, down));
            }
        }
        stunt.keys = s.0;
        stunt
    }

    /// The index of a limb on the other side when the trick goes to the right.
    fn own(&self, limb: usize) -> usize {
        if self.side == Some(-1.0) {
            limb ^ 1
        } else {
            limb
        }
    }

    fn parts(&self, build: &Build, p: &Pose) -> Parts {
        let l = &build.legs;
        let hips = match self.side {
            Some(side) => Quat::from_rotation_z(-side * p.angle),
            None => Quat::from_rotation_x(p.angle) * Quat::from_rotation_y(p.spin),
        };
        let chest = hips * Quat::from_rotation_x(p.curl);
        let mut roots = [Vec3::ZERO; 4];
        let mut ends = roots;
        for side in 0..2 {
            let (x, k) = (sign(side), self.own(side));
            roots[side] = hips * (l.joint * vec3(x, 1.0, 1.0));
            let way = vec3(0.0, -p.flex[k].cos(), p.flex[k].sin());
            let way = hips * Quat::from_rotation_z(x * p.wide[k]) * way;
            ends[side] = roots[side] + way * l.leg() * p.leg[k].min(0.997);
            roots[2 + side] = chest * (build.shoulder * vec3(x, 1.0, 1.0));
            let (raise, open) = (p.raise[k], p.open[k]);
            let way = vec3(
                x * open.sin(),
                -raise.cos() * open.cos(),
                raise.sin() * open.cos(),
            );
            ends[2 + side] = roots[2 + side] + chest * way * build.arm * p.arm[k];
        }
        Parts {
            turns: [hips, chest],
            roots,
            ends,
        }
    }

    /// The middle of the weight from the hips.
    fn weight(parts: &Parts, build: &Build) -> Vec3 {
        let chest = parts.turns[1] * Vec3::Y;
        let legs = (parts.roots[0] + parts.ends[0] + parts.roots[1] + parts.ends[1]) * 0.25;
        chest * build.shoulder.y * 0.32 + chest * build.head * 0.11 + legs * 0.32
    }

    /// How much a hold is there, with so much time before it and after it.
    fn share(hold: &Hold, time: f32, before: f32, after: f32) -> f32 {
        let x = ((time - hold.from) / before + 1.0).min((hold.to - time) / after + 1.0);
        ease(x)
    }

    /// The way of the hips, and the places of all holds.
    fn settle(&mut self, build: &Build, feet: [Vec3; 2], ground: impl Fn(Vec3) -> f32) {
        let l = &build.legs;
        let scale = build.scale;
        let pace = scale.sqrt();
        for key in &mut self.keys {
            key.0 *= pace;
        }
        for h in &mut self.holds {
            (h.from, h.to) = (h.from * pace, h.to * pace);
        }
        let paced = |v: Option<(f32, f32)>| v.map(|(a, b)| (a * pace, b * pace));
        (self.back, self.air) = (paced(self.back), paced(self.air));
        self.middle = self.middle.map(|m| m * pace);
        self.long = self.keys[self.keys.len() - 1].0;
        for h in &mut self.holds {
            h.limb = if self.side == Some(-1.0) {
                h.limb ^ 1
            } else {
                h.limb
            };
        }
        let above = |limb: usize| if limb < 2 { l.ankle.y } else { 0.035 * scale };
        let ankle = |side: usize| l.ankle * vec3(sign(side), 1.0, 1.0);
        let count = (self.long * RATE).ceil() as usize + 1;
        let mut hips = Vec3::Y * l.hips;
        let mut before = Pose::STAND.angle;
        let mut set = vec![false; self.holds.len()];
        let mut flight: Option<(Vec3, Vec3)> = None;
        let mut last_foot: Option<Vec3> = None;
        let mut hand: Option<Vec3> = None;
        let there = self.parts(build, &self.keys[self.keys.len() - 1].1).ends;
        let mut way = Vec::with_capacity(count);
        for i in 0..count {
            let time = i as f32 / RATE;
            let pose = between(&self.keys, time);
            let parts = self.parts(build, &pose);
            let turned = pose.angle - before;
            before = pose.angle;
            if let Some((up, down)) = self.air
                && (up..down).contains(&time)
            {
                let (from, speed) = *flight.get_or_insert_with(|| {
                    let from = hips + Self::weight(&parts, build);
                    let last = self.parts(build, &between(&self.keys, down));
                    let foot = (last.ends[0] + last.ends[1]) * 0.5;
                    let feet = (feet[0] + feet[1]) * 0.5 + Vec3::Z * self.far * scale;
                    let feet = feet.with_y(ground(feet) + l.ankle.y);
                    let feet = sole(
                        build,
                        &Hold {
                            limb: 0,
                            from: down,
                            to: f32::MAX,
                            place: feet,
                            is_given: false,
                        },
                        down,
                    )
                    .0;
                    let to = feet - foot + Self::weight(&last, build);
                    let long = down - up;
                    (from, (to - from) / long + Vec3::Y * 0.5 * G * long)
                });
                let t = time - up;
                hips = from + speed * t - Vec3::Y * 0.5 * G * t * t - Self::weight(&parts, build);
                way.push(hips);
                continue;
            }
            for (k, h) in self.holds.iter_mut().enumerate() {
                if h.is_given {
                    set[k] = true;
                }
                if set[k] || time < h.from {
                    continue;
                }
                set[k] = true;
                let end = hips + parts.ends[h.limb];
                h.place = if h.from <= 0.0 {
                    feet[h.limb]
                } else if let (Some(side), Some(first)) = (self.side, hand)
                    && h.limb > 1
                {
                    // The second hand of a cartwheel, as far as they are apart in the middle
                    let far = (there[2] - there[3]).with_y(0.0).length();
                    let place = first + Vec3::X * side * far;
                    place.with_y(ground(place) + above(h.limb))
                } else {
                    // Feet land on their balls.
                    let mut place = end.with_y(ground(end) + above(h.limb));
                    if h.limb < 2 {
                        h.place = place;
                        place.z -= sole(build, h, h.from).0.z - place.z;
                    }
                    place
                };
                if self.line == Some(Line::Side) {
                    // The middle of a hand is before the wrist.
                    let off = l.ankle.z + 0.4 * l.ball - 0.07 * scale;
                    h.place.z = feet[0].z + if h.limb > 1 { off - l.ankle.z } else { 0.0 };
                }
                if h.limb > 1 {
                    hand = Some(h.place);
                }
                if h.to > self.long && h.limb < 2 {
                    // Both feet stand beside each other at the end.
                    if let Some(at) = last_foot {
                        let place = at + ankle(h.limb);
                        h.place = place.with_y(ground(place) + l.ankle.y);
                    }
                    last_foot = Some(h.place - ankle(h.limb));
                    if self.line == Some(Line::Front) {
                        // One foot before the other one
                        let off = sign(h.limb) * stagger(l);
                        h.place.x = 0.0;
                        h.place.z += off;
                    }
                }
            }
            let mut sum = Vec3::ZERO;
            let mut all = 0.0;
            for (h, _) in self.holds.iter().zip(&set).filter(|(_, s)| **s) {
                if time > h.to {
                    continue;
                }
                let (long, short) = if h.limb < 2 {
                    (0.18, 0.18)
                } else {
                    (0.26, 0.2)
                };
                let x = ((time - h.from) / long).min((h.to - time) / short);
                let part = if h.from <= 0.0 && time < long {
                    1.0
                } else {
                    ease(x)
                } + 1e-4;
                let place = if h.limb < 2 {
                    sole(build, h, time).0
                } else if let Some(g) = self.holds_bar(h) {
                    let arm = (parts.roots[h.limb], parts.ends[h.limb]);
                    g.hand(h.limb - 2, parts.turns[0], arm, scale).0
                } else {
                    h.place
                };
                // The belly has the body when it is at the bar.
                let part = if h.limb > 1 && self.belly.is_some() {
                    part * 0.02
                } else {
                    part
                };
                sum += (place - parts.ends[h.limb]) * part;
                all += part;
            }
            if let Some((from, to)) = self.back
                && (from..to).contains(&time)
            {
                // The lowest part of the back and the head is on the ground, and the body rolls over it.
                let high = high_on(build, &parts, &pose);
                let floor = ground(hips);
                self.level = floor;
                let to_there = hips + Vec3::Z * turned * high;
                let part = ease((time - from) / 0.12) * ease((to - time) / 0.12) * 4.0 + 1e-4;
                sum += to_there.with_y(floor + high) * part;
                all += part;
            }
            if let Some((from, to)) = self.belly
                && (from - 0.3..to + 0.1).contains(&time)
                && let Some(there) = self.at_bar(parts.turns[0], build.breast, scale)
            {
                let part = ease((time - from) / 0.3 + 1.0) * ease((to - time) / 0.1 + 1.0) * 3.0;
                sum += there * part;
                all += part;
            }
            if all > 0.0 {
                hips = sum / all;
            }
            way.push(hips);
        }
        if self.middle.is_some() {
            self.unfold(&mut way, ground);
        }
        let count = way.len();
        // Soft, and near enough for all hands and feet that hold. In the air it is right already.
        let soft = if self.air.is_some() { 7 } else { 11 };
        let mean = |all: &[Vec3], i: usize, soft: usize| {
            let near = soft.min(i).min(count - 1 - i);
            all[i - near..=i + near].iter().sum::<Vec3>() / (2 * near + 1) as f32
        };
        for _ in 0..3 {
            let old = way.clone();
            for (i, hips) in way.iter_mut().enumerate() {
                *hips = mean(&old, i, soft);
            }
            // What is missing is soft too, so that the body does not jerk when it changes hands.
            for round in 0..12 {
                let more: Vec<Vec3> = (way.iter().enumerate())
                    .map(|(i, hips)| {
                        let mut to = *hips;
                        self.reach(build, i as f32 / RATE, &mut to);
                        to - *hips
                    })
                    .collect();
                let near = if self.air.is_some() { 0 } else { 9 - round / 2 };
                for (i, hips) in way.iter_mut().enumerate() {
                    *hips += mean(&more, i, near) * if near > 0 { 1.4 } else { 1.0 };
                }
            }
        }
        self.way = way;
    }

    /// Adds the second half.
    fn unfold(&mut self, way: &mut Vec<Vec3>, ground: impl Fn(Vec3) -> f32) {
        let turn = self.long;
        let all = 2.0 * turn;
        let is_side = self.side.is_some();
        let hands: Vec<f32> = (self.holds.iter().filter(|h| h.limb > 1))
            .map(|h| h.place.x)
            .collect();
        let middle = hands.iter().sum::<f32>() / hands.len().max(1) as f32;
        let turned = |p: Vec3| {
            if is_side {
                p.with_x(2.0 * middle - p.x)
            } else {
                p
            }
        };
        if is_side {
            // Over the middle of both hands when it is upside down
            let by = middle - way[way.len() - 1].x;
            let count = way.len();
            for (i, p) in way.iter_mut().enumerate() {
                p.x += by * ease(1.0 - (count - 1 - i) as f32 / (0.4 * RATE));
            }
        }
        let more: Vec<Vec3> = way.iter().rev().skip(1).map(|p| turned(*p)).collect();
        way.extend(more);
        let more: Vec<(f32, Pose)> = (self.keys.iter().rev().skip(1))
            .map(|(t, p)| (all - t, if is_side { p.mirrored() } else { *p }))
            .collect();
        self.keys.extend(more);
        let more: Vec<Hold> = (self.holds.iter().filter(|h| h.to < turn))
            .map(|h| {
                let place = turned(h.place);
                Hold {
                    limb: if is_side { h.limb ^ 1 } else { h.limb },
                    from: all - h.to,
                    to: if h.from <= 0.0 {
                        all + 9.0
                    } else {
                        all - h.from
                    },
                    place: place.with_y(ground(place) + h.place.y - ground(h.place)),
                    is_given: h.is_given,
                }
            })
            .collect();
        self.holds.extend(more);
        self.long = all;
    }

    fn reach(&self, build: &Build, time: f32, hips: &mut Vec3) {
        let pose = between(&self.keys, time);
        let parts = self.parts(build, &pose);
        if let Some((from, to)) = self.back {
            // Before it is on its back, the arms keep the head over the ground.
            let part = ease((time - from + 0.25) / 0.2 + 1.0) * ease((to - time) / 0.1 + 1.0);
            let low = self.level + high_on(build, &parts, &pose) - hips.y;
            hips.y += low.max(0.0) * part;
        }
        for _ in 0..4 {
            for h in self.holds.iter().filter(|h| !h.is_given) {
                let (before, after) = if self.air.is_some() {
                    (0.001, 0.01)
                } else {
                    (0.05, 0.05)
                };
                let share = Self::share(h, time, before, after);
                let most = if h.limb < 2 {
                    build.legs.leg()
                } else {
                    build.arm
                } * 0.997;
                let place = if h.limb < 2 {
                    sole(build, h, time).0
                } else if let Some(g) = self.holds_bar(h) {
                    let arm = (parts.roots[h.limb], parts.ends[h.limb]);
                    g.hand(h.limb - 2, parts.turns[0], arm, build.scale).0
                } else {
                    h.place
                };
                let way = place - (*hips + parts.roots[h.limb]);
                let far = way.length();
                if share > 0.0 && far > most {
                    *hips += way / far * (far - most) * share;
                }
            }
        }
    }

    /// Where it stands at the end.
    fn ends(&self, build: &Build) -> Spot {
        let l = &build.legs;
        let last = self.holds.iter().find(|h| h.to > self.long);
        let at = last.map_or(Vec3::ZERO, |h| {
            if self.line == Some(Line::Front) {
                h.place - l.ankle.with_x(0.0) - Vec3::Z * sign(h.limb) * stagger(l)
            } else {
                h.place - l.ankle * vec3(sign(h.limb), 1.0, 1.0)
            }
        });
        Spot {
            at: self.spot.at + self.spot.turn() * at,
            yaw: self.spot.yaw,
        }
    }

    /// When hands and feet come down, and how hard.
    pub fn sounds(&self) -> Vec<(f32, f32)> {
        let hard = |h: &Hold| match (self.air, h.limb) {
            (Some(_), _) => 0.8,
            (None, 0 | 1) => 0.3,
            _ => 0.22,
        };
        let holds = self
            .holds
            .iter()
            .filter(|h| h.from > 0.0 && (h.limb < 2 || self.grasp.is_none()));
        holds.map(|h| (h.from, hard(h))).collect()
    }
}

/// The ankle and the turn of a foot that is down: heels go up first, and come down last.
fn sole(build: &Build, h: &Hold, time: f32) -> (Vec3, Quat) {
    let last = ease((time - h.to) / 0.14 + 1.0);
    let first = if h.from > 0.0 {
        1.0 - ease((time - h.from) / 0.09)
    } else {
        0.0
    };
    let tip = Quat::from_rotation_x(0.75 * last.max(0.6 * first));
    let ball = Vec3::Z * build.legs.ball - Vec3::Y * build.legs.ankle.y;
    (h.place + ball - tip * ball, tip)
}

/// How high the hips are when the back or the head is on the ground.
fn high_on(build: &Build, parts: &Parts, pose: &Pose) -> f32 {
    let scale = build.scale;
    let [low, chest] = parts.turns;
    let radius = 0.105 * scale;
    // The back is round: the bones between the hips and the breast turn by a part of it.
    let half = low.slerp(chest, 0.5) * Vec3::Y;
    let (low, up) = (low * Vec3::Y, chest * Vec3::Y);
    let shoulder = (low * 0.25 + half * 0.35 + up * 0.4) * build.shoulder.y;
    let neck = (low * 0.2 + half * 0.25 + up * 0.55) * build.head;
    let head = chest * Quat::from_rotation_x(pose.look * 0.6) * Vec3::Y;
    let places = [
        Vec3::ZERO,
        shoulder * 0.5,
        shoulder,
        neck,
        neck + head * 0.1 * scale,
    ];
    places.iter().map(|p| radius - p.y).fold(radius, f32::max)
}

impl Actor {
    pub(super) fn tricks(&self, stunt: &Stunt, time: f32) -> Frame {
        let build = &self.build;
        let scale = build.scale;
        let world = stunt.spot.turn();
        let pose = between(&stunt.keys, time);
        let parts = stunt.parts(build, &pose);
        let i = (time * RATE).clamp(0.0, (stunt.way.len() - 1) as f32);
        let k = i as usize;
        let next = stunt.way[(k + 1).min(stunt.way.len() - 1)];
        let hips = stunt.way[k].lerp(next, i.fract());
        let [low, chest] = parts.turns;
        let place = |p: Vec3| stunt.spot.at + world * p;
        let limb = |n: usize| {
            let (side, x) = (n % 2, sign(n % 2));
            let own = stunt.own(side);
            let root = hips + parts.roots[n];
            let mut end = hips + parts.ends[n];
            let is_foot = n < 2;
            let holds = || stunt.holds.iter().filter(move |h| h.limb == n);
            let floor = holds().map(|h| h.place.y).reduce(f32::min);
            if is_foot || (stunt.grasp.is_none() && stunt.air.is_none()) {
                end.y = end.y.max(floor.unwrap_or(f32::MIN));
            }
            // Free: toes long, and hands in line with the arms
            let mut turn = if is_foot {
                let point = 0.95 * ease((pose.leg[own] - 0.55) / 0.35);
                low * Quat::from_rotation_z(x * pose.wide[own])
                    * Quat::from_rotation_x(point - pose.flex[own])
            } else {
                let out = Quat::from_rotation_z(x * pose.open[own] * -pose.raise[own].cos());
                chest * out * Quat::from_rotation_x(FRAC_PI_2 - pose.raise[own]) * flat(side)
            };
            let mut bend = if is_foot { 0.0 } else { 0.2 };
            for h in holds() {
                let (before, after) = if h.is_given {
                    (0.12, 0.12)
                } else if stunt.air.is_some() {
                    (0.05, 0.04)
                } else {
                    (0.12, 0.14)
                };
                let share = Stunt::share(h, time, before, after);
                if share <= 0.0 {
                    continue;
                }
                let mut close = 0.05;
                let (there, down) = if is_foot {
                    sole(build, h, time)
                } else if let Some(g) = stunt.holds_bar(h) {
                    close = 1.0;
                    g.hand(side, low, (parts.roots[n], parts.ends[n]), scale)
                } else {
                    let out = match stunt.side {
                        // Fingers away from where it goes
                        Some(_) => Quat::from_rotation_y(x * 0.35),
                        None => Quat::from_rotation_y(x * 0.1),
                    };
                    (h.place, out * flat(side))
                };
                end = end.lerp(there, share);
                turn = turn.slerp(down, share);
                bend += (close - bend) * share;
            }
            let middle = root.lerp(end, 0.5);
            let joint = if is_foot {
                // At right angles to the leg, also when it is drawn up
                let up = pose.flex[own].max(0.0);
                let out = x * (0.1 + 0.5 * pose.wide[own]);
                let out = low * vec3(out, up.sin(), up.cos());
                middle + out * scale
            } else {
                middle + chest * vec3(x * 0.9, -0.2, -0.45) * scale
            };
            Limb {
                end: place(end),
                joint: place(joint),
                turn: world * turn,
                bend,
            }
        };
        let head = chest * Quat::from_rotation_x(pose.look);
        Frame {
            hips: place(hips),
            turns: [low, low.slerp(chest, 0.5), chest, head].map(|q| world * q),
            hands: [limb(2), limb(3)],
            feet: [limb(0), limb(1)],
        }
    }
}

impl Play {
    /// A roll, a cartwheel, a handstand or a somersault, from where someone stands. The floor has to be
    /// free as far as [`Trick`] says, and the room 2.5 m high. Returns when it stands again.
    pub fn trick(&mut self, role: Role, time: f32, trick: Trick) -> f32 {
        let time = self.stand(role, time);
        let from = self.mark(role);
        self.perform_stunt(role, time, Stunt::plan(trick, from))
    }

    fn perform_stunt(&mut self, role: Role, time: f32, mut stunt: Stunt) -> f32 {
        let from = self.mark(role);
        let world = from.turn();
        let own = |p: Vec3| world.inverse() * (p - from.at);
        let feet = [0, 1].map(|s| own(self.actors[role.0].way.foot(s, f32::MAX).ankle));
        let line = stunt.line;
        let ground = |p: Vec3| {
            if line.is_some() {
                return 0.0;
            }
            let at = from.at + world * p;
            let y = self.ground.between(at, from.at.y - 0.3, from.at.y + 0.3);
            y.map_or(0.0, |y| y - from.at.y)
        };
        stunt.settle(&self.actors[role.0].build, feet, ground);
        let to = stunt.ends(&self.actors[role.0].build);
        let end = time + stunt.long;
        let middle = time + 0.5 * stunt.long;
        self.actor(role)
            .way
            .carried(&[(middle - 0.1, from), (middle + 0.1, to)]);
        self.bangs
            .extend(stunt.sounds().into_iter().map(|(t, hard)| (time + t, hard)));
        let bout = Bout::new(time, end, (0.15, 0.25), Kind::Trick(Arc::new(stunt)));
        self.begin_bout(role, bout);
        self.actor(role).way.rest(end);
        end
    }
}
