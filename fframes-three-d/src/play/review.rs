//! What is wrong with a film, as text, before it is rendered.

use std::fmt;

use rayon::prelude::*;

use super::actor::{Goal, World};
use super::{Film, Role, Shot};
use crate::{Finding, Vec3};

/// A mistake in a film, from [`Film::review`]. Print it: it says when, who, what, and the way out.
#[derive(Debug, Clone, PartialEq)]
pub struct Flaw {
    /// In seconds.
    pub start: f32,
    pub end: f32,
    pub kind: FlawKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FlawKind {
    /// The face of someone whom the shot is about is not in the picture.
    OutOfPicture { name: String },
    /// Something is between the camera and the face.
    Hidden { name: String },
    /// Only the back of the head of a speaker is seen.
    FromBehind { name: String },
    /// Someone goes or sits through a thing of the set.
    Inside { name: String, thing: String },
    /// Two people are in the same place.
    Together { a: String, b: String },
    /// A hand does not get to what it takes or puts down.
    TooFar { name: String, by: f32 },
    /// Someone sits down, waves or takes something, or a thing falls, where the camera does not look.
    Unseen { name: String, what: String },
    /// A line goes on after the end of the film.
    CutOff { name: String, by: f32 },
    /// Two people speak at the same time.
    AtOnce { a: String, b: String },
    /// A shot is too short to see what it shows.
    Short { shot: String },
    /// A subtitle is there for a too short time.
    Fast { text: String },
    /// Nothing happens and nobody speaks.
    Still,
    /// The camera is inside of something or below the ground.
    Camera { thing: String },
    /// Something is wrong with the set.
    Set(Finding),
}

impl fmt::Display for Flaw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !matches!(self.kind, FlawKind::Set(_)) {
            write!(f, "{:.1}-{:.1} s: ", self.start, self.end)?;
        }
        match &self.kind {
            FlawKind::OutOfPicture { name } => write!(
                f,
                "the face of {name} is not in the picture. Cut to a wider shot, or when the move is over"
            ),
            FlawKind::Hidden { name } => write!(
                f,
                "something is before the face of {name}. Take another shot, or move it"
            ),
            FlawKind::FromBehind { name } => write!(
                f,
                "{name} speaks and is seen from behind. Take Shot::Over or Shot::Close"
            ),
            FlawKind::Inside { name, thing } => write!(
                f,
                "{name} is inside of {thing}. Give a place on the way around it"
            ),
            FlawKind::Together { a, b } => {
                write!(f, "{a} and {b} are in the same place. Give them more room")
            }
            FlawKind::TooFar { name, by } => write!(
                f,
                "a hand of {name} is {:.0} cm too far away. Go nearer first",
                by * 100.0
            ),
            FlawKind::Unseen { name, what } => write!(
                f,
                "{name} {what} outside of the picture. Cut to a wider shot, if it matters"
            ),
            FlawKind::CutOff { name, by } => {
                write!(f, "{name} still speaks for {by:.1} s when the film ends")
            }
            FlawKind::AtOnce { a, b } => write!(f, "{a} and {b} speak at the same time"),
            FlawKind::Short { shot } => {
                write!(
                    f,
                    "the shot {shot} is too short. Give it 1 s or leave it out"
                )
            }
            FlawKind::Fast { text } => write!(f, "nobody can read \"{text}\" so fast"),
            FlawKind::Still => write!(
                f,
                "nothing happens. Make it shorter, or add a move or a look"
            ),
            FlawKind::Camera { thing } => write!(f, "the camera is in {thing}. Move it"),
            FlawKind::Set(finding) => write!(f, "in the set, {finding}"),
        }
    }
}

/// The moments in a second that are looked at.
const LOOKS: f32 = 5.0;

impl Film {
    fn name(&self, role: Role) -> String {
        self.play.actors[role.0].name.clone()
    }

    /// Goes through the whole film and says what is wrong: faces that are not in the picture or
    /// hidden, people in walls and in each other, hands that do not reach, lines that are cut off,
    /// shots and subtitles that are too short, moments in which nothing happens, and mistakes in the
    /// set. It makes no pictures, so it takes seconds only. It does not see whether a hand goes through
    /// a body, whether a shot is dull, or whether colors fit. Look at each shot and each move.
    ///
    /// ```rust,ignore
    /// for flaw in film.review() {
    ///     println!("{flaw}");
    /// }
    /// ```
    pub fn review(&self) -> Vec<Flaw> {
        let count = (self.seconds * LOOKS) as usize + 1;
        let walls = self.walls();
        let moments: Vec<Vec<(f32, FlawKind)>> = (0..count)
            .into_par_iter()
            .map(|i| {
                let time = i as f32 / LOOKS;
                let kinds = self.look_at_moment(&walls, time);
                kinds.into_iter().map(|k| (time, k)).collect()
            })
            .collect();
        // What lasts is one flaw.
        let mut flaws: Vec<Flaw> = Vec::new();
        for (time, kind) in moments.into_iter().flatten() {
            let end = time + 1.0 / LOOKS;
            let same = |f: &&mut Flaw| f.kind == kind && time - f.end < 0.5;
            match flaws.iter_mut().find(same) {
                Some(flaw) => flaw.end = end,
                None => flaws.push(Flaw {
                    start: time,
                    end,
                    kind,
                }),
            }
        }
        // A face may leave the picture for a moment, and a step may touch.
        flaws.retain(|f| f.end - f.start > 0.45);
        for flaw in &mut flaws {
            flaw.end = flaw.end.min(self.seconds);
        }
        flaws.extend(self.unseen_flaws());
        flaws.extend(self.sound_flaws());
        flaws.extend(self.hand_flaws());
        flaws.extend(self.still_flaws());
        for (start, end, shot) in self.shots() {
            if end - start < 0.8 {
                let shot = format!("{shot:?}");
                let shot = shot.split(['(', ' ']).next().unwrap_or_default().to_owned();
                let kind = FlawKind::Short { shot };
                flaws.push(Flaw { start, end, kind });
            }
        }
        flaws.sort_by(|a, b| a.start.total_cmp(&b.start));
        let set = self.play.set.findings().into_iter().map(|finding| Flaw {
            start: 0.0,
            end: self.seconds,
            kind: FlawKind::Set(finding),
        });
        flaws.extend(set);
        flaws
    }

    fn look_at_moment(&self, walls: &[super::shot::Wall], time: f32) -> Vec<FlawKind> {
        let mut found = Vec::new();
        let camera = self.camera_at(time);
        let shot = &self.shots[self.shot_index(time)].shot;
        let speaker = (self.play.lines.iter()).find(|s| (s.start..s.end()).contains(&time));
        let speaker = speaker.and_then(|s| s.role);
        let about: Vec<Role> = match shot {
            Shot::Wide => (0..self.play.actors.len()).map(Role).collect(),
            Shot::Two(a, b) => vec![*a, *b],
            Shot::Medium(a) | Shot::Close(a) | Shot::Over(_, a) => vec![*a],
            Shot::Fixed(_) => speaker.into_iter().collect(),
        };
        let crowds = [self.crowd(time)];
        let things = super::shot::Things {
            walls,
            crowds: &crowds,
        };
        for role in about {
            let actor = &self.play.actors[role.0];
            let eyes = self.eyes_of(role, time);
            let (_, down) = actor.face();
            if !self.shows(time, eyes) || !self.shows(time, eyes - Vec3::Y * down) {
                let name = self.name(role);
                found.push(FlawKind::OutOfPicture { name });
            } else if self.hidden(&things, camera.position, &[(role, &[time])]) > 0.6 {
                let name = self.name(role);
                found.push(FlawKind::Hidden { name });
            } else if speaker == Some(role) && !matches!(shot, Shot::Wide) {
                let front = actor.way.middle(time).spot.front();
                let way = (camera.position - eyes).normalize_or(front);
                if way.dot(front) < -0.55 {
                    let name = self.name(role);
                    found.push(FlawKind::FromBehind { name });
                }
            }
        }
        for wall in walls {
            if wall.holds(camera.position) {
                let thing = wall.name.clone();
                found.push(FlawKind::Camera { thing });
            }
        }
        for (i, actor) in self.play.actors.iter().enumerate() {
            let eyes = self.eyes_of(Role(i), time);
            let spot = actor.way.middle(time).spot;
            // From the eyes to the breast, and to the ground for someone who stands
            let low = if actor.stands(time) {
                spot.at.with_y(spot.at.y + 0.15)
            } else {
                eyes - Vec3::Y * 0.35 * actor.scale()
            };
            for wall in walls {
                if wall.holds(eyes) || wall.hides(low, eyes) {
                    found.push(FlawKind::Inside {
                        name: actor.name.clone(),
                        thing: wall.name.clone(),
                    });
                }
            }
            for (k, other) in self.play.actors.iter().enumerate().skip(i + 1) {
                let theirs = self.eyes_of(Role(k), time);
                let near = (eyes - theirs).with_y(0.0).length();
                if near < 0.26 * f32::midpoint(actor.scale(), other.scale()) {
                    found.push(FlawKind::Together {
                        a: actor.name.clone(),
                        b: other.name.clone(),
                    });
                }
            }
        }
        found
    }

    /// Whether a place is in the picture at a time.
    fn shows(&self, time: f32, place: Vec3) -> bool {
        let aspect = self.play.aspect;
        let p = self.camera_at(time).project(place, aspect, 1.0);
        p.is_some_and(|p| (0.0..=aspect).contains(&p.x) && (0.0..=1.0).contains(&p.y))
    }

    /// Things that happen where the camera does not look.
    fn unseen_flaws(&self) -> Vec<Flaw> {
        let mut flaws = Vec::new();
        let mut add = |start: f32, end: f32, who: &str, what: &str| {
            let kind = FlawKind::Unseen {
                name: who.to_owned(),
                what: what.to_owned(),
            };
            flaws.push(Flaw { start, end, kind });
        };
        for (i, actor) in self.play.actors.iter().enumerate() {
            for (start, end, posture) in &actor.postures {
                let time = f32::midpoint(*start, *end);
                let breast = self.eyes_of(Role(i), time) - Vec3::Y * 0.3 * actor.scale();
                if time < self.seconds && !self.shows(time, breast) {
                    let up = *posture == super::actor::Posture::Stand;
                    let what = if up { "stands up" } else { "sits down" };
                    add(*start, *end, &actor.name, what);
                }
            }
            for (side, reach) in
                (actor.hands.iter().enumerate()).flat_map(|(s, h)| h.iter().map(move |r| (s, r)))
            {
                let what = match reach.goal {
                    Goal::At(_) => "takes or puts something",
                    Goal::Wave => "waves",
                    Goal::Point(_) => "points",
                    _ => continue,
                };
                let time = reach.end + 0.05;
                if time < self.seconds {
                    let mut stage = crate::Scene::new();
                    let at = actor.model.add_to(&mut stage, None);
                    actor.pose(&mut stage, &at, time, Some(self));
                    if !self.shows(time, actor.palm(&stage, &at, side)) {
                        add(reach.start, reach.end, &actor.name, what);
                    }
                }
            }
        }
        for (node, from) in self.falling.things() {
            let count = ((self.seconds - from) * LOOKS).max(0.0) as usize;
            let mut times = (0..=count).map(|i| from + i as f32 / LOOKS);
            let is_seen = times.any(|t| {
                self.falling
                    .place(node, t)
                    .is_some_and(|p| self.shows(t, p))
            });
            if !is_seen && from < self.seconds {
                add(from, self.seconds, &self.play.set.title(node), "falls");
            }
        }
        flaws
    }

    fn sound_flaws(&self) -> Vec<Flaw> {
        let mut flaws = Vec::new();
        let who =
            |role: Option<Role>| role.map_or_else(|| "the narrator".to_owned(), |r| self.name(r));
        let lines = &self.play.lines;
        for (i, said) in lines.iter().enumerate() {
            if said.end() > self.seconds + 0.02 {
                let (name, by) = (who(said.role), said.end() - self.seconds.max(said.start));
                flaws.push(Flaw {
                    start: said.start.min(self.seconds),
                    end: self.seconds,
                    kind: FlawKind::CutOff { name, by },
                });
            }
            for other in &lines[i + 1..] {
                let (start, end) = (other.start, said.end().min(other.end()));
                // A short overlap is lively.
                if end - start > 0.5 {
                    let (a, b) = (who(said.role), who(other.role));
                    let kind = FlawKind::AtOnce { a, b };
                    flaws.push(Flaw { start, end, kind });
                }
            }
        }
        for s in self.subtitles() {
            // People read about 12 Japanese letters or 24 others in a second.
            let long = super::talk::width(&s.text) / 12.0;
            if s.end - s.start < long * 0.8 {
                flaws.push(Flaw {
                    start: s.start,
                    end: s.end,
                    kind: FlawKind::Fast { text: s.text },
                });
            }
        }
        flaws
    }

    fn hand_flaws(&self) -> Vec<Flaw> {
        let mut flaws = Vec::new();
        for actor in &self.play.actors {
            for (side, hand) in actor.hands.iter().enumerate() {
                for reach in hand {
                    let Goal::At(place) = reach.goal else {
                        continue;
                    };
                    if reach.end > self.seconds {
                        continue;
                    }
                    let mut stage = crate::Scene::new();
                    let at = actor.model.add_to(&mut stage, None);
                    actor.pose(&mut stage, &at, reach.end, Some(self));
                    let by = actor.palm(&stage, &at, side).distance(place);
                    if by > 0.03 {
                        flaws.push(Flaw {
                            start: reach.start,
                            end: reach.end,
                            kind: FlawKind::TooFar {
                                name: actor.name.clone(),
                                by,
                            },
                        });
                    }
                }
            }
        }
        flaws
    }

    /// Times of more than 3 s without a word, a step or a gesture.
    fn still_flaws(&self) -> Vec<Flaw> {
        let mut busy: Vec<(f32, f32)> = (self.play.lines.iter())
            .map(|s| (s.start, s.end()))
            .collect();
        busy.extend(self.play.moves());
        for actor in &self.play.actors {
            busy.extend(actor.gestures.iter().map(|g| (g.0, g.1)));
            busy.extend(actor.hands.iter().flatten().map(|r| (r.start, r.end)));
            busy.extend(actor.motions.iter().map(|(t, m)| (*t, t + m.duration)));
        }
        busy.push((self.seconds, self.seconds));
        busy.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut now, mut flaws) = (0.0f32, Vec::new());
        for (start, end) in busy {
            if start.min(self.seconds) - now > 3.0 {
                flaws.push(Flaw {
                    start: now,
                    end: start.min(self.seconds),
                    kind: FlawKind::Still,
                });
            }
            now = now.max(end);
        }
        flaws
    }
}
