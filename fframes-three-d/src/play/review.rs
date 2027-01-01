//! What is wrong with a film, as text, before it is rendered.

use std::fmt;

use rayon::prelude::*;

use super::actor::{Goal, Solid, World};
use super::touch::{Part, parts};
use super::{Film, Held, Role, Shot};
use crate::{Finding, ModelInstance, NodeId, Renderer, Scene, Vec3};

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
    /// A hand or a thing in a hand goes through a body and its clothes.
    Through { name: String, what: String },
    /// Someone stands in the air.
    Floats { name: String, by: f32 },
    /// Someone sits down, waves or takes something, or a thing falls, where the camera does not look.
    Unseen { name: String, what: String },
    /// A line goes on after the end of the film.
    CutOff { name: String, by: f32 },
    /// Two people speak at the same time.
    AtOnce { a: String, b: String },
    /// A shot is too short to see what it shows.
    Short { shot: String },
    /// The same picture for a very long time.
    Long { shot: String },
    /// A cut to almost the same picture, which looks like a mistake.
    Jump,
    /// The face of a speaker is very small for a long time.
    Small { name: String },
    /// Only backs are seen for a long time.
    Away,
    /// A picture is too dark, too bright or without contrast, from [`Film::review_pictures`].
    Light { what: String },
    /// A face has the color of what is behind it, from [`Film::review_pictures`].
    Blends { name: String },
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
            FlawKind::Through { name, what } => write!(
                f,
                "{what} goes through the body of {name}. Give more room, or another place"
            ),
            FlawKind::Floats { name, by } => write!(
                f,
                "{name} stands {:.0} cm above the ground. Is there a hole or a step of more than 27 cm?",
                by * 100.0
            ),
            FlawKind::Long { shot } => write!(
                f,
                "the shot {shot} is long. Cut to a face, a hand or a listener"
            ),
            FlawKind::Jump => write!(
                f,
                "this cut shows almost the same picture as before. Go much nearer or further, or to the other side"
            ),
            FlawKind::Small { name } => write!(
                f,
                "{name} speaks and is very small. Cut to Shot::Medium or Shot::Close"
            ),
            FlawKind::Away => write!(f, "only backs are seen. Take a shot from the front"),
            FlawKind::Light { what } => write!(f, "the picture is {what}"),
            FlawKind::Blends { name } => write!(
                f,
                "the face of {name} has the color of what is behind it. Change the light, the wall or the shot"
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
    /// set. It finds hands and things that go through bodies, cuts that jump, and shots that are too
    /// long or show only backs. It makes no pictures, so it takes seconds only. For light and colors
    /// there is [`Film::review_pictures`]. Whether it is beautiful, nobody but you can say: look at
    /// each shot and each move.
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
        flaws.retain(|f| {
            let least = match &f.kind {
                // Somersaults are fast.
                FlawKind::Inside { name, .. } if self.goes_high(name, f) => 0.05,
                FlawKind::Small { .. } => 3.0,
                FlawKind::Away => 4.0,
                FlawKind::Floats { .. } => 0.15,
                _ => 0.45,
            };
            f.end - f.start > least
        });
        flaws.extend(self.cut_flaws());
        for flaw in &mut flaws {
            flaw.end = flaw.end.min(self.seconds);
        }
        flaws.extend(self.unseen_flaws());
        flaws.extend(self.sound_flaws());
        flaws.extend(self.hand_flaws());
        flaws.extend(self.still_flaws());
        for own in &self.shots {
            let (start, end, shot) = (own.start.max(self.play.skip), own.end, &own.shot);
            if end > start && end - start < 0.8 {
                let shot = shot_name(shot);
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
        self.seen(flaws)
    }

    /// Whether someone does a trick in the time of a flaw.
    fn goes_high(&self, name: &str, flaw: &Flaw) -> bool {
        let actor = self.play.actors.iter().find(|a| a.name == name);
        actor.is_some_and(|a| a.needs_height(flaw.start))
    }

    /// Without what is before the begin, and with the times of the film.
    fn seen(&self, mut flaws: Vec<Flaw>) -> Vec<Flaw> {
        let skip = self.play.skip;
        flaws.retain(|f| skip == 0.0 || f.end > skip);
        for f in &mut flaws {
            (f.start, f.end) = ((f.start - skip).max(0.0), f.end - skip);
        }
        flaws
    }

    fn look_at_moment(&self, walls: &[super::shot::Wall], time: f32) -> Vec<FlawKind> {
        let mut found = Vec::new();
        let camera = self.view(time);
        let shot = &self.shots[self.shot_index(time)].shot;
        let speaker = (self.play.lines.iter()).find(|s| (s.start..s.end()).contains(&time));
        let speaker = speaker.and_then(|s| s.role);
        let about: Vec<Role> = match shot {
            Shot::Wide => (0..self.play.actors.len()).map(Role).collect(),
            Shot::Two(a, b) => vec![*a, *b],
            Shot::Medium(a) | Shot::Close(a) | Shot::Over(_, a) => vec![*a],
            Shot::Fixed(_) => speaker.into_iter().collect(),
        };
        let (scene, places) = self.staged(time);
        found.extend(self.through(&scene, &places, time));
        let crowds = [self.crowd_of(&scene, &places, time)];
        let things = super::shot::Things {
            walls,
            crowds: &crowds,
        };
        // Whether anyone is seen from the front
        let is_front = |role: &Role| {
            let front = self.play.actors[role.0].way.middle(time).spot.front();
            let way = camera.position - self.eyes_of(*role, time);
            way.normalize_or(front).dot(front) > -0.35
        };
        if !about.is_empty() && !about.iter().any(is_front) {
            found.push(FlawKind::Away);
        }
        if let Some(role) = speaker {
            let (up, down) = self.play.actors[role.0].face();
            let eyes = self.eyes_of(role, time);
            let [top, chin] =
                [up, -down].map(|y| camera.project(eyes + Vec3::Y * y, self.play.aspect, 1.0));
            if let (Some(top), Some(chin)) = (top, chin)
                && (top.y - chin.y).abs() < 0.045
            {
                let name = self.name(role);
                found.push(FlawKind::Small { name });
            }
        }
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
            let low = if actor.is_upside_down(time) {
                eyes
            } else if actor.lies(time) {
                eyes + Vec3::Y * 0.05
            } else if actor.stands(time) {
                spot.at.with_y(spot.at.y + 0.15)
            } else {
                eyes - Vec3::Y * 0.35 * actor.scale()
            };
            // The middle of the trunk, the head and the legs, where they go up high
            let body: Vec<(Vec3, Vec3)> = if actor.needs_height(time) {
                let solids = actor.solids(&scene, &places[i]).into_iter();
                let is_arm = |s: &Solid| s.radius < 0.048 * actor.scale();
                // Knees and feet are on the ground, and not in it.
                let low = spot.at.y + 0.2 * actor.scale();
                solids
                    .filter(|s| !is_arm(s) && s.from.y.min(s.to.y) > low)
                    .map(|s| (s.from, s.to))
                    .collect()
            } else {
                Vec::new()
            };
            for wall in walls {
                let hits = |(a, b): &(Vec3, Vec3)| wall.holds(*b) || wall.hides(*a, *b);
                if hits(&(low, eyes)) || body.iter().any(hits) {
                    found.push(FlawKind::Inside {
                        name: actor.name.clone(),
                        thing: wall.name.clone(),
                    });
                }
            }
            if actor.stands(time) {
                let by = [0, 1]
                    .map(|side| actor.way.floats(side, time).unwrap_or(0.0))
                    .into_iter()
                    .fold(0.0, f32::max);
                if by > 0.06 {
                    let name = actor.name.clone();
                    let by = (by * 10.0).round() / 10.0;
                    found.push(FlawKind::Floats { name, by });
                }
            }
            for (k, other) in self.play.actors.iter().enumerate().skip(i + 1) {
                let theirs = self.eyes_of(Role(k), time);
                let near = (eyes - theirs).with_y(0.0).length();
                let touch = |t: &(f32, f32, Role)| t.2.0 == k && (t.0..t.1).contains(&time);
                if actor.touches.iter().any(touch) {
                    continue;
                }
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

    /// Hands and things in hands that are inside of bodies.
    fn through(&self, scene: &Scene, places: &[ModelInstance], time: f32) -> Vec<FlawKind> {
        let mut found = Vec::new();
        let actors = &self.play.actors;
        let bodies: Vec<Body> = (actors.iter().zip(places))
            .map(|(actor, at)| Body::new(&actor.model, scene, at))
            .collect();
        for (i, (actor, at)) in actors.iter().zip(places).enumerate() {
            for side in 0..2 {
                let hand = actor.hand_places(scene, at, side);
                for (k, body) in bodies.iter().enumerate() {
                    // Who carries someone holds the legs, and who is carried holds on.
                    if actor.rides_on(Role(k), time) || actors[k].rides_on(Role(i), time) {
                        continue;
                    }
                    let deep = hand.iter().filter(|p| body.holds(**p)).count();
                    if deep >= 2 {
                        let what = if i == k {
                            "the own hand".to_owned()
                        } else {
                            format!("a hand of {}", actor.name)
                        };
                        let name = actors[k].name.clone();
                        found.push(FlawKind::Through { name, what });
                    }
                }
            }
        }
        // Bags and other things that stand off from a body
        for (i, body) in bodies.iter().enumerate() {
            let trunk = places_of(actors, scene, places, i);
            let off = |p: &&Vec3| (**p - trunk).with_y(0.0).length() > 0.34 * actors[i].scale();
            let far: Vec<&Vec3> = body.triangles.iter().map(|t| &t[0]).filter(off).collect();
            let step = (far.len() / 80).max(1);
            for (k, other) in bodies.iter().enumerate().filter(|(k, _)| *k != i) {
                // Legs lie on those who carry them.
                let (a, b) = (Role(i), Role(k));
                if actors[i].rides_on(b, time) || actors[k].rides_on(a, time) {
                    continue;
                }
                let near = far.iter().step_by(step).filter(|p| other.holds(***p));
                if near.count() >= 2 {
                    found.push(FlawKind::Through {
                        name: actors[k].name.clone(),
                        what: format!("something that {} wears", actors[i].name),
                    });
                }
            }
        }
        for prop in &self.play.props {
            let i = prop.states.partition_point(|(t, _)| *t <= time).max(1) - 1;
            if !matches!(prop.states[i].1, Held::By(..)) {
                continue;
            }
            // Straps are around the one who takes off a bag.
            let owner = prop.bag.as_ref().map(|b| b.owner.0);
            let corners = middle_places(scene, prop.node);
            for (k, body) in bodies.iter().enumerate() {
                if owner != Some(k) && corners.iter().filter(|p| body.holds(**p)).count() >= 2 {
                    found.push(FlawKind::Through {
                        name: actors[k].name.clone(),
                        what: self.play.set.title(prop.node),
                    });
                }
            }
        }
        found
    }

    /// Shots that are too long, and cuts to almost the same picture.
    fn cut_flaws(&self) -> Vec<Flaw> {
        let mut flaws = Vec::new();
        for shot in &self.shots {
            let (start, end) = (shot.start.max(self.play.skip), shot.end);
            if end - start > 12.0 {
                let kind = FlawKind::Long {
                    shot: shot_name(&shot.shot),
                };
                flaws.push(Flaw { start, end, kind });
            }
        }
        for pair in self.shots.windows(2) {
            let time = pair[1].start;
            let [a, b] = [time - 0.02, time + 0.02].map(|t| self.view(t));
            // Where the same faces are in both pictures
            let mut moved = 0.0f32;
            let mut seen = 0;
            for role in (0..self.play.actors.len()).map(Role) {
                let eyes = self.eyes_of(role, time);
                let down = Vec3::Y * 0.25 * self.play.actors[role.0].scale();
                let place = |c: &crate::Camera| {
                    let [p, q] = [eyes, eyes - down].map(|p| c.project(p, self.play.aspect, 1.0));
                    let (p, q) = (p?.truncate(), q?.truncate());
                    let is_in =
                        (0.0..=self.play.aspect).contains(&p.x) && (0.0..=1.0).contains(&p.y);
                    is_in.then_some((p, p.distance(q)))
                };
                match (place(&a), place(&b)) {
                    (Some((p, s)), Some((q, r))) => {
                        seen += 1;
                        moved = moved.max(p.distance(q)).max((s / r).ln().abs() * 0.6);
                    }
                    (None, None) => {}
                    _ => moved = 1.0,
                }
            }
            let turn = a.forward().angle_between(b.forward());
            if seen > 0 && moved < 0.12 && turn < 0.5 {
                flaws.push(Flaw {
                    start: time,
                    end: time,
                    kind: FlawKind::Jump,
                });
            }
        }
        flaws
    }

    /// Renders a small picture of each shot and of each speaker, and says when it is too dark, too
    /// bright or without contrast, and when a face has the color of what is behind it. Give the
    /// renderer of the film with a small size:
    ///
    /// ```rust,ignore
    /// let small = Renderer::new(320, 180).tone_mapping(ToneMapping::Linear);
    /// for flaw in film.review_pictures(&small) {
    ///     println!("{flaw}");
    /// }
    /// ```
    pub fn review_pictures(&self, renderer: &Renderer) -> Vec<Flaw> {
        let mut flaws = Vec::new();
        for shot in &self.shots {
            let lines = self.play.lines.iter().map(|l| l.start + 0.5);
            let mut times: Vec<f32> = lines
                .filter(|t| (shot.start..shot.end).contains(t))
                .collect();
            times.push(f32::midpoint(shot.start.max(self.play.skip), shot.end));
            times.retain(|t| *t >= self.play.skip);
            if shot.end <= self.play.skip {
                continue;
            }
            let mut kinds: Vec<FlawKind> = Vec::new();
            for time in times {
                let (scene, camera) = (self.staged(time).0, self.view(time));
                let picture = renderer.render_pixels(&scene, &camera);
                let (w, h) = (picture.width as usize, picture.height as usize);
                let pixels: Vec<Vec3> = (picture.to_straight_rgba().as_chunks::<4>().0.iter())
                    .map(|p| Vec3::new(p[0].into(), p[1].into(), p[2].into()) / 255.0)
                    .collect();
                kinds.extend(light(&pixels).map(|what| FlawKind::Light { what: what.into() }));
                for role in (0..self.play.actors.len()).map(Role) {
                    let eyes = self.eyes_of(role, time);
                    let (up, down) = self.play.actors[role.0].face();
                    let front = self.play.actors[role.0].way.middle(time).spot.front();
                    if (camera.position - eyes).normalize_or(front).dot(front) < 0.2 {
                        continue;
                    }
                    let place = |y: f32| camera.project(eyes + Vec3::Y * y, w as f32, h as f32);
                    let (Some(top), Some(at), Some(chin)) = (place(up), place(-0.02), place(-down))
                    else {
                        continue;
                    };
                    let high = (chin.y - top.y).abs();
                    let is_in = (0.0..w as f32).contains(&at.x) && (0.0..h as f32).contains(&at.y);
                    if high < 16.0 || !is_in {
                        continue;
                    }
                    // The face, and a ring around the whole head
                    let mean = |near: f32, far: f32| {
                        let middle = f32::midpoint(top.y, chin.y);
                        let (mut sum, mut count) = (Vec3::ZERO, 0.0f32);
                        for (i, p) in pixels.iter().enumerate() {
                            let (x, y) = ((i % w) as f32 - at.x, (i / w) as f32);
                            let face = near == 0.0;
                            let y = y - if face { at.y } else { middle };
                            let r = x.hypot(y) / high;
                            if (near..far).contains(&r) && (face || y < 0.35 * high) {
                                sum += *p;
                                count += 1.0;
                            }
                        }
                        sum / count.max(1.0)
                    };
                    // The hair separates a face from the wall, unless it has the same color too.
                    let (face, hair, around) = (mean(0.0, 0.16), mean(0.38, 0.5), mean(0.75, 0.95));
                    let is_same = |a: Vec3| (a - around).length() < 0.09;
                    if is_same(face) && is_same(hair) {
                        let name = self.name(role);
                        kinds.push(FlawKind::Blends { name });
                    }
                }
            }
            for (i, kind) in kinds.iter().enumerate() {
                if !kinds[..i].contains(kind) {
                    flaws.push(Flaw {
                        start: shot.start,
                        end: shot.end,
                        kind: kind.clone(),
                    });
                }
            }
        }
        self.seen(flaws)
    }

    /// Whether a place is in the picture at a time.
    fn shows(&self, time: f32, place: Vec3) -> bool {
        let aspect = self.play.aspect;
        let p = self.view(time).project(place, aspect, 1.0);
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
                    if !self.shows(time, actor.palm(&stage, &at, side, reach.grip)) {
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
        for s in self.spoken() {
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
                    let by = actor.palm(&stage, &at, side, reach.grip).distance(place);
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

/// The middle of a trunk.
fn places_of(actors: &[super::Actor], scene: &Scene, places: &[ModelInstance], i: usize) -> Vec3 {
    actors[i].torso(scene, &places[i]).at
}

fn shot_name(shot: &Shot) -> String {
    let name = format!("{shot:?}");
    let name = name.split(['(', ' ']).next();
    name.unwrap_or_default().to_owned()
}

/// What is wrong with the light of a picture in display colors.
fn light(pixels: &[Vec3]) -> Option<&'static str> {
    let count = pixels.len().max(1) as f32;
    let gray = |p: &Vec3| p.dot(Vec3::new(0.299, 0.587, 0.114));
    let mean = pixels.iter().map(gray).sum::<f32>() / count;
    let spread = (pixels.iter().map(|p| (gray(p) - mean).powi(2)).sum::<f32>() / count).sqrt();
    let burnt = pixels.iter().filter(|p| p.min_element() > 0.985).count() as f32 / count;
    if mean < 0.1 {
        Some("too dark. Give more light")
    } else if burnt > 0.4 {
        Some("too bright: a large part is only white. Give less light")
    } else if spread < 0.05 {
        Some("without contrast. Add a light from the side, or darker things")
    } else {
        None
    }
}

/// Some places in the inside of a thing, near its surface.
fn middle_places(scene: &Scene, node: NodeId) -> Vec<Vec3> {
    let worlds = scene.world_matrices();
    let mut all = Vec::new();
    for id in std::iter::once(node).chain(scene.descendants(node)) {
        let Some(mesh) = scene[id].as_mesh() else {
            continue;
        };
        let places = &mesh.geometry.positions;
        let middle = mesh.geometry.bounds().center();
        let step = (places.len() / 24).max(1);
        let near = places.iter().step_by(step);
        all.extend(near.map(|p| worlds[id.index()].transform_point3(middle.lerp(*p, 0.85))));
    }
    all
}

/// The trunk and the legs of someone with all clothes.
struct Body {
    low: Vec3,
    high: Vec3,
    triangles: Vec<[Vec3; 3]>,
}

impl Body {
    fn new(model: &crate::Model, scene: &Scene, at: &ModelInstance) -> Self {
        let mut triangles = Vec::new();
        for (id, parts) in parts(model, scene, at) {
            // What is taken off is not there.
            if !scene[id].visible {
                continue;
            }
            let Some(g) = scene.pose(id) else { continue };
            for t in g.indices.as_chunks::<3>().0 {
                if t.iter().all(|i| parts[*i as usize] == Part::Body) {
                    triangles.push(t.map(|i| g.positions[i as usize]));
                }
            }
        }
        let all = || triangles.iter().flatten();
        Self {
            low: all().fold(Vec3::INFINITY, |a, p| a.min(*p)),
            high: all().fold(Vec3::NEG_INFINITY, |a, p| a.max(*p)),
            triangles,
        }
    }

    /// Whether a place is inside, by how much of the view from it is covered (Jacobson et al. 2013).
    /// Clothes have holes for arms and legs, so counting walls does not work.
    fn holds(&self, p: Vec3) -> bool {
        if p.cmplt(self.low).any() || p.cmpgt(self.high).any() {
            return false;
        }
        let angle: f32 = (self.triangles.iter())
            .map(|t| {
                let [a, b, c] = t.map(|q| q - p);
                let (x, y, z) = (a.length(), b.length(), c.length());
                let under = x * y * z + a.dot(b) * z + b.dot(c) * x + c.dot(a) * y;
                2.0 * a.dot(b.cross(c)).atan2(under)
            })
            .sum();
        angle > 0.55 * 4.0 * std::f32::consts::PI
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Geometry;

    #[test]
    fn a_body_with_holes_has_an_inside() {
        // A shirt: a tube that is open at both ends
        let g = Geometry::cylinder(0.15, 0.15, 0.6, 24);
        let is_side = |t: &&[u32; 3]| t.iter().any(|i| g.normals[*i as usize].y.abs() < 0.5);
        let sides = g.indices.as_chunks::<3>().0.iter().filter(is_side);
        let triangles: Vec<_> = sides.map(|t| t.map(|i| g.positions[i as usize])).collect();
        let body = Body {
            low: g.bounds().min,
            high: g.bounds().max,
            triangles,
        };
        assert!(body.holds(Vec3::ZERO) && body.holds(Vec3::new(0.13, 0.1, 0.0)));
        assert!(!body.holds(Vec3::new(0.12, 0.0, 0.12)) && !body.holds(Vec3::new(0.3, 0.0, 0.0)));
    }
}
