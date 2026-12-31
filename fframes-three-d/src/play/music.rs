//! Music and small sounds that need no files.

use std::f32::consts::TAU;
use std::sync::Arc;

use super::{Film, Play, SoundError};

const RATE: f32 = 48_000.0;

/// The kind of a [`Music`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tune {
    /// Drums, a flute and a bell, as at a Japanese summer festival. About 100 beats in a minute.
    Festival,
    /// Drums, a bass and chords, for a party. About 118.
    Pop,
    /// Three beats, with a music box. About 90.
    Waltz,
    /// Soft chords and a few strings, under talk. About 70.
    Calm,
}

/// Music for a film, see [`Play::music`].
#[derive(Debug, Clone)]
pub struct Music {
    samples: Arc<[f32]>,
    rate: u32,
}

/// Music in a play.
#[derive(Debug, Clone)]
pub(super) struct Played {
    pub start: f32,
    pub music: Music,
    pub level: f32,
}

/// The pitch of a note, where 69 is an A of 440 Hz.
fn pitch(note: f32) -> f32 {
    440.0 * ((note - 69.0) / 12.0).exp2()
}

/// Noise from -1 to 1 that is the same each time.
struct Hiss(u32);

impl Hiss {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/// A sheet on which sounds are added.
struct Sheet {
    out: Vec<f32>,
}

impl Sheet {
    fn new(seconds: f32) -> Self {
        Self {
            out: vec![0.0; (seconds * RATE) as usize],
        }
    }

    /// Adds `long` seconds of a sound that is a function of its own time.
    fn add(&mut self, start: f32, long: f32, mut sound: impl FnMut(f32) -> f32) {
        let first = (start.max(0.0) * RATE) as usize;
        let count = (long * RATE) as usize;
        for (i, out) in self.out.iter_mut().skip(first).take(count).enumerate() {
            let t = i as f32 / RATE;
            // No clicks at the ends
            let edge = (t / 0.002).min((long - t) / 0.008).clamp(0.0, 1.0);
            *out += sound(t) * edge;
        }
    }

    /// A drum: a low tone that falls, and the hit of the stick.
    fn drum(&mut self, start: f32, low: f32, long: f32, level: f32) {
        let mut hiss = Hiss(start.to_bits());
        let mut phase = 0.0;
        self.add(start, long * 4.0, |t| {
            phase += TAU * low * (1.0 + 1.4 * (-t * 38.0).exp()) / RATE;
            let skin = phase.sin() * (-t / long).exp();
            level * (skin + 0.35 * hiss.next() * (-t * 160.0).exp())
        });
    }

    /// A short hiss: a hat, a clap, a step. `dark` from 0 to 1 takes the high part away.
    fn noise(&mut self, start: f32, long: f32, dark: f32, level: f32) {
        let mut hiss = Hiss(start.to_bits() ^ 0x5bd1);
        let mut last = 0.0;
        self.add(start, long * 5.0, |t| {
            let v = hiss.next();
            last += (v - last) * (1.0 - dark).max(0.02);
            let v = if dark > 0.0 { last } else { v };
            level * v * (-t / long).exp()
        });
    }

    /// A string that is plucked (Karplus and Strong 1983).
    fn string(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let size = (RATE / pitch(note)).max(2.0) as usize;
        let mut hiss = Hiss(note.to_bits() ^ start.to_bits());
        let mut line: Vec<f32> = (0..size).map(|_| hiss.next()).collect();
        // Softer than a wire
        for _ in 0..2 {
            for i in 0..size {
                line[i] = f32::midpoint(line[i], line[(i + 1) % size]);
            }
        }
        let keep = (-1.0 / (long * pitch(note))).exp();
        let mut at = 0;
        self.add(start, long * 2.5, |_| {
            let v = line[at];
            let next = (at + 1) % size;
            line[at] = keep * f32::midpoint(v, line[next]);
            at = next;
            level * v
        });
    }

    /// A tone of some sines. `parts` are the levels of the harmonics.
    fn tone(&mut self, start: f32, note: f32, long: f32, level: f32, soft: f32, parts: &[f32]) {
        let f = pitch(note);
        self.add(start, long, |t| {
            let near = (t / soft).min((long - t) / (soft * 1.5)).clamp(0.0, 1.0);
            let sum: f32 = (parts.iter().enumerate())
                .map(|(i, p)| p * (TAU * f * (i + 1) as f32 * t).sin())
                .sum();
            level * sum * near * near * (3.0 - 2.0 * near)
        });
    }

    /// A bamboo flute with breath and a wave in its tone.
    fn flute(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let mut hiss = Hiss(start.to_bits() ^ 0x77);
        let (mut phase, mut breath) = (0.0, 0.0);
        self.add(start, long, |t| {
            let wave = 0.006 * (TAU * 5.4 * t).sin() * (t / 0.25).min(1.0);
            // It slides up to the note.
            let slide = -0.03 * (-t * 45.0).exp();
            phase += TAU * pitch(note) * (1.0 + wave + slide) / RATE;
            breath += (hiss.next() - breath) * 0.4;
            let near = (t / 0.03).min((long - t) / 0.06).clamp(0.0, 1.0);
            let tone = phase.sin() + 0.28 * (2.0 * phase).sin() + 0.1 * (3.0 * phase).sin();
            level * near * (tone + 0.12 * breath)
        });
    }

    /// A small bell.
    fn bell(&mut self, start: f32, note: f32, level: f32) {
        let f = pitch(note);
        self.add(start, 1.2, |t| {
            let part = |r: f32, d: f32| (TAU * f * r * t).sin() * (-t * d).exp();
            level * (part(1.0, 4.0) + 0.5 * part(2.76, 7.0) + 0.3 * part(5.4, 12.0))
        });
    }
}

/// A tune as notes and their beats. 0 is a rest.
type Notes = &'static [(f32, f32)];

/// A scale of festival flutes: D, E, G, A, B
const FLUTE: Notes = &[
    (86.0, 1.0),
    (88.0, 0.5),
    (86.0, 0.5),
    (83.0, 1.0),
    (81.0, 1.0),
    (83.0, 0.5),
    (86.0, 0.5),
    (83.0, 0.5),
    (81.0, 0.5),
    (79.0, 1.5),
    (0.0, 0.5),
    (81.0, 1.0),
    (83.0, 0.5),
    (81.0, 0.5),
    (79.0, 1.0),
    (76.0, 1.0),
    (79.0, 0.5),
    (81.0, 0.5),
    (83.0, 0.5),
    (81.0, 0.5),
    (79.0, 1.0),
    (0.0, 1.0),
];

const LEAD: Notes = &[
    (76.0, 0.5),
    (76.0, 0.5),
    (79.0, 0.5),
    (76.0, 1.0),
    (74.0, 0.5),
    (72.0, 1.0),
    (74.0, 0.5),
    (74.0, 0.5),
    (79.0, 0.5),
    (74.0, 1.0),
    (71.0, 0.5),
    (74.0, 1.0),
    (72.0, 0.5),
    (72.0, 0.5),
    (76.0, 0.5),
    (81.0, 1.0),
    (79.0, 0.5),
    (76.0, 1.0),
    (77.0, 0.5),
    (76.0, 0.5),
    (74.0, 0.5),
    (72.0, 1.0),
    (74.0, 0.5),
    (0.0, 1.0),
];

const BOX: Notes = &[
    (79.0, 2.0),
    (76.0, 1.0),
    (84.0, 2.0),
    (83.0, 1.0),
    (81.0, 1.0),
    (79.0, 1.0),
    (77.0, 1.0),
    (76.0, 3.0),
    (74.0, 2.0),
    (77.0, 1.0),
    (81.0, 2.0),
    (79.0, 1.0),
    (77.0, 1.0),
    (76.0, 1.0),
    (74.0, 1.0),
    (72.0, 3.0),
];

/// Plays the notes again and again until the end.
fn each(notes: Notes, beat: f32, from: f32, seconds: f32, mut play: impl FnMut(f32, f32, f32)) {
    let mut now = from;
    for (note, beats) in notes.iter().cycle() {
        if now >= seconds {
            return;
        }
        if *note > 0.0 {
            play(now, *note, (beats * beat).min(seconds - now));
        }
        now += beats * beat;
    }
}

impl Music {
    /// Makes music on this computer, without a file and without a license. It is simple, and enough for
    /// a scene. The first beat is at its start, so a dance that begins with it is on the beat.
    pub fn new(tune: Tune, bpm: f32, seconds: f32) -> Self {
        let beat = 60.0 / bpm.clamp(40.0, 220.0);
        let seconds = seconds.clamp(0.0, 3600.0);
        let mut s = Sheet::new(seconds);
        let beats = (seconds / beat).ceil() as usize;
        let chords = |i: usize, all: [[f32; 3]; 4]| all[i % 4];
        match tune {
            Tune::Festival => {
                for i in 0..beats {
                    let t = i as f32 * beat;
                    s.drum(t, 72.0, 0.2, 0.75);
                    if i % 4 == 2 {
                        s.drum(t + beat * 0.5, 72.0, 0.14, 0.5);
                    }
                    // Don, doko, don, and the rim
                    if i % 4 == 3 {
                        s.drum(t + beat * 0.5, 105.0, 0.1, 0.5);
                        s.noise(t + beat * 0.75, 0.015, 0.3, 0.35);
                    }
                    s.bell(t + beat * 0.5, 96.0, if i % 2 == 0 { 0.07 } else { 0.04 });
                }
                each(FLUTE, beat, beat * 4.0, seconds, |t, n, long| {
                    s.flute(t, n, long * 0.96, 0.2);
                });
            }
            Tune::Pop => {
                let all = [
                    [60.0, 64.0, 67.0],
                    [59.0, 62.0, 67.0],
                    [57.0, 60.0, 64.0],
                    [57.0, 60.0, 65.0],
                ];
                let roots = [36.0, 43.0, 45.0, 41.0];
                for i in 0..beats {
                    let t = i as f32 * beat;
                    s.drum(t, 52.0, 0.12, 0.8);
                    if i % 2 == 1 {
                        for late in [0.0, 0.011, 0.023] {
                            s.noise(t + late, 0.03, 0.15, 0.28);
                        }
                    }
                    s.noise(t + beat * 0.5, 0.018, 0.0, 0.12);
                    let root = roots[i / 4 % 4];
                    for half in [0.0, 0.5] {
                        let up = if half > 0.0 { 12.0 } else { 0.0 };
                        s.tone(
                            t + half * beat,
                            root + up,
                            beat * 0.45,
                            0.26,
                            0.01,
                            &[1.0, 0.45, 0.2],
                        );
                    }
                    for note in chords(i / 4, all) {
                        s.string(t + beat * 0.5, note, 0.35, 0.2);
                    }
                }
                each(LEAD, beat, beat * 8.0, seconds, |t, n, long| {
                    s.tone(t, n, long * 0.9, 0.12, 0.012, &[1.0, 0.0, 0.33, 0.0, 0.18]);
                });
            }
            Tune::Waltz => {
                let all = [
                    [60.0, 64.0, 67.0],
                    [57.0, 60.0, 65.0],
                    [59.0, 62.0, 67.0],
                    [60.0, 64.0, 67.0],
                ];
                let roots = [48.0, 53.0, 43.0, 48.0];
                for i in 0..beats {
                    let t = i as f32 * beat;
                    if i % 3 == 0 {
                        s.string(t, roots[i / 3 % 4], 0.9, 0.55);
                    } else {
                        for note in chords(i / 3, all) {
                            s.string(t, note, 0.3, 0.2);
                        }
                    }
                }
                each(BOX, beat, beat * 3.0, seconds, |t, n, _| {
                    s.bell(t, n + 12.0, 0.16);
                });
            }
            Tune::Calm => {
                let all = [
                    [60.0, 64.0, 71.0],
                    [57.0, 64.0, 67.0],
                    [53.0, 60.0, 69.0],
                    [55.0, 62.0, 69.0],
                ];
                for i in (0..beats).step_by(4) {
                    let t = i as f32 * beat;
                    let long = (beat * 4.6).min(seconds - t);
                    for note in chords(i / 4, all) {
                        s.tone(t, note, long, 0.07, beat, &[1.0, 0.3, 0.12]);
                    }
                    for (k, note) in chords(i / 4, all).into_iter().enumerate() {
                        s.string(t + beat * (k as f32 + 0.5), note + 12.0, 1.4, 0.16);
                    }
                }
            }
        }
        let top = s.out.iter().fold(0f32, |t, v| t.max(v.abs())).max(1e-6);
        // Soft at both ends
        let samples = (s.out.iter().enumerate()).map(|(i, v)| {
            let t = i as f32 / RATE;
            v / top * 0.9 * ((seconds - t) / 1.2).clamp(0.0, 1.0)
        });
        Self {
            samples: samples.collect(),
            rate: RATE as u32,
        }
    }

    /// Music from a WAV file, mixed into one channel.
    pub fn from_wav(bytes: &[u8]) -> Result<Self, SoundError> {
        let (samples, rate) = super::talk::read_wav(bytes)?;
        Ok(Self {
            samples: samples.into(),
            rate,
        })
    }

    pub fn seconds(&self) -> f32 {
        self.samples.len() as f32 / self.rate as f32
    }

    /// One channel, and how many samples a second has.
    pub fn samples(&self) -> (&[f32], u32) {
        (&self.samples, self.rate)
    }
}

impl Play {
    /// Plays music from a time on, below the voices: it gets softer while someone speaks. Returns when
    /// it ends. `level` is 1 for the usual loudness.
    pub fn music(&mut self, time: f32, music: &Music, level: f32) -> f32 {
        let end = time + music.seconds();
        self.songs.push(Played {
            start: time.max(0.0),
            music: music.clone(),
            level: level.clamp(0.0, 3.0),
        });
        end
    }

    /// Lets steps, things that are put down or fall, claps and hits be heard. `level` is 1 for the usual
    /// loudness. 0 is the default: silence.
    pub fn noises(&mut self, level: f32) {
        self.noises = level.clamp(0.0, 3.0);
    }
}

impl Film {
    /// Adds the music and the small sounds to the voices, with 48000 samples in a second.
    pub(super) fn mix(&self, voices: &mut [f32]) {
        let speaks = |t: f32| {
            let near = |l: &super::Said| {
                ((t - l.start + 0.25) / 0.25)
                    .min((l.end() + 0.5 - t) / 0.5)
                    .clamp(0.0, 1.0)
            };
            self.play.lines.iter().map(near).fold(0.0, f32::max)
        };
        // The voices are looked at in parts of 10 ms.
        let part = 480;
        let quiet: Vec<f32> = (0..=voices.len() / part)
            .map(|i| 1.0 - 0.68 * speaks((i * part) as f32 / RATE))
            .collect();
        for song in &self.play.songs {
            let first = (song.start * RATE) as usize;
            let step = f64::from(song.music.rate) / f64::from(RATE);
            let samples = &song.music.samples;
            for (i, out) in voices.iter_mut().enumerate().skip(first) {
                let at = (i - first) as f64 * step;
                let k = at as usize;
                let Some(a) = samples.get(k) else { break };
                let b = samples.get(k + 1).copied().unwrap_or(0.0);
                let (q, x) = (i / part, (i % part) as f32 / part as f32);
                let level = quiet[q] + (quiet[(q + 1).min(quiet.len() - 1)] - quiet[q]) * x;
                *out += (a + (b - a) * at.fract() as f32) * 0.34 * song.level * level;
            }
        }
        if self.play.noises > 0.0 {
            let mut s = Sheet::new(self.seconds);
            for (time, hard) in self.steps() {
                s.noise(time, 0.018, 0.75, 0.3 * hard);
                s.drum(time, 85.0, 0.03, 0.12 * hard);
            }
            for prop in &self.play.props {
                for (time, state) in prop.states.iter().skip(1) {
                    let is_put = matches!(state, super::Held::Lies(..));
                    let hard = if is_put { 0.22 } else { 0.08 };
                    s.drum(*time, 190.0, 0.035, hard);
                    s.noise(*time, 0.008, 0.4, hard);
                }
            }
            for hit in self.falling.hits() {
                let hard = (hit.speed / 4.0).min(1.0) * 0.5;
                s.drum(hit.time, 120.0, 0.05, hard);
            }
            for (time, hard) in &self.play.bangs {
                s.drum(*time, 62.0, 0.07, 0.6 * hard);
                s.noise(*time, 0.03, 0.55, 0.45 * hard);
            }
            for time in self.claps() {
                s.noise(time, 0.014, 0.1, 0.22);
                s.noise(time + 0.007, 0.02, 0.3, 0.16);
            }
            for (out, v) in voices.iter_mut().zip(&s.out) {
                *out += v * self.play.noises;
            }
        }
    }

    /// When a foot comes down, and how hard.
    fn steps(&self) -> Vec<(f32, f32)> {
        let mut all = Vec::new();
        for actor in &self.play.actors {
            for (_, end) in actor.way.moves() {
                let runs = actor.way.runs(end).0;
                let speed = actor.way.middle(end - 0.05).speed;
                all.push((end, 0.35 + 0.25 * speed.min(1.2) + 0.7 * runs));
            }
        }
        all
    }

    /// When hands clap in a dance.
    fn claps(&self) -> Vec<f32> {
        use super::actor::Goal;
        let hands = self.play.actors.iter().map(|a| &a.hands[1]);
        let is_clap = |r: &&super::Reach| matches!(r.goal, Goal::Pose(super::Arm::Clap));
        hands
            .flat_map(|h| h.iter().filter(is_clap).map(|r| r.end))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How strong a pitch is in a sound (Goertzel 1958).
    fn strength(samples: &[f32], hertz: f32) -> f32 {
        let (mut a, mut b) = (0.0, 0.0);
        for (i, v) in samples.iter().enumerate() {
            let x = TAU * hertz * i as f32 / RATE;
            let window = 0.5 - 0.5 * (TAU * i as f32 / samples.len() as f32).cos();
            a += v * window * x.cos();
            b += v * window * x.sin();
        }
        a.hypot(b) / samples.len() as f32
    }

    #[test]
    fn strings_and_flutes_are_in_tune() {
        for note in [60.0, 67.0, 76.0, 81.0] {
            let mut s = Sheet::new(0.6);
            s.string(0.0, note, 0.8, 0.5);
            let mut f = Sheet::new(0.6);
            f.flute(0.0, note, 0.6, 0.5);
            for (what, out) in [("string", s.out), ("flute", f.out)] {
                let own = strength(&out[9600..], pitch(note));
                for other in [note - 1.0, note + 1.0] {
                    assert!(
                        own > 2.0 * strength(&out[9600..], pitch(other)),
                        "{what} {note}"
                    );
                }
            }
        }
        assert!((pitch(69.0) - 440.0).abs() < 1e-3);
    }
}
