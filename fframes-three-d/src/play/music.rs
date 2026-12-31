//! Music and small sounds that need no files.

use std::f32::consts::TAU;
use std::sync::Arc;

use super::{Film, Play, SoundError};

pub(super) const RATE: f32 = 48_000.0;

/// The kind of a [`Music`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tune {
    /// Drums, a flute and a bell, as at a Japanese summer festival. About 100 beats in a minute.
    Festival,
    /// Drums, a bass, a guitar and a synthesizer, for a party and for dances. About 118.
    Pop,
    /// Three beats, with a music box and a piano. About 90.
    Waltz,
    /// A piano over soft strings, under talk. About 70.
    Calm,
    /// A slow piano and strings in minor, for a farewell. About 62.
    Sad,
    /// Low notes that do not stop, for danger and a search. About 100.
    Tense,
    /// Drums and strings in minor, for a fight, a chase or a journey. About 132.
    Brave,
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
pub(super) fn pitch(note: f32) -> f32 {
    440.0 * ((note - 69.0) / 12.0).exp2()
}

/// Noise from -1 to 1 that is the same each time.
pub(super) struct Hiss(pub u32);

impl Hiss {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/// A sheet on which sounds are added.
pub(super) struct Sheet {
    pub out: Vec<f32>,
}

impl Sheet {
    pub fn new(seconds: f32) -> Self {
        Self {
            out: vec![0.0; (seconds * RATE) as usize],
        }
    }

    /// Adds `long` seconds of a sound that is a function of its own time.
    pub fn add(&mut self, start: f32, long: f32, mut sound: impl FnMut(f32) -> f32) {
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
    pub fn drum(&mut self, start: f32, low: f32, long: f32, level: f32) {
        let mut hiss = Hiss(start.to_bits());
        let mut phase = 0.0;
        self.add(start, long * 4.0, |t| {
            phase += TAU * low * (1.0 + 1.4 * (-t * 38.0).exp()) / RATE;
            let skin = phase.sin() * (-t / long).exp();
            level * (skin + 0.35 * hiss.next() * (-t * 160.0).exp())
        });
    }

    /// A short hiss: a hat, a clap, a step. `dark` from 0 to 1 takes the high part away.
    pub fn noise(&mut self, start: f32, long: f32, dark: f32, level: f32) {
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
    pub fn string(&mut self, start: f32, note: f32, long: f32, level: f32) {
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

    /// A bamboo flute with breath and a wave in its tone.
    pub fn flute(&mut self, start: f32, note: f32, long: f32, level: f32) {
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
    pub fn bell(&mut self, start: f32, note: f32, level: f32) {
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

/// The answer to it, higher
const ANSWER: Notes = &[
    (91.0, 1.5),
    (88.0, 0.5),
    (86.0, 1.0),
    (88.0, 1.0),
    (86.0, 0.5),
    (83.0, 0.5),
    (86.0, 1.0),
    (88.0, 1.5),
    (0.0, 0.5),
    (86.0, 0.5),
    (88.0, 0.5),
    (86.0, 0.5),
    (83.0, 0.5),
    (81.0, 1.0),
    (83.0, 1.0),
    (81.0, 0.5),
    (79.0, 0.5),
    (76.0, 0.5),
    (79.0, 0.5),
    (79.0, 1.0),
    (0.0, 1.0),
];

/// Plays the notes until the end.
fn each(notes: Notes, beat: f32, from: f32, seconds: f32, mut play: impl FnMut(f32, f32, f32)) {
    let mut now = from;
    for (note, beats) in notes {
        if now >= seconds {
            return;
        }
        if *note > 0.0 {
            play(now, *note, (beats * beat).min(seconds - now));
        }
        now += beats * beat;
    }
}

/// Drums, a bell and a bamboo flute. The flute rests now and then, and plays two lines in turn.
fn festival(beat: f32, seconds: f32, number: u32) -> Vec<f32> {
    let mut s = Sheet::new(seconds);
    let beats = (seconds / beat).ceil() as usize;
    for i in 0..beats {
        let t = i as f32 * beat;
        let (bar, i) = (i / 4, i % 4);
        s.drum(t, 72.0, 0.2, 0.75);
        if i == 2 {
            s.drum(t + beat * 0.5, 72.0, 0.14, 0.5);
        }
        // Don, doko, don, and the rim
        if i == 3 {
            s.drum(t + beat * 0.5, 105.0, 0.1, 0.5);
            s.noise(t + beat * 0.75, 0.015, 0.3, 0.35);
        }
        if bar % 4 == 3 && i >= 2 {
            // To the next line
            for k in [0.25, 0.75] {
                s.drum(t + beat * k, 125.0, 0.08, 0.35);
            }
        }
        for (k, loud) in [(0.0, 0.03), (0.5, 0.06), (0.75, 0.03)] {
            s.bell(t + beat * k, 96.0, loud);
        }
    }
    let lines = if number.is_multiple_of(2) {
        [FLUTE, ANSWER]
    } else {
        [ANSWER, FLUTE]
    };
    // Four bars of drums, then lines of four bars
    let mut now = if seconds > beat * 24.0 {
        beat * 4.0
    } else {
        0.0
    };
    for i in 0.. {
        if now >= seconds {
            break;
        }
        let line = lines[(i % 4) / 2];
        each(
            line,
            beat,
            now,
            seconds.min(now + 16.0 * beat),
            |t, n, long| {
                s.flute(t, n, long * 0.96, 0.2);
            },
        );
        now += beat * 16.0 + if i % 4 == 3 { beat * 8.0 } else { 0.0 };
    }
    s.out
}

impl Music {
    /// Makes music on this computer, without a file and without a license. It has an intro when there
    /// is time for one, a theme that comes back, a middle part and an ending at `seconds`. The first beat
    /// is at its start, so a dance that begins with it is on the beat.
    pub fn new(tune: Tune, bpm: f32, seconds: f32) -> Self {
        Self::variation(tune, bpm, seconds, 0)
    }

    /// [`Music::new`] with another melody for each `number`. The same number gives the same music.
    pub fn variation(tune: Tune, bpm: f32, seconds: f32, number: u32) -> Self {
        let beat = 60.0 / bpm.clamp(40.0, 220.0);
        let seconds = seconds.clamp(0.0, 3600.0);
        let out = super::band::compose(tune, beat, seconds, number)
            .unwrap_or_else(|| festival(beat, seconds, number));
        // As loud as can be without corners at the top
        let sum: f32 = out.iter().map(|v| v * v).sum();
        let mean = (sum / out.len().max(1) as f32).sqrt().max(1e-6);
        let by = 0.2 / mean;
        let samples = out.iter().enumerate().map(|(i, v)| {
            let t = i as f32 / RATE;
            0.9 * (v * by / 0.9).tanh() * ((seconds - t) / 0.8).clamp(0.0, 1.0)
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
            for (time, hard, wet) in self
                .play
                .actors
                .iter()
                .flat_map(|a| &a.bouts)
                .flat_map(super::whole::Bout::sounds)
            {
                if wet {
                    s.noise(time, 0.11, 0.55, hard);
                    s.noise(time + 0.06, 0.2, 0.75, 0.6 * hard);
                } else {
                    s.drum(time, 95.0, 0.03, hard);
                    s.noise(time, 0.02, 0.7, hard);
                }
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
