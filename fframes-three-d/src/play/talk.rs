//! Lines with their sound: mouths, heads that move with the voice, listeners who nod, cuts between
//! the speakers, subtitles and the voice track.

use std::fmt::Write;
use std::sync::Arc;

use super::{Film, Look, Play, Role, Shot};
use crate::LipSync;

/// Why a sound cannot be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundError {
    /// It is not a WAV file.
    NoWav,
    /// The samples are packed in a way that is not supported: only PCM of 8 to 32 bits and floats are.
    Packed,
}

impl std::fmt::Display for SoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoWav => "not a WAV file",
            Self::Packed => "a packed WAV file: convert it to 16 bit PCM",
        })
    }
}

impl std::error::Error for SoundError {}

/// What someone says: the text for the subtitles and the voice.
#[derive(Debug, Clone)]
pub struct Line {
    text: String,
    samples: Arc<[f32]>,
    rate: u32,
    lips: Arc<LipSync>,
    /// Where the voice is strong, and how strong, `0..1`
    beats: Vec<(f32, f32)>,
    /// Where it is quiet for a moment
    pauses: Vec<f32>,
}

/// The loudness of a voice is looked at so many times in a second.
const LOOKS: f32 = 50.0;

impl Line {
    /// A line from the samples of one channel. Silence at its end is cut off.
    pub fn new(text: &str, samples: &[f32], rate: u32) -> Self {
        let rate = rate.max(1);
        // Many voices end with silence, which would hold the subtitle and the next one up.
        let top = samples.iter().fold(0f32, |t, v| t.max(v.abs()));
        let end = samples.iter().rposition(|v| v.abs() > top * 0.01);
        let end = end.map_or(samples.len(), |i| i + 1 + rate as usize / 20);
        let samples = &samples[..end.min(samples.len())];
        let (beats, pauses) = melody(samples, rate);
        Self {
            text: text.to_owned(),
            lips: Arc::new(LipSync::from_audio(samples, rate)),
            samples: samples.into(),
            rate,
            beats,
            pauses,
        }
    }

    /// A line from a WAV file. Its channels are mixed into one.
    pub fn from_wav(text: &str, bytes: &[u8]) -> Result<Self, SoundError> {
        let (samples, rate) = read_wav(bytes)?;
        Ok(Self::new(text, &samples, rate))
    }

    /// Moves the mouth by the times of the sounds instead of by listening, which is more exact. See
    /// [`LipSync::from_sounds`].
    pub fn sounds<S: AsRef<str>>(
        mut self,
        sounds: impl IntoIterator<Item = (S, f32, f32)>,
    ) -> Self {
        self.lips = Arc::new(LipSync::from_sounds(sounds));
        self
    }

    /// The length of the voice.
    pub fn seconds(&self) -> f32 {
        self.samples.len() as f32 / self.rate as f32
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// A line in a play.
#[derive(Debug, Clone)]
pub(super) struct Said {
    /// `None` for a voice that nobody is seen with
    pub role: Option<Role>,
    pub to: Option<Role>,
    pub start: f32,
    pub line: Line,
}

impl Said {
    pub fn end(&self) -> f32 {
        self.start + self.line.seconds()
    }
}

/// A text at the lower side of the picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Subtitle {
    pub start: f32,
    pub end: f32,
    /// Who says it, empty for a narrator.
    pub name: String,
    pub text: String,
}

/// Finds the strong moments and the pauses of a voice.
fn melody(samples: &[f32], rate: u32) -> (Vec<(f32, f32)>, Vec<f32>) {
    let size = (rate as f32 / LOOKS).max(1.0) as usize;
    let loud: Vec<f32> = (samples.chunks(size))
        .map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32).sqrt())
        .collect();
    // A tenth of a second around each moment
    let smooth: Vec<f32> = (0..loud.len())
        .map(|i| {
            let near = &loud[i.saturating_sub(3)..(i + 4).min(loud.len())];
            near.iter().sum::<f32>() / near.len() as f32
        })
        .collect();
    let top = smooth.iter().copied().fold(0.0, f32::max);
    if top < 1e-4 {
        return (Vec::new(), Vec::new());
    }
    let voiced: Vec<f32> = smooth.iter().copied().filter(|v| *v > top * 0.1).collect();
    let mean = voiced.iter().sum::<f32>() / voiced.len().max(1) as f32;
    let mut beats: Vec<(f32, f32)> = Vec::new();
    for i in 1..smooth.len().saturating_sub(1) {
        let v = smooth[i];
        if v < mean * 1.15 || v < smooth[i - 1] || v <= smooth[i + 1] {
            continue;
        }
        let (at, strong) = (i as f32 / LOOKS, v / top);
        match beats.last_mut() {
            Some(last) if at - last.0 < 0.5 => {
                if strong > last.1 {
                    *last = (at, strong);
                }
            }
            _ => beats.push((at, strong)),
        }
    }
    let mut pauses = Vec::new();
    let mut quiet = 0;
    for (i, v) in smooth.iter().enumerate() {
        quiet = if *v < top * 0.06 { quiet + 1 } else { 0 };
        // A fifth of a second, after the voice has begun
        if quiet == 10 && i > 30 {
            pauses.push(i as f32 / LOOKS);
        }
    }
    (beats, pauses)
}

pub(super) fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32), SoundError> {
    if bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err(SoundError::NoWav);
    }
    let word = |at: usize| {
        let b = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let half = |at: usize| {
        let b = bytes.get(at..at + 2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    };
    let mut format = None;
    let mut at = 12;
    while let (Some(name), Some(size)) = (bytes.get(at..at + 4), word(at + 4)) {
        let start = at + 8;
        let end = start.saturating_add(size as usize).min(bytes.len());
        if name == b"fmt " {
            let read = || {
                let mut kind = half(start)?;
                if kind == 0xFFFE {
                    kind = half(start + 24)?;
                }
                Some((kind, half(start + 2)?, word(start + 4)?, half(start + 14)?))
            };
            format = Some(read().ok_or(SoundError::NoWav)?);
        } else if name == b"data" {
            let (kind, channels, rate, bits) = format.ok_or(SoundError::NoWav)?;
            let wide = usize::from(bits / 8);
            let data = &bytes[start..end];
            let one = |b: &[u8]| match (kind, bits) {
                (1, 8) => Some((f32::from(b[0]) - 128.0) / 128.0),
                (1, 16) => Some(f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0),
                (1, 24) => {
                    Some((i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0)
                }
                (1, 32) => {
                    Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0)
                }
                (3, 32) => Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                _ => None,
            };
            if wide == 0 || channels == 0 || rate == 0 {
                return Err(SoundError::NoWav);
            }
            let frame = wide * usize::from(channels);
            let samples: Option<Vec<f32>> = (data.chunks_exact(frame))
                .map(|f| {
                    let sum: Option<f32> = f.chunks_exact(wide).map(one).sum();
                    sum.map(|s| s / f32::from(channels))
                })
                .collect();
            return Ok((samples.ok_or(SoundError::Packed)?, rate));
        }
        at = start.saturating_add(size as usize + (size as usize & 1));
    }
    Err(SoundError::NoWav)
}

impl Play {
    /// Says a line and returns when it ends. The mouth moves with the voice and the head with its
    /// strong moments. The speaker looks at the one who spoke before, all others look at the speaker,
    /// and nod in the pauses. Call [`Play::look`] afterwards for something else.
    pub fn say(&mut self, role: Role, time: f32, line: &Line) -> f32 {
        let others = || (0..self.actors.len()).map(Role).filter(|r| *r != role);
        let before = (self.lines.iter().rev()).find_map(|s| s.role.filter(|r| *r != role));
        let to = before.or_else(|| others().next());
        self.say_to(role, to, time, line)
    }

    /// [`Play::say`] to someone, or to nobody: a thought.
    pub fn say_to(&mut self, role: Role, to: Option<Role>, time: f32, line: &Line) -> f32 {
        // Nobody says two things at the same time.
        let own = self.lines.iter().filter(|s| s.role == Some(role));
        let time = own.map(|s| s.end() + 0.1).fold(time.max(0.0), f32::max);
        let said = Said {
            role: Some(role),
            to,
            start: time,
            line: line.clone(),
        };
        let end = said.end();
        if let Some(to) = to {
            self.look(role, (time - 0.15).max(0.0), Look::Role(to));
            for other in (0..self.actors.len()).map(Role).filter(|r| *r != role) {
                self.look(other, time + 0.2, Look::Role(role));
            }
            let mut last = time;
            for pause in line.pauses.iter().map(|p| time + p).chain([end + 0.1]) {
                if pause - last > 1.6 {
                    self.actor(to).beats.push((pause + 0.12, 0.17, 0.32));
                    last = pause;
                }
            }
        }
        let actor = self.actor(role);
        let strong = |(at, s): &(f32, f32)| (time + at, 0.075 * s * s, 0.24);
        actor.beats.extend(line.beats.iter().map(strong));
        actor.lips.push((time, end, line.lips.clone()));
        self.add_line(said);
        end
    }

    /// Lines one after the other, with the short gaps of a conversation.
    pub fn talk(&mut self, time: f32, lines: &[(Role, &Line)]) -> f32 {
        let mut now = time;
        for (role, line) in lines {
            now = self.say(*role, now, line) + 0.35;
        }
        if lines.is_empty() { time } else { now - 0.35 }
    }

    /// The voice of someone who is not seen.
    pub fn narrate(&mut self, time: f32, line: &Line) -> f32 {
        let said = Said {
            role: None,
            to: None,
            start: time.max(0.0),
            line: line.clone(),
        };
        let end = said.end();
        self.add_line(said);
        end
    }

    fn add_line(&mut self, said: Said) {
        let i = self.lines.partition_point(|s| s.start <= said.start);
        self.lines.insert(i, said);
    }

    /// The times in which someone walks, turns, sits down or stands up.
    pub(super) fn moves(&self) -> Vec<(f32, f32)> {
        let mut all: Vec<(f32, f32)> = (self.actors.iter())
            .flat_map(|a| {
                let sits = a.postures.iter().map(|p| (p.0, p.1));
                let bouts = a.bouts.iter().filter(|b| b.end < f32::MAX);
                let bouts = bouts.map(|b| (b.start, b.end));
                a.way.moves().into_iter().chain(sits).chain(bouts)
            })
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut joined: Vec<(f32, f32)> = Vec::new();
        for (start, end) in all {
            match joined.last_mut() {
                Some(last) if start - last.1 < 1.8 => last.1 = last.1.max(end),
                _ => joined.push((start, end)),
            }
        }
        joined
    }

    /// Cuts the film by who speaks: a wide shot first, then the speakers, sometimes the listener, and
    /// both again at the end. While someone walks or sits down, it shows all of them.
    /// No shot is shorter than 1.5 s. Your own cuts stay, and hold for at least 3 s: use them for what
    /// this does not know, such as a wave, a cup or a ball. Call it last.
    pub fn direct(&mut self) {
        const SHORT: f32 = 1.5;
        let mut plan: Vec<(f32, Shot)> = vec![(0.0, Shot::Wide)];
        let mut before: Option<Role> = None;
        let mut turns = 0;
        let moves = self.moves();
        for (i, said) in self.lines.iter().enumerate() {
            let Some(role) = said.role else { continue };
            // The picture is there a moment before the voice.
            let start = (said.start - 0.2).max(0.0);
            let shot = match said.to {
                Some(to) if before.is_none() => Shot::Two(role, to),
                Some(to) if before != Some(role) => {
                    turns += 1;
                    if turns % 2 == 1 {
                        Shot::Over(to, role)
                    } else {
                        Shot::Close(role)
                    }
                }
                None => Shot::Close(role),
                _ => continue,
            };
            before = Some(role);
            plan.push((start, shot));
            // How the other one takes it
            if let Some(to) = said.to
                && said.line.seconds() > 5.0
            {
                let at = said.start + said.line.seconds() * 0.55;
                plan.push((at, Shot::Close(to)));
                plan.push((at + 1.7, Shot::Medium(role)));
            }
            if i + 1 == self.lines.len()
                && let Some(to) = said.to
            {
                plan.push((said.end() + 0.5, Shot::Two(role, to)));
            }
        }
        // Moves are seen from far away, and after them the two who speak.
        for (start, end) in &moves {
            let start = (start - 0.3).max(0.0);
            let during = |t: f32| (start..end - 0.2).contains(&t);
            let after = plan.iter().rev().find(|c| during(c.0)).map(|c| c.1.clone());
            plan.retain(|c| !during(c.0));
            plan.push((start, Shot::Wide));
            let ends = plan.iter().any(|c| (end - 0.2..end + SHORT).contains(&c.0));
            let speakers = self.lines.iter().find_map(|s| s.role.zip(s.to));
            let all = after.or(speakers.map(|(a, b)| Shot::Two(a, b)));
            if let (false, Some(shot)) = (ends, all) {
                plan.push((end + 0.3, shot));
            }
        }
        plan.sort_by(|a, b| a.0.total_cmp(&b.0));
        let fixed = self.cuts.clone();
        let mut last = f32::NEG_INFINITY;
        for (time, shot) in plan {
            let is_near = |t: f32| (t - time).abs() < SHORT;
            let holds = |t: f32| (0.0..3.0).contains(&(time - t));
            if time - last < SHORT || fixed.iter().any(|c| is_near(c.0) || holds(c.0)) {
                continue;
            }
            last = time;
            self.directed = Some(time);
            self.cut(time, shot);
        }
    }
}

impl Film {
    /// All subtitles in the order of time. Long lines come in parts of up to two rows, cut where
    /// sentences and phrases end.
    pub fn subtitles(&self) -> Vec<Subtitle> {
        let skip = self.play.skip;
        let mut all = self.spoken();
        all.retain(|s| s.end > skip);
        for s in &mut all {
            (s.start, s.end) = ((s.start - skip).max(0.0), s.end - skip);
        }
        all
    }

    /// The same with the times of the play.
    pub(super) fn spoken(&self) -> Vec<Subtitle> {
        let mut all: Vec<Subtitle> = Vec::new();
        for said in &self.play.lines {
            let name = (said.role).map_or(String::new(), |r| self.play.actors[r.0].name.clone());
            let parts = phrases(&said.line.text);
            let whole: f32 = parts.iter().map(|p| width(p)).sum::<f32>().max(1.0);
            let mut start = said.start;
            for part in parts {
                let end = start + said.line.seconds() * width(&part) / whole;
                all.push(Subtitle {
                    start,
                    end,
                    name: name.clone(),
                    text: part,
                });
                start = end;
            }
        }
        // The last words stay a moment, unless someone else speaks.
        for i in 0..all.len() {
            let next = all.get(i + 1).map_or(f32::INFINITY, |s| s.start);
            all[i].end = (all[i].end + 0.3).min(next.max(all[i].end));
        }
        all
    }

    /// The subtitle at a time. Of two people who speak at once it is the one who began later.
    pub fn subtitle(&self, time: f32) -> Option<Subtitle> {
        let mut all = self.subtitles().into_iter().rev();
        all.find(|s| (s.start..s.end).contains(&time))
    }

    /// The subtitles as a `WebVTT` file.
    pub fn vtt(&self) -> String {
        let clock = |t: f32| {
            let ms = (t * 1000.0).round() as u32;
            let (h, m, s) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
            format!("{h:02}:{m:02}:{s:02}.{:03}", ms % 1000)
        };
        let mut text = String::from("WEBVTT\n");
        for s in self.subtitles() {
            let voice = if s.name.is_empty() {
                String::new()
            } else {
                format!("<v {}>", s.name)
            };
            // Writing to a string does not fail.
            let _ = write!(
                text,
                "\n{} --> {}\n{voice}{}\n",
                clock(s.start),
                clock(s.end),
                s.text
            );
        }
        text
    }

    /// All voices of the film with its [`Play::music`] and [`Play::noises`], as a WAV file of one channel
    /// with 16 bits. Write it into a folder that fframes reads the sounds from.
    pub fn wav(&self) -> Vec<u8> {
        const RATE: u32 = 48_000;
        let mut mix = vec![0f32; (self.seconds * RATE as f32).ceil() as usize];
        for said in &self.play.lines {
            let line = &said.line;
            let first = (said.start * RATE as f32) as usize;
            let step = f64::from(line.rate) / f64::from(RATE);
            let count = (line.samples.len() as f64 / step) as usize;
            for (i, out) in mix.iter_mut().skip(first).take(count).enumerate() {
                let at = i as f64 * step;
                let k = at as usize;
                let a = line.samples[k];
                let b = line.samples.get(k + 1).copied().unwrap_or(0.0);
                *out += a + (b - a) * at.fract() as f32;
            }
        }
        self.mix(&mut mix);
        let first = (self.play.skip * RATE as f32) as usize;
        mix.drain(..first.min(mix.len()));
        let top = mix.iter().fold(0f32, |t, v| t.max(v.abs())).max(1.0);
        let size = mix.len() as u32 * 2;
        let mut wav = Vec::with_capacity(44 + size as usize);
        wav.extend(b"RIFF");
        wav.extend((36 + size).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(1u16.to_le_bytes());
        wav.extend(RATE.to_le_bytes());
        wav.extend((RATE * 2).to_le_bytes());
        wav.extend(2u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend(size.to_le_bytes());
        for v in mix {
            wav.extend(((v / top * 32767.0) as i16).to_le_bytes());
        }
        wav
    }
}

/// The width of a text in Japanese letters. Latin ones are half as wide.
pub(super) fn width(text: &str) -> f32 {
    text.chars()
        .map(|c| if c.is_ascii() { 0.5 } else { 1.0 })
        .sum()
}

/// Two rows of a subtitle.
const MOST: f32 = 40.0;

/// Cuts a text into parts that fit, at the ends of sentences, then of phrases, then of words.
fn phrases(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = text.trim();
    while width(rest) > MOST {
        let mut best: Option<(u8, usize)> = None;
        let mut wide = 0.0;
        for (i, c) in rest.char_indices() {
            wide += if c.is_ascii() { 0.5 } else { 1.0 };
            if wide > MOST {
                break;
            }
            let good = match c {
                '。' | '！' | '？' | '.' | '!' | '?' => 3,
                '、' | ',' | ';' | ':' | '，' | '；' => 2,
                ' ' => 1,
                _ => 0,
            };
            // A later end is better, and a very short part is not good.
            if best.is_none_or(|b| good >= b.0) && (good == 0 || wide > MOST * 0.25) {
                best = Some((good, i + c.len_utf8()));
            }
        }
        let cut = best.map_or(rest.len(), |b| b.1);
        parts.push(rest[..cut].trim().to_owned());
        rest = rest[cut..].trim_start();
    }
    if !rest.is_empty() {
        parts.push(rest.to_owned());
    }
    parts
}
