//! Music that is composed here: a form with an intro, themes and an ending, chords, a melody that
//! comes back, and a few instruments in a room.

use super::music::{Hiss, RATE, Sheet, Tune, pitch};
use std::f32::consts::TAU;

/// What plays the melody or the chords.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Voice {
    Piano,
    Strings,
    Lead,
    Bells,
    Pluck,
}

/// The rhythm below.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Drums {
    No,
    Pop,
    March,
    Pulse,
}

/// What makes a tune sound as it does.
struct Style {
    /// The steps of the scale over its first note, and that note
    scale: [i32; 7],
    key: i32,
    /// The beats of a bar
    bar: usize,
    /// A chord for each bar, as steps of the scale: of the theme, and of the middle part
    chords: [[i32; 8]; 2],
    melody: [Voice; 2],
    chord: Voice,
    drums: Drums,
    /// How much of the melody there is, `0..1`
    busy: f32,
    room: f32,
}

const MAJOR: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];

fn style(tune: Tune) -> Option<Style> {
    let base = Style {
        scale: MAJOR,
        key: 60,
        bar: 4,
        chords: [[0, 4, 5, 3, 0, 4, 3, 4], [5, 3, 0, 4, 5, 3, 1, 4]],
        melody: [Voice::Lead, Voice::Piano],
        chord: Voice::Pluck,
        drums: Drums::Pop,
        busy: 0.8,
        room: 0.12,
    };
    Some(match tune {
        Tune::Festival => return None,
        Tune::Pop => base,
        Tune::Waltz => Style {
            key: 65,
            bar: 3,
            chords: [[0, 5, 1, 4, 0, 3, 4, 0], [3, 0, 1, 4, 3, 0, 4, 0]],
            melody: [Voice::Bells, Voice::Piano],
            chord: Voice::Piano,
            drums: Drums::No,
            busy: 0.45,
            room: 0.22,
            ..base
        },
        Tune::Calm => Style {
            key: 62,
            chords: [[0, 5, 3, 4, 0, 2, 3, 4], [5, 2, 3, 0, 5, 1, 3, 4]],
            melody: [Voice::Piano, Voice::Piano],
            chord: Voice::Strings,
            drums: Drums::No,
            busy: 0.3,
            room: 0.3,
            ..base
        },
        Tune::Sad => Style {
            scale: MINOR,
            key: 57,
            chords: [[0, 5, 2, 6, 0, 3, 5, 4], [5, 6, 0, 0, 3, 0, 5, 4]],
            melody: [Voice::Piano, Voice::Strings],
            chord: Voice::Strings,
            drums: Drums::No,
            busy: 0.25,
            room: 0.34,
            ..base
        },
        Tune::Tense => Style {
            scale: MINOR,
            key: 50,
            chords: [[0, 0, 5, 5, 3, 3, 4, 4], [0, 1, 0, 1, 5, 5, 4, 4]],
            melody: [Voice::Strings, Voice::Strings],
            chord: Voice::Strings,
            drums: Drums::Pulse,
            busy: 0.12,
            room: 0.26,
            ..base
        },
        Tune::Brave => Style {
            scale: MINOR,
            key: 62,
            chords: [[0, 5, 6, 0, 0, 5, 3, 4], [2, 6, 0, 5, 3, 0, 5, 4]],
            melody: [Voice::Lead, Voice::Strings],
            chord: Voice::Strings,
            drums: Drums::March,
            busy: 0.65,
            room: 0.22,
            ..base
        },
    })
}

/// The part of the form in which a bar is.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Part {
    /// 0 for the theme and 1 for the middle part
    theme: usize,
    /// How many play: 0 only the chords, 3 all
    full: usize,
    /// The bar in the theme
    bar: usize,
    is_last: bool,
}

/// An intro, the theme, a middle part, the theme twice, as long as it goes on.
fn form(bars: usize) -> Vec<Part> {
    let intro = if bars >= 20 {
        4
    } else if bars >= 10 {
        2
    } else {
        0
    };
    (0..bars)
        .map(|i| {
            let is_last = i + 1 == bars && bars > 2;
            if i < intro {
                return Part {
                    theme: 0,
                    full: 0,
                    bar: i,
                    is_last,
                };
            }
            let i = i - intro;
            let (theme, full) = [(0, 2), (1, 3), (0, 3), (0, 1)][i / 8 % 4];
            Part {
                theme,
                full,
                bar: i % 8,
                is_last,
            }
        })
        .collect()
}

/// The rhythms of a bar in half beats, for four beats and for three: long and short notes.
const FOURS: [&[usize]; 7] = [
    &[2, 2, 2, 2],
    &[3, 1, 2, 2],
    &[3, 3, 2],
    &[2, 1, 1, 2, 2],
    &[1, 1, 2, 1, 1, 2],
    &[4, 2, 2],
    &[4, 4],
];
const THREES: [&[usize]; 5] = [&[2, 2, 2], &[4, 2], &[3, 1, 2], &[2, 1, 1, 2], &[6]];

impl Style {
    /// A note of the scale. Step 7 is an octave above step 0.
    fn note(&self, step: i32) -> f32 {
        let (octave, i) = (step.div_euclid(7), step.rem_euclid(7));
        (self.key + 12 * octave + self.scale[i as usize]) as f32
    }

    /// The step of the chord nearest to a step.
    fn in_chord(chord: i32, step: i32) -> i32 {
        let is_in = |s: i32| [0, 2, 4].contains(&(s - chord).rem_euclid(7));
        (0..4)
            .flat_map(|d| [step + d, step - d])
            .find(|s| is_in(*s))
            .unwrap_or(step)
    }

    /// The melody of a theme: for each bar its notes, as the start and the length in half beats, and the
    /// step. The second line begins as the first one and ends in another way.
    fn melody(&self, theme: usize, seed: u32) -> Vec<Vec<(usize, usize, i32)>> {
        let mut dice = Hiss(seed.wrapping_mul(2_654_435_761) ^ (theme as u32 * 77 + 5));
        let mut roll = |n: usize| (((dice.next() * 0.5 + 0.5) * n as f32) as usize).min(n - 1);
        let rhythms: Vec<&[usize]> = if self.bar == 3 {
            THREES.to_vec()
        } else {
            FOURS.to_vec()
        };
        // Calm music has long notes.
        let slow = |r: &&&[usize]| {
            let few = r.len() as f32 / self.bar as f32;
            (few - 0.45 - 0.75 * self.busy).abs() < 0.42
        };
        let fit: Vec<&[usize]> = rhythms.iter().filter(slow).copied().collect();
        let fit = if fit.is_empty() { rhythms } else { fit };
        let two = [fit[roll(fit.len())], fit[roll(fit.len())]];
        let middle = if theme == 0 { 5 } else { 8 };
        let mut step = middle + roll(3) as i32 - 1;
        let mut bars: Vec<Vec<(usize, usize, i32)>> = Vec::new();
        // The steps between the notes of the first two bars come back.
        let mut moves: Vec<i32> = Vec::new();
        for (bar, chord) in self.chords[theme].iter().enumerate() {
            let ends = bar % 4 == 3;
            let mut notes = Vec::new();
            let mut at = 0;
            let rhythm = two[bar % 2];
            for (i, long) in rhythm.iter().enumerate() {
                let k = (bar % 2) * 8 + i;
                if moves.len() <= k {
                    let far = [-2, -1, -1, 1, 1, 2, 3, -3][roll(8)];
                    moves.resize(k + 1, far);
                    moves[k] = far;
                }
                // Back to the middle before it goes too far
                let far = if (step + moves[k] - middle).abs() > 4 {
                    (middle - step).signum() * 2
                } else {
                    moves[k]
                };
                step += far;
                if at % 4 == 0 || *long >= 3 {
                    step = Self::in_chord(*chord, step);
                }
                if ends && i > 0 {
                    // The end of a line: one long note, and a breath
                    let to = if bar == 7 && theme == 0 {
                        Self::in_chord(0, step)
                    } else {
                        Self::in_chord(*chord, step)
                    };
                    notes.push((at, (self.bar * 2 - at).saturating_sub(1).max(1), to));
                    step = to;
                    break;
                }
                notes.push((at, *long, step));
                at += long;
            }
            bars.push(notes);
        }
        bars
    }
}

/// Plays a note with an instrument.
fn play(s: &mut Sheet, voice: Voice, start: f32, note: f32, long: f32, level: f32) {
    match voice {
        Voice::Piano => s.piano(start, note, long, level),
        Voice::Strings => s.bowed(start, note, long, level * 0.55),
        Voice::Lead => s.lead(start, note, long, level * 0.5),
        Voice::Bells => s.bell(start, note + 12.0, level * 0.75),
        Voice::Pluck => s.string(start, note, long.max(0.3), level),
    }
}

/// Composes and plays a tune, `None` for those that are written down elsewhere.
pub(super) fn compose(tune: Tune, beat: f32, seconds: f32, seed: u32) -> Option<Vec<f32>> {
    let style = style(tune)?;
    let bar = style.bar as f32 * beat;
    // The ending has a whole bar when there is room for it.
    let bars = ((seconds / bar - 0.3).ceil() as usize).max(1);
    let form = form(bars);
    let themes = [0, 1].map(|t| style.melody(t, seed));
    let (mut wet, mut dry) = (Sheet::new(seconds), Sheet::new(seconds));
    let mut last = [0, 2, 4];
    for (i, part) in form.iter().enumerate() {
        let start = i as f32 * bar;
        let chord = if part.is_last {
            0
        } else {
            style.chords[part.theme][part.bar]
        };
        // Each voice of the chord goes to the nearest note of the next one.
        let mut notes = [0, 2, 4].map(|k| {
            let near = |own: i32| (chord + k + 7 * own - last[1]).abs();
            let octave = (-2..=2).min_by_key(|o| near(*o)).unwrap_or(0);
            chord + k + 7 * octave
        });
        notes.sort_unstable();
        last = notes;
        let root = style.note(chord) - 24.0 + if chord > 4 { -12.0 } else { 0.0 };
        let hard = 0.75 + 0.1 * part.full as f32;
        let left = seconds - start;
        if part.is_last {
            // All together, and it rings.
            for n in notes {
                play(
                    &mut wet,
                    style.chord,
                    start,
                    style.note(n),
                    left.min(bar * 1.6),
                    0.16,
                );
                wet.piano(start, style.note(n), left.min(bar * 1.6), 0.12);
            }
            dry.bass(start, root, left.min(bar), 0.3);
            let end = style.note(Style::in_chord(0, 7));
            play(&mut wet, style.melody[0], start, end, left.min(bar), 0.2);
            if style.drums != Drums::No {
                dry.drum(start, 52.0, 0.2, 0.7);
                dry.noise(start, 0.35, 0.05, 0.14);
            }
            continue;
        }
        chords(&mut wet, &style, start, beat, notes, hard);
        bass(&mut dry, &style, start, beat, root, part.full);
        drums(
            &mut dry,
            &style,
            start,
            beat,
            *part,
            i + 1 < bars && form[i + 1].bar == 0,
        );
        if part.full > 0 {
            let voice = style.melody[usize::from(part.theme == 1)];
            for (at, long, step) in &themes[part.theme][part.bar] {
                let t = start + *at as f32 * beat * 0.5;
                let long = (*long as f32 * beat * 0.5 * 0.94).min(seconds - t);
                let loud = 0.2 * hard * if at % 4 == 0 { 1.1 } else { 0.92 };
                play(&mut wet, voice, t, style.note(*step), long, loud);
                // The last theme has a second voice below.
                if part.full == 3 && part.theme == 0 && at % 2 == 0 {
                    let below = Style::in_chord(chord, step - 2);
                    let voice = if voice == Voice::Bells {
                        Voice::Pluck
                    } else {
                        Voice::Strings
                    };
                    play(&mut wet, voice, t, style.note(below), long, 0.45 * loud);
                }
            }
        }
        if part.full == 3 && tune != Tune::Tense {
            // High strings over the full parts
            let high = style.note(notes[2] + 7);
            wet.bowed(start, high, bar.min(left), 0.035);
        }
    }
    let mut out = wet.out;
    room(&mut out, style.room);
    for (a, b) in out.iter_mut().zip(&dry.out) {
        *a += b;
    }
    Some(out)
}

fn chords(s: &mut Sheet, style: &Style, start: f32, beat: f32, notes: [i32; 3], hard: f32) {
    let bar = style.bar as f32 * beat;
    match style.chord {
        Voice::Strings => {
            for n in notes {
                s.bowed(start, style.note(n), bar * 1.08, 0.075 * hard);
            }
            if style.drums == Drums::No {
                // Broken chords below the melody
                for (k, i) in [0, 1, 2, 1]
                    .into_iter()
                    .cycle()
                    .take(style.bar * 2)
                    .enumerate()
                {
                    let t = start + k as f32 * beat * 0.5;
                    let own = style.note(notes[i]);
                    s.piano(t, own, beat * 1.6, 0.075 * hard);
                }
            }
        }
        voice if style.bar == 3 => {
            for k in 1..3 {
                for n in notes {
                    let t = start + k as f32 * beat;
                    play(s, voice, t, style.note(n), beat * 0.7, 0.085 * hard);
                }
            }
        }
        voice => {
            // Before and after the beats
            for (at, loud) in [(0.0, 1.0), (1.5, 0.8), (2.5, 0.9), (3.5, 0.6)] {
                for (k, n) in notes.into_iter().enumerate() {
                    let t = start + at * beat + k as f32 * 0.008;
                    play(s, voice, t, style.note(n), 0.4, 0.17 * hard * loud);
                }
            }
        }
    }
}

fn bass(s: &mut Sheet, style: &Style, start: f32, beat: f32, root: f32, full: usize) {
    let bar = style.bar as f32 * beat;
    let fifth = root + 7.0;
    match style.drums {
        Drums::Pop if full > 0 => {
            for (at, note, long) in [
                (0.0, root, 0.9),
                (1.5, root, 0.4),
                (2.0, root + 12.0, 0.45),
                (2.5, root, 0.4),
                (3.0, fifth, 0.45),
                (3.5, root + 12.0, 0.4),
            ] {
                s.bass(start + at * beat, note, long * beat, 0.3);
            }
        }
        Drums::Pulse => {
            // Low notes that do not stop
            for k in 0..8 {
                let loud = if k % 4 == 0 { 0.3 } else { 0.18 };
                s.bass(start + k as f32 * beat * 0.5, root, beat * 0.34, loud);
            }
        }
        Drums::March if full > 0 => {
            for (at, note) in [
                (0.0, root),
                (1.0, root),
                (1.5, root),
                (2.0, fifth),
                (3.0, root),
            ] {
                s.bass(start + at * beat, note, beat * 0.45, 0.28);
            }
        }
        _ if style.bar == 3 => s.bass(start, root + 12.0, beat * 1.1, 0.26),
        _ => s.bass(start, root + 12.0, bar * 0.95, 0.17),
    }
}

fn drums(s: &mut Sheet, style: &Style, start: f32, beat: f32, part: Part, fills: bool) {
    let at = |b: f32| start + b * beat;
    match style.drums {
        Drums::No => {}
        Drums::Pop => {
            for b in 0..4 {
                let b = b as f32;
                s.drum(at(b), 52.0, 0.12, 0.7);
                if part.full > 0 {
                    s.noise(at(b + 0.5), 0.018, 0.0, 0.1);
                    s.noise(at(b), 0.01, 0.0, 0.05);
                }
            }
            if part.full > 1 {
                s.drum(at(2.5), 52.0, 0.1, 0.45);
            }
            for b in [1.0, 3.0] {
                for late in [0.0, 0.011, 0.023] {
                    s.noise(at(b) + late, 0.03, 0.15, 0.22);
                }
            }
            if fills {
                for (k, low) in [170.0, 150.0, 125.0, 100.0].into_iter().enumerate() {
                    s.drum(at(3.0 + 0.25 * k as f32), low, 0.08, 0.35);
                }
            } else if part.bar == 0 && part.full > 0 {
                s.noise(start, 0.3, 0.02, 0.1);
            }
        }
        Drums::March => {
            for (b, low, hard) in [
                (0.0, 60.0, 0.75),
                (1.0, 95.0, 0.35),
                (1.5, 95.0, 0.3),
                (2.0, 60.0, 0.6),
                (3.0, 95.0, 0.4),
            ] {
                if part.full > 0 || low < 90.0 {
                    s.drum(at(b), low, 0.16, hard);
                }
            }
            if part.full > 0 {
                for b in [1.0, 2.75, 3.0] {
                    s.noise(at(b), 0.04, 0.2, 0.16);
                }
            }
            if fills {
                for k in 0..6 {
                    s.noise(at(2.5 + 0.25 * k as f32), 0.03, 0.2, 0.05 + 0.03 * k as f32);
                }
            }
        }
        Drums::Pulse => {
            // As a heart
            s.drum(at(0.0), 45.0, 0.2, 0.6);
            s.drum(at(0.5), 45.0, 0.16, 0.38);
            if part.full > 1 {
                for k in 0..16 {
                    let loud = if k % 4 == 2 { 0.05 } else { 0.025 };
                    s.noise(at(k as f32 * 0.25), 0.012, 0.0, loud);
                }
            }
        }
    }
}

/// The sound of a room: combs and all-passes (Schroeder 1962).
fn room(out: &mut [f32], wet: f32) {
    let dry = out.to_vec();
    let mut sum = vec![0.0f32; out.len()];
    for (size, keep) in [(1687, 0.80), (1601, 0.81), (2053, 0.77), (2251, 0.75)] {
        let mut line = vec![0.0f32; size];
        let mut low = 0.0;
        for (i, v) in dry.iter().enumerate() {
            let k = i % size;
            let back = line[k];
            // Walls take the high tones first.
            low += (back - low) * 0.55;
            line[k] = v + low * keep;
            sum[i] += back * 0.25;
        }
    }
    for size in [347, 113] {
        let mut line = vec![0.0f32; size];
        for (i, v) in sum.iter_mut().enumerate() {
            let k = i % size;
            let back = line[k];
            let own = *v + back * 0.7;
            line[k] = own;
            *v = back - own * 0.7;
        }
    }
    for (a, b) in out.iter_mut().zip(&sum) {
        *a += b * wet * 2.2;
    }
}

impl Sheet {
    /// A piano: tones that die away, the high ones first, and are a bit too high.
    fn piano(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let f = pitch(note);
        let slow = (2.6 * (-(note - 48.0) / 30.0).exp()).clamp(0.35, 3.2);
        let parts: Vec<(f32, f32, f32)> = (1..=8)
            .map(|k| {
                let k = k as f32;
                let high = f * k * (1.0 + 0.0004 * k * k).sqrt();
                (high, 1.0 / k.powf(1.35), slow / k.powf(0.7))
            })
            .filter(|p| p.0 < 12_000.0)
            .collect();
        let mut hiss = Hiss(start.to_bits() ^ note.to_bits());
        let held = long.max(0.05);
        self.add(start, held + 0.3, |t| {
            let sum: f32 = (parts.iter())
                .map(|(f, a, d)| a * (TAU * f * t).sin() * (-t / d).exp())
                .sum();
            // The damper
            let off = if t > held {
                (-(t - held) / 0.07).exp()
            } else {
                1.0
            };
            level * off * (sum + 0.12 * hiss.next() * (-t * 220.0).exp()) * (t / 0.003).min(1.0)
        });
    }

    /// Several violins: three saws that are not quite equal, soft and dark.
    fn bowed(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let f = pitch(note);
        let mut phases = [0.13f32, 0.47, 0.81];
        let mut low = [0.0f32; 2];
        let bright = 1.0 - (-TAU * (f * 3.2).min(5200.0) / RATE).exp();
        let soft = (long * 0.3).clamp(0.05, 0.35);
        self.add(start, long, |t| {
            let wave = 0.0035 * (TAU * 5.1 * t).sin() * (t / 0.5).min(1.0);
            let mut v = 0.0;
            for (p, off) in phases.iter_mut().zip([0.9972f32, 1.0, 1.0031]) {
                *p = (*p + f * off * (1.0 + wave) / RATE).fract();
                v += *p * 2.0 - 1.0;
            }
            low[0] += (v - low[0]) * bright;
            low[1] += (low[0] - low[1]) * bright;
            let near = (t / soft).min((long - t) / soft).clamp(0.0, 1.0);
            level * low[1] * near * near * (3.0 - 2.0 * near)
        });
    }

    /// A synthesizer with a tone between a flute and a clarinet.
    fn lead(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let f = pitch(note);
        let mut phase = 0.0;
        self.add(start, long, |t| {
            let wave = 0.005 * (TAU * 5.6 * t).sin() * ((t - 0.15) / 0.3).clamp(0.0, 1.0);
            phase += TAU * f * (1.0 + wave) / RATE;
            let tone = phase.sin()
                + 0.4 * (3.0 * phase).sin()
                + 0.18 * (5.0 * phase).sin()
                + 0.12 * (2.0 * phase).sin();
            let near = (t / 0.012).min((long - t) / 0.05).clamp(0.0, 1.0);
            level * tone * near * (0.72 + 0.28 * (-t * 5.0).exp())
        });
    }

    /// A bass guitar.
    fn bass(&mut self, start: f32, note: f32, long: f32, level: f32) {
        let f = pitch(note.max(26.0));
        self.add(start, long + 0.05, |t| {
            let tone = (TAU * f * t).sin()
                + 0.55 * (TAU * 2.0 * f * t).sin() * (-t * 3.0).exp()
                + 0.3 * (TAU * 3.0 * f * t).sin() * (-t * 6.0).exp()
                + 0.15 * (TAU * 5.0 * f * t).sin() * (-t * 14.0).exp();
            let near = (t / 0.006).min((long + 0.05 - t) / 0.05).clamp(0.0, 1.0);
            level * tone * near * (-t * 0.9).exp()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn melodies_fit_their_chords_and_bars() {
        for tune in [
            Tune::Pop,
            Tune::Waltz,
            Tune::Calm,
            Tune::Sad,
            Tune::Tense,
            Tune::Brave,
        ] {
            let style = style(tune).unwrap();
            for seed in 0..20 {
                for theme in 0..2 {
                    let bars = style.melody(theme, seed);
                    assert_eq!(bars.len(), 8);
                    for (bar, notes) in bars.iter().enumerate() {
                        let mut end = 0;
                        assert_ne!(notes.len(), 0);
                        for (at, long, step) in notes {
                            assert_eq!(*at, end, "{tune:?} {seed} bar {bar}");
                            end = at + long;
                            assert!((-1..=14).contains(step), "{tune:?} {seed}: {step}");
                        }
                        assert!(end <= style.bar * 2);
                        let chord = style.chords[theme][bar];
                        let is_end = bar == 7 && theme == 0 && notes.len() == 1;
                        let first = notes[0].2;
                        assert!(is_end || Style::in_chord(chord, first) == first);
                    }
                }
                let (a, b) = (style.melody(0, seed), style.melody(0, seed + 1));
                assert!(a != b || seed > 0, "{tune:?}");
            }
        }
    }

    #[test]
    fn a_form_begins_with_little_and_ends() {
        let all = form(40);
        assert_eq!(all[0].full, 0);
        assert!(all.iter().any(|p| p.full == 3 && p.theme == 1));
        assert!(all[39].is_last && !all[38].is_last);
        assert_eq!(form(4)[0].full, 2);
    }
}
