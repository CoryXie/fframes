//! Readings above the text (furigana, pinyin), written inline as `[雨宿|あまやど]り`.

use crate::text::ResolvedFont;

/// A part of a laid out line: plain text, or a base with its reading above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RubyRun {
    pub text: String,
    /// Left edge of `text` in pixels from the start of the line or caption token.
    pub x: usize,
    /// The reading and its left edge, measured like `x`.
    pub reading: Option<(String, usize)>,
}

/// The base and the reading of the markup that `text` starts with, and its length in bytes.
/// Anything that is not complete markup stays ordinary text.
pub(crate) fn markup(text: &str) -> Option<(&str, &str, usize)> {
    let inside = text.strip_prefix('[')?;
    let inside = &inside[..inside.find(']')?];
    let (base, reading) = inside.split_once('|')?;
    let valid = |part: &str| {
        !part.is_empty() && !part.contains(|c: char| matches!(c, '[' | '|') || c.is_whitespace())
    };
    (valid(base) && valid(reading)).then_some((base, reading, inside.len() + 2))
}

/// Splits `text` into plain parts and bases with a reading.
fn runs(text: &str) -> Vec<(&str, Option<&str>)> {
    let mut runs = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(next) = text[at..].find('[') {
        at += next;
        let Some((base, reading, length)) = markup(&text[at..]) else {
            at += 1;
            continue;
        };
        if start < at {
            runs.push((&text[start..at], None));
        }
        runs.push((base, Some(reading)));
        at += length;
        start = at;
    }
    if start < text.len() {
        runs.push((&text[start..], None));
    }
    runs
}

/// Measures text that may contain readings. Without a reading size, markup is plain text.
pub(crate) struct RubyFont<'f, 'a> {
    font: &'f ResolvedFont<'a>,
    reading_size: Option<usize>,
}

impl<'f, 'a> RubyFont<'f, 'a> {
    pub(crate) fn new(font: &'f ResolvedFont<'a>, reading_size: Option<usize>) -> Self {
        Self { font, reading_size }
    }

    pub(crate) fn width(&self, text: &str) -> usize {
        match self.reading_size {
            Some(size) if text.contains('[') => runs(text)
                .into_iter()
                .map(|(base, reading)| self.run_widths(base, reading, size).0)
                .sum(),
            _ => self.font.text_width(text),
        }
    }

    /// The runs of `text` from left to right, or none without a reading size.
    pub(crate) fn lay_out(&self, text: &str) -> Vec<RubyRun> {
        let Some(size) = self.reading_size else {
            return Vec::new();
        };
        let mut left = 0;
        runs(text)
            .into_iter()
            .map(|(base, reading)| {
                let (width, base_width, reading_width) = self.run_widths(base, reading, size);
                let run = RubyRun {
                    text: base.to_owned(),
                    x: left + (width - base_width) / 2,
                    reading: reading
                        .map(|reading| (reading.to_owned(), left + (width - reading_width) / 2)),
                };
                left += width;
                run
            })
            .collect()
    }

    /// Width of the run, its base and its reading. The wider one sets the width of the run,
    /// so neighbouring readings never touch.
    fn run_widths(&self, base: &str, reading: Option<&str>, size: usize) -> (usize, usize, usize) {
        let base = self.font.text_width(base);
        let reading = reading.map_or(0, |reading| self.font.text_width_at(reading, size));
        (base.max(reading), base, reading)
    }
}

/// The font size of readings for text of `font_size`.
pub(crate) fn reading_size(font_size: usize, scale: f32) -> usize {
    ((font_size as f32 * scale).round() as usize).max(1)
}

/// Extra height a line needs for its readings.
pub(crate) fn reading_height(reading_size: usize) -> f32 {
    reading_size as f32 * 1.1
}

/// Distance between the baselines of the text and its reading: above the tallest kanji.
pub(crate) fn reading_rise(font_size: usize, reading_size: usize) -> f32 {
    font_size as f32 * 0.88 + reading_size as f32 * 0.2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markup_is_split_into_bases_and_readings() {
        assert_eq!(
            runs("駅で[雨宿|あまやど]りを"),
            [("駅で", None), ("雨宿", Some("あまやど")), ("りを", None)]
        );
    }

    #[test]
    fn incomplete_markup_stays_text() {
        for text in [
            "[雨宿]",
            "[雨宿|]",
            "[|あめ]",
            "[雨|あめ",
            "a[0] | b",
            "[a b|c]",
        ] {
            assert_eq!(runs(text), [(text, None)], "{text}");
        }
        assert_eq!(runs("[[雨|あめ]"), [("[", None), ("雨", Some("あめ"))]);
    }
}
