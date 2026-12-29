//! Readings above the text (furigana, pinyin), written inline as `[雨宿|あまやど]り`. A
//! reading wider than its base hangs over neighbouring text that has no reading itself.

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
    let valid = |part: &str| !part.trim().is_empty() && !part.contains(['[', '|', '\n']);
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
            Some(size) if text.contains('[') => self.place(text, size).1,
            _ => self.font.text_width(text),
        }
    }

    /// The runs of `text` from left to right, or none without a reading size.
    pub(crate) fn lay_out(&self, text: &str) -> Vec<RubyRun> {
        self.reading_size
            .map_or_else(Vec::new, |size| self.place(text, size).0)
    }

    /// Places the runs of `text` and returns the width of all of them together.
    fn place(&self, text: &str, size: usize) -> (Vec<RubyRun>, usize) {
        let runs = runs(text);
        // How far a reading may hang over the plain text at `index`: by one character of the
        // reading (JIS X 4051). Readings on both sides of the text stay half of one apart.
        let room = |index: Option<usize>| match index.and_then(|index| runs.get(index)) {
            Some((text, None)) => size.min(self.font.text_width(text).saturating_sub(size / 2) / 2),
            _ => 0,
        };
        let mut left = 0;
        let mut placed = Vec::with_capacity(runs.len());
        for (index, &(base, reading)) in runs.iter().enumerate() {
            let base_width = self.font.text_width(base);
            let reading_width = reading.map_or(0, |text| self.font.text_width_at(text, size));
            let excess = reading_width.saturating_sub(base_width);
            let before = room(index.checked_sub(1)).min(excess / 2);
            let after = room(Some(index + 1)).min(excess - excess / 2);

            let start = left - before;
            let width = base_width.max(reading_width);
            placed.push(RubyRun {
                text: base.to_owned(),
                x: start + excess / 2,
                reading: reading.map(|text| (text.to_owned(), start + (width - reading_width) / 2)),
            });
            left = start + width - after;
        }
        (placed, left)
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
        for text in ["[雨宿]", "[雨宿|]", "[|あめ]", "[雨|あめ", "a[0] | b"] {
            assert_eq!(runs(text), [(text, None)], "{text}");
        }
        assert_eq!(runs("[[雨|あめ]"), [("[", None), ("雨", Some("あめ"))]);
        assert_eq!(runs("[躲雨|duǒ yǔ]"), [("躲雨", Some("duǒ yǔ"))]);
    }

    /// Glyphs as wide as the font size, like kanji and kana.
    #[derive(Debug)]
    struct Square;

    impl crate::FontFace<'_> for Square {
        fn is_monospaced(&self) -> Option<bool> {
            Some(false)
        }

        fn resolve_char_width(&self, size: usize, _: char) -> Option<usize> {
            Some(size)
        }
    }

    #[test]
    fn a_wide_reading_hangs_over_plain_text_but_not_over_other_readings() {
        let font = ResolvedFont::from_face(Box::new(Square), 20).unwrap();
        let font = RubyFont::new(&font, Some(10));
        let places = |text| {
            font.lay_out(text)
                .iter()
                .map(|run| (run.x, run.reading.as_ref().map(|reading| reading.1)))
                .collect::<Vec<_>>()
        };

        // 志 is 20 wide and its reading 50: 7 of the 15 on each side go over the kana.
        assert_eq!(
            places("の[志|こころざし]も"),
            [(0, None), (28, Some(13)), (56, None)]
        );
        assert_eq!(font.width("の[志|こころざし]も"), 76);
        // Alone, or next to another reading, it keeps its full width.
        assert_eq!(font.width("[志|こころざし]"), 50);
        assert_eq!(font.width("[志|こころざし][志|こころざし]"), 100);
        // Readings on both sides of one kana leave each other room.
        assert_eq!(
            places("[志|こころざし]の[志|こころざし]"),
            [(15, Some(0)), (43, None), (71, Some(56))]
        );
    }
}
