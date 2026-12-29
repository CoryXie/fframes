//! Line breaks in Chinese and Japanese, which are written without spaces: a new line may
//! start at any character, except where punctuation has to stay with its neighbour
//! (Japanese kinsoku shori, Chinese GB/T 15834). Other scripts break at whitespace only.

/// Splits one line of text (without `\n`) into the pieces a new line may start with. The
/// flag tells whether whitespace precedes the piece.
pub(crate) fn pieces(line: &str) -> impl Iterator<Item = (&str, bool)> {
    line.split_whitespace().flat_map(|chunk| {
        let mut start = 0;
        let mut previous = None;
        let mut parts = Vec::new();
        for (at, next) in chunk.char_indices() {
            if previous.is_some_and(|previous| can_break(previous, next)) {
                parts.push((&chunk[start..at], start == 0));
                start = at;
            }
            previous = Some(next);
        }
        parts.push((&chunk[start..], start == 0));
        parts
    })
}

/// Must `next` stay on the line of `previous`, written without a space between them? For
/// text that comes already divided into words, where only CJK punctuation is held back.
pub(crate) fn is_glued(previous: &str, next: &str) -> bool {
    match (previous.chars().next_back(), next.chars().next()) {
        (Some(a), Some(b)) => (is_cjk(a) || is_cjk(b)) && !can_break(a, b),
        _ => false,
    }
}

fn can_break(previous: char, next: char) -> bool {
    (is_cjk(previous) || is_cjk(next)) && !never_ends_line(previous) && !never_starts_line(next)
}

/// Han, kana, bopomofo and the punctuation and full-width forms used with them. Hangul is
/// left out: Korean puts spaces between words.
fn is_cjk(c: char) -> bool {
    matches!(c,
        '\u{2e80}'..='\u{2fdf}'
        | '\u{3001}'..='\u{312f}'
        | '\u{31a0}'..='\u{31ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{ff01}'..='\u{ff9f}'
        | '\u{ffe0}'..='\u{ffe6}'
        | '\u{20000}'..='\u{3ffff}')
}

fn never_starts_line(c: char) -> bool {
    matches!(c,
        // Closing punctuation, half and full width.
        ',' | '.' | '!' | '?' | ':' | ';' | '%' | ')' | ']' | '}' | '’' | '”' | '»'
        | '、' | '。' | '〉' | '》' | '」' | '』' | '】' | '〕' | '〗' | '〙' | '〛' | '〟'
        | '，' | '．' | '！' | '？' | '：' | '；' | '％' | '）' | '］' | '｝' | '｠'
        | '｡' | '｣' | '､' | '･' | '·' | '・' | '…' | '⋯' | '—' | '–' | '〜' | '～'
        // Repetition and long vowel marks, small kana, combining marks, variation selectors.
        | '々' | '〻' | 'ー' | 'ｰ' | 'ゝ' | 'ゞ' | 'ヽ' | 'ヾ'
        | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'っ' | 'ゃ' | 'ゅ' | 'ょ' | 'ゎ' | 'ゕ' | 'ゖ'
        | 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ッ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ' | 'ヵ' | 'ヶ'
        | '\u{31f0}'..='\u{31ff}' | '\u{ff67}'..='\u{ff6f}' | '\u{ff9e}' | '\u{ff9f}'
        | '\u{0300}'..='\u{036f}' | '\u{3099}'..='\u{309c}'
        | '\u{fe00}'..='\u{fe0f}' | '\u{e0100}'..='\u{e01ef}')
}

fn never_ends_line(c: char) -> bool {
    matches!(
        c,
        '(' | '['
            | '{'
            | '‘'
            | '“'
            | '«'
            | '$'
            | '¥'
            | '￥'
            | '＄'
            | '#'
            | '〈'
            | '《'
            | '「'
            | '『'
            | '【'
            | '〔'
            | '〖'
            | '〘'
            | '〚'
            | '〝'
            | '（'
            | '［'
            | '｛'
            | '｟'
            | '｢'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(line: &str) -> String {
        let mut shown = String::new();
        for (text, space) in pieces(line) {
            if !shown.is_empty() {
                shown.push(if space { ' ' } else { '|' });
            }
            shown.push_str(text);
        }
        shown
    }

    #[test]
    fn chinese_and_japanese_break_between_characters() {
        assert_eq!(split("躲雨"), "躲|雨");
        assert_eq!(split("雨宿り"), "雨|宿|り");
    }

    #[test]
    fn punctuation_stays_with_its_neighbour() {
        assert_eq!(split("他说：“好。”走"), "他|说：|“好。”|走");
        assert_eq!(split("「はい」と、言った。"), "「は|い」|と、|言っ|た。");
        assert_eq!(split("等等……然后——走"), "等|等……|然|后——|走");
        assert_eq!(split("ラーメン"), "ラー|メ|ン");
    }

    #[test]
    fn other_scripts_break_at_spaces_only() {
        assert_eq!(split("don't-break, this"), "don't-break, this");
        assert_eq!(split("비를 피하다"), "비를 피하다");
        assert_eq!(split("用GPU渲染 3.5秒"), "用|GPU|渲|染 3.5|秒");
    }

    #[test]
    fn pieces_join_back_into_the_text() {
        let text = "第3课：「雨宿り」(あまやどり)，意思是“躲雨”。";
        assert_eq!(pieces(text).map(|(text, _)| text).collect::<String>(), text);
    }

    #[test]
    fn only_cjk_punctuation_glues_separate_words() {
        assert!(is_glued("雨", "。"));
        assert!(is_glued("「", "雨"));
        assert!(!is_glued("雨", "宿"));
        assert!(!is_glued("Moon", "."));
    }
}
