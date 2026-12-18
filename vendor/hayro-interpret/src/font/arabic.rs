//! PdfCraft patch: Arabic letter joining for fonts the PDF does not embed.
//!
//! A shaped Arabic run in a PDF names the glyphs of the font that shaped it (initial, medial and
//! final forms); its `/ToUnicode` map gives only the letters. When that font is missing, the
//! substitute draws each letter from its Unicode value, which is its isolated form, so words
//! fall apart into letters. The joining type of each letter (Unicode `ArabicShaping.txt`) and
//! its neighbours in the run say which form it had, and the Arabic Presentation Forms give that
//! form a character the substitute's `cmap` maps (Noto Naskh Arabic, Tahoma and Arial have them).
//!
//! The glyphs of a PDF run go left to right, so for a right-to-left script the glyph to the
//! right of a letter is the letter before it.

/// How a letter (or a lam-alef ligature) joins: to the letter before it (on its right) and to
/// the one after it (on its left). A mark joins nothing and is skipped (`None` from [`joins`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Joins {
    pub(crate) prev: bool,
    pub(crate) next: bool,
}

const NONE: Joins = Joins { prev: false, next: false };
const RIGHT: Joins = Joins { prev: true, next: false };
const DUAL: Joins = Joins { prev: true, next: true };

/// The letters with presentation forms: isolated, final, initial, medial (0 where the letter
/// has no such form: right-joining letters have no initial or medial one).
const FORMS: &[(char, [u16; 4])] = &[
    ('\u{0622}', [0xFE81, 0xFE82, 0, 0]),
    ('\u{0623}', [0xFE83, 0xFE84, 0, 0]),
    ('\u{0624}', [0xFE85, 0xFE86, 0, 0]),
    ('\u{0625}', [0xFE87, 0xFE88, 0, 0]),
    ('\u{0626}', [0xFE89, 0xFE8A, 0xFE8B, 0xFE8C]),
    ('\u{0627}', [0xFE8D, 0xFE8E, 0, 0]),
    ('\u{0628}', [0xFE8F, 0xFE90, 0xFE91, 0xFE92]),
    ('\u{0629}', [0xFE93, 0xFE94, 0, 0]),
    ('\u{062A}', [0xFE95, 0xFE96, 0xFE97, 0xFE98]),
    ('\u{062B}', [0xFE99, 0xFE9A, 0xFE9B, 0xFE9C]),
    ('\u{062C}', [0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0]),
    ('\u{062D}', [0xFEA1, 0xFEA2, 0xFEA3, 0xFEA4]),
    ('\u{062E}', [0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8]),
    ('\u{062F}', [0xFEA9, 0xFEAA, 0, 0]),
    ('\u{0630}', [0xFEAB, 0xFEAC, 0, 0]),
    ('\u{0631}', [0xFEAD, 0xFEAE, 0, 0]),
    ('\u{0632}', [0xFEAF, 0xFEB0, 0, 0]),
    ('\u{0633}', [0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4]),
    ('\u{0634}', [0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8]),
    ('\u{0635}', [0xFEB9, 0xFEBA, 0xFEBB, 0xFEBC]),
    ('\u{0636}', [0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0]),
    ('\u{0637}', [0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4]),
    ('\u{0638}', [0xFEC5, 0xFEC6, 0xFEC7, 0xFEC8]),
    ('\u{0639}', [0xFEC9, 0xFECA, 0xFECB, 0xFECC]),
    ('\u{063A}', [0xFECD, 0xFECE, 0xFECF, 0xFED0]),
    ('\u{0641}', [0xFED1, 0xFED2, 0xFED3, 0xFED4]),
    ('\u{0642}', [0xFED5, 0xFED6, 0xFED7, 0xFED8]),
    ('\u{0643}', [0xFED9, 0xFEDA, 0xFEDB, 0xFEDC]),
    ('\u{0644}', [0xFEDD, 0xFEDE, 0xFEDF, 0xFEE0]),
    ('\u{0645}', [0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4]),
    ('\u{0646}', [0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8]),
    ('\u{0647}', [0xFEE9, 0xFEEA, 0xFEEB, 0xFEEC]),
    ('\u{0648}', [0xFEED, 0xFEEE, 0, 0]),
    ('\u{0649}', [0xFEEF, 0xFEF0, 0xFBE8, 0xFBE9]),
    ('\u{064A}', [0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4]),
    // Persian and Urdu letters (Presentation Forms-A)
    ('\u{067E}', [0xFB56, 0xFB57, 0xFB58, 0xFB59]),
    ('\u{0686}', [0xFB7A, 0xFB7B, 0xFB7C, 0xFB7D]),
    ('\u{0698}', [0xFB8A, 0xFB8B, 0, 0]),
    ('\u{06A9}', [0xFB8E, 0xFB8F, 0xFB90, 0xFB91]),
    ('\u{06AF}', [0xFB92, 0xFB93, 0xFB94, 0xFB95]),
    ('\u{06CC}', [0xFBFC, 0xFBFD, 0xFBFE, 0xFBFF]),
];

/// Lam followed by an alef: the ligature's isolated and final forms.
const LAM_ALEF: &[(char, [u16; 2])] = &[
    ('\u{0622}', [0xFEF5, 0xFEF6]),
    ('\u{0623}', [0xFEF7, 0xFEF8]),
    ('\u{0625}', [0xFEF9, 0xFEFA]),
    ('\u{0627}', [0xFEFB, 0xFEFC]),
];

/// Whether `c` is Arabic script (the letters, their supplements and presentation forms).
pub(crate) fn is_arabic(c: char) -> bool {
    matches!(c, '\u{0600}'..='\u{06FF}' | '\u{0750}'..='\u{077F}' | '\u{08A0}'..='\u{08FF}' | '\u{FB50}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}')
}

/// How the text a glyph stands for joins; `None` for a mark (it joins nothing and the letters on
/// either side of it join each other).
pub(crate) fn joins(text: &str) -> Option<Joins> {
    let mut chars = text.chars();
    let first = chars.next()?;
    if lam_alef(text).is_some() {
        return Some(RIGHT);
    }
    if chars.next().is_some() {
        return Some(NONE);
    }
    match first {
        '\u{0610}'..='\u{061A}' | '\u{064B}'..='\u{065F}' | '\u{0670}' | '\u{06D6}'..='\u{06DC}' | '\u{06DF}'..='\u{06E4}' | '\u{06E7}' | '\u{06E8}' | '\u{06EA}'..='\u{06ED}' => None,
        // tatweel and the zero-width joiner join both ways without a form of their own
        '\u{0640}' | '\u{200D}' => Some(DUAL),
        c => Some(match FORMS.iter().find(|(b, _)| *b == c) {
            Some((_, f)) if f[2] != 0 => DUAL,
            Some(_) => RIGHT,
            None => NONE,
        }),
    }
}

/// The alef of a lam-alef ligature's text.
fn lam_alef(text: &str) -> Option<char> {
    let mut chars = text.chars();
    let (lam, alef) = (chars.next()?, chars.next()?);
    (lam == '\u{0644}' && chars.next().is_none()).then_some(alef).filter(|a| LAM_ALEF.iter().any(|(b, _)| b == a))
}

/// The presentation form of `text` (a letter, or lam and an alef) when it joins the letter
/// before it (`prev`) and the one after it (`next`); `None` when it has no forms.
pub(crate) fn form(text: &str, prev: bool, next: bool) -> Option<char> {
    if let Some(alef) = lam_alef(text) {
        let f = LAM_ALEF.iter().find(|(b, _)| *b == alef)?.1;
        return char::from_u32(f[usize::from(prev)] as u32);
    }
    let mut chars = text.chars();
    let c = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let f = FORMS.iter().find(|(b, _)| *b == c)?.1;
    let index = match (prev, next) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (true, true) => 3,
    };
    let code = if f[index] != 0 { f[index] } else { f[usize::from(prev)] };
    char::from_u32(code as u32)
}

/// For each glyph of a run in drawing (left-to-right) order, whether it joins the letter before
/// it (to its right) and the one after it (to its left). `left` and `right` are how the glyphs
/// next to the run join, when the run continues one drawn just before or after it.
pub(crate) fn run_forms(units: &[Option<Joins>], left: Option<Joins>, right: Option<Joins>) -> Vec<(bool, bool)> {
    (0..units.len())
        .map(|i| {
            let Some(me) = units[i] else { return (false, false) };
            let after = units[..i].iter().rev().find_map(|u| *u).or(left);
            let before = units[i + 1..].iter().find_map(|u| *u).or(right);
            (me.prev && before.is_some_and(|b| b.next), me.next && after.is_some_and(|a| a.prev))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forms(word: &str) -> String {
        // the glyphs of a PDF run: the word's letters right to left
        let letters: Vec<String> = word.chars().rev().map(String::from).collect();
        let units: Vec<_> = letters.iter().map(|l| joins(l)).collect();
        letters.iter().zip(run_forms(&units, None, None)).map(|(l, (p, n))| form(l, p, n).unwrap_or(l.chars().next().unwrap())).collect()
    }

    /// سلام: seen initial, lam medial, alef final, meem isolated (alef doesn't join to its left).
    #[test]
    fn a_word_takes_its_joining_forms() {
        assert_eq!(forms("سلام"), "\u{FEE1}\u{FE8E}\u{FEE0}\u{FEB3}");
    }

    /// Persian letters take their Presentation Forms-A shapes; a mark between two letters doesn't
    /// stop them joining.
    #[test]
    fn persian_letters_and_marks() {
        assert_eq!(forms("کی"), "\u{FBFD}\u{FB90}");
        let units = [joins("\u{0628}"), joins("\u{064E}"), joins("\u{0628}")];
        assert_eq!(run_forms(&units, None, None), vec![(true, false), (false, false), (false, true)]);
    }

    /// A lam-alef ligature joins only the letter before it; a run joins the glyph drawn next to
    /// it when that one is given.
    #[test]
    fn lam_alef_and_run_edges() {
        assert_eq!(form("\u{0644}\u{0627}", false, false), Some('\u{FEFB}'));
        assert_eq!(form("\u{0644}\u{0627}", true, false), Some('\u{FEFC}'));
        assert_eq!(joins("\u{0644}\u{0627}"), Some(RIGHT));
        // one letter drawn on its own, with a dual-joining letter on each side
        assert_eq!(run_forms(&[joins("\u{0628}")], Some(DUAL), Some(DUAL)), vec![(true, true)]);
        assert_eq!(form("\u{0628}", true, true), Some('\u{FE92}'));
        assert_eq!(joins("A"), Some(NONE));
        assert!(is_arabic('\u{06CC}') && !is_arabic('A'));
    }
}
