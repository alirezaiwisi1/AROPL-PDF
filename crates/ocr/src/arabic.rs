//! Persian (Arabic-script) recognition with Ketab OCR's line reader.
//!
//! The bundled ocrs models read Latin script only. A Persian scan read with them comes out as
//! Latin-looking rubbish (`to a `, `u u`), which then sits on the page as if it were the text.
//! Ketab OCR (iw4p/ketab-ocr, Apache-2.0, see ATTRIBUTION.toml) is a 5.6 M-parameter CTC reader
//! trained for printed Persian. On the user's own scan it read 0.4 % of letters wrong where
//! PaddleOCR's general Arabic model, used before, read 15 to 50 % wrong.
//!
//! ponytail: Persian only. Its 181-letter alphabet has no Arabic ي ك ى (they come back as the
//! Persian ی ک ی, which search folds together anyway) and no Urdu ے ں ٹ ڈ ڑ ھ, so an Urdu scan
//! reads with wrong letters. Add a second reader if Urdu or Arabic scans matter.
//!
//! The model ([`ARABIC_MODEL`]) takes one line, grey, 48 pixels high, ink 1 on paper 0, and the
//! line's width; it answers log-probabilities over [`KETAB_ALPHABET`] (the blank at index 0) for
//! every 4 columns, in visual (left-to-right) order. [`normalise`] prepares a line the way the
//! `ketab-ocr` package does; [`logical_order`] turns the visual text back into reading order.

use rten::Model;
use rten_tensor::NdTensor;

/// The model's file name, beside the other text-recognition models.
pub const ARABIC_MODEL: &str = "ketab_v10.onnx";

/// The model's alphabet (the `alphabet` in the ONNX file's metadata), one character per line, in
/// class order: CTC class `k` is line `k - 1`; class 0 is the blank. Line 1 is the space and line
/// 17 the half space (ZWNJ), so the file is split on `\n` only, never trimmed.
pub const KETAB_ALPHABET: &str = include_str!("ketab_alphabet.txt");

/// Height the model reads at, the widest line it reads in one go (longer lines are squeezed, as
/// the package does), and the blank columns it saw after every line in training.
const LINE_HEIGHT: usize = 48;
const MAX_WIDTH: usize = 1600;
const PAD_RIGHT: usize = 16;

/// A line the model read: its text in logical reading order, and how sure it is (the mean of
/// its letters' probabilities, 0–1).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadLine {
    pub text: String,
    pub confidence: f32,
    /// The line's box in the image it was read from: `[left, top, right, bottom]` pixels.
    pub rect: [f32; 4],
}

/// The boxes of the text lines in an image, top to bottom: bands of rows that carry ink, cut
/// down to the ink's extent across. A band shorter than a line of text is a rule or a speck,
/// not a line, and is dropped; so is one that is very wide and very thin (an underline).
pub fn line_boxes(pixels: &[u8], width: u32, height: u32) -> Vec<[f32; 4]> {
    let (w, h) = (width as usize, height as usize);
    if pixels.len() < w * h * 3 {
        return Vec::new();
    }
    let dark = |x: usize, y: usize| -> bool {
        let i = (y * w + x) * 3;
        // Dark ink on light paper; mid-grey counts so a soft scan still reads.
        let (r, g, b) = (pixels[i] as u32, pixels[i + 1] as u32, pixels[i + 2] as u32);
        (r * 3 + g * 6 + b) / 10 < 160
    };
    // Ink per row: enough to be text, not scanner noise.
    let rows: Vec<bool> = (0..h).map(|y| (0..w).filter(|x| dark(*x, y)).count() > (w / 400).max(2)).collect();
    let mut boxes = Vec::new();
    let mut start: Option<usize> = None;
    let push = |y0: usize, y1: usize, boxes: &mut Vec<[f32; 4]>| {
        // A line of text is taller than a few pixels; a hairline rule is not.
        if y1 - y0 < 6 {
            return;
        }
        let (mut x0, mut x1) = (w, 0usize);
        for y in y0..y1 {
            for x in 0..w {
                if dark(x, y) {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                }
            }
        }
        let (lw, lh) = ((x1 + 1).saturating_sub(x0), y1 - y0);
        if lw < 8 || lh > lw * 2 {
            return;
        }
        // Room around the ink: the model expects the line's full height, and marks reach above
        // and below the band that carried them.
        let pad = (lh / 4).max(2);
        boxes.push([x0.saturating_sub(pad) as f32, y0.saturating_sub(pad) as f32, (x1 + pad + 1).min(w) as f32, (y1 + pad).min(h) as f32]);
    };
    for (y, &has) in rows.iter().enumerate() {
        match (has, start) {
            (true, None) => start = Some(y),
            (false, Some(s)) => {
                push(s, y, &mut boxes);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        push(s, h, &mut boxes);
    }
    boxes
}

/// The recogniser, loaded once (it takes a moment) and shared.
pub fn engine(models: &std::path::Path) -> Result<std::sync::Arc<Recognizer>, String> {
    static REC: std::sync::Mutex<Option<std::sync::Arc<Recognizer>>> = std::sync::Mutex::new(None);
    let mut slot = REC.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(r) = slot.as_ref() {
        return Ok(r.clone());
    }
    let r = std::sync::Arc::new(Recognizer::load(&models.join(ARABIC_MODEL))?);
    *slot = Some(r.clone());
    Ok(r)
}

/// Whether the model is where the other models are.
pub fn available(models: &std::path::Path) -> bool {
    models.join(ARABIC_MODEL).is_file()
}

pub struct Recognizer {
    model: Model,
    image: rten::NodeId,
    widths: rten::NodeId,
    logprobs: rten::NodeId,
    alphabet: Vec<char>,
}

impl Recognizer {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let model = Model::load_file(path).map_err(|e| format!("loading {}: {e}", path.display()))?;
        let node = |name: &str| model.node_id(name).map_err(|e| format!("{}: no {name}: {e}", path.display()));
        let (image, widths, logprobs) = (node("image")?, node("widths")?, node("logprobs")?);
        Ok(Recognizer { model, image, widths, logprobs, alphabet: alphabet() })
    }

    /// Find the lines of text in an image (RGB, `width` × `height`) and read each with the model.
    ///
    /// The bundled Latin detector cannot find Arabic-script lines: it finds fragments of them (a
    /// word or two of a full-width line). Lines are found here by the ink on the page instead
    /// ([`line_boxes`]): the horizontal-lines case a scanned page almost always is.
    pub fn read_page(&self, pixels: &[u8], width: u32, height: u32) -> Vec<ReadLine> {
        let mut out = Vec::new();
        for rect in line_boxes(pixels, width, height) {
            let (l, t, r, b) = (rect[0] as u32, rect[1] as u32, rect[2] as u32, rect[3] as u32);
            if r <= l || b <= t {
                continue;
            }
            let (cw, ch) = (r - l, b - t);
            let mut crop = Vec::with_capacity((cw * ch * 3) as usize);
            for y in t..b {
                let i = ((y * width + l) * 3) as usize;
                crop.extend_from_slice(&pixels[i..i + (cw * 3) as usize]);
            }
            if let Ok(mut read) = self.read_line(&crop, cw, ch)
                && !read.text.trim().is_empty()
            {
                read.rect = rect;
                out.push(read);
            }
        }
        out
    }

    /// Read one line of `pixels` (RGB, `width` × `height`), a crop of a larger image.
    pub fn read_line(&self, pixels: &[u8], width: u32, height: u32) -> Result<ReadLine, String> {
        if width == 0 || height == 0 || pixels.len() < (width * height * 3) as usize {
            return Err("empty line".into());
        }
        let (ink, cols) = normalise(pixels, width as usize, height as usize).ok_or("no ink on the line")?;
        let padded = (cols + PAD_RIGHT).div_ceil(4) * 4;
        let mut image = vec![0f32; LINE_HEIGHT * padded];
        for y in 0..LINE_HEIGHT {
            image[y * padded..y * padded + cols].copy_from_slice(&ink[y * cols..(y + 1) * cols]);
        }
        let image: NdTensor<f32, 4> = NdTensor::from_data([1, 1, LINE_HEIGHT, padded], image);
        let widths: NdTensor<i32, 1> = NdTensor::from_data([1], vec![cols as i32]);
        let out =
            self.model.run(vec![(self.image, image.into()), (self.widths, widths.into())], &[self.logprobs], None).map_err(|e| e.to_string())?;
        let value = out.into_iter().next().ok_or("the model returned nothing")?;
        let (shape, data): ([usize; 3], Vec<f32>) = value.into_shape_vec().map_err(|e| format!("output shape: {e}"))?;
        // Only the steps the line's own columns produced; the padding's are not read.
        let steps = cols.div_ceil(4).min(shape[1]);
        Ok(decode(&data, steps, shape[2], &self.alphabet))
    }
}

fn alphabet() -> Vec<char> {
    KETAB_ALPHABET.strip_suffix('\n').unwrap_or(KETAB_ALPHABET).split('\n').filter_map(|l| l.chars().next()).collect()
}

/// One line as the model reads it, as the `ketab-ocr` package prepares it: grey; light text on a
/// dark background turned round; faint print stretched; margins wider than the package keeps cut
/// (0.6 of the text's height above and below, 1.5 across); scaled to 48 high by averaging (the
/// package's `INTER_AREA`), at most 1600 wide; ink 1, paper 0. Returns the pixels row by row and
/// the line's width. `None` for a blank crop.
fn normalise(pixels: &[u8], width: usize, height: usize) -> Option<(Vec<f32>, usize)> {
    let mut grey: Vec<u8> = pixels
        .as_chunks::<3>()
        .0
        .iter()
        .take(width * height)
        .map(|p| ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000) as u8)
        .collect();
    let (lo, hi) = percentiles(&grey);
    if hi - lo >= 25.0 && grey.iter().filter(|v| **v as f32 > (lo + hi) / 2.0).count() * 2 < grey.len() {
        grey.iter_mut().for_each(|v| *v = 255 - *v);
    }
    let (lo, hi) = percentiles(&grey);
    if (25.0..100.0).contains(&(hi - lo)) {
        grey.iter_mut().for_each(|v| *v = ((*v as f32 - lo) * 255.0 / (hi - lo)).clamp(0.0, 255.0) as u8);
    }
    // Margins: the model was trained on lines cropped close to the text.
    let (min, max) = grey.iter().fold((255u8, 0u8), |(a, b), v| (a.min(*v), b.max(*v)));
    let (mut x0, mut y0, mut x1, mut y1) = (0, 0, width, height);
    if max - min >= 40 {
        let mid = (min as u16 + max as u16) / 2;
        let ink = |x: usize, y: usize| (grey[y * width + x] as u16) < mid;
        let rows: Vec<usize> = (0..height).filter(|y| (0..width).any(|x| ink(x, *y))).collect();
        let cols: Vec<usize> = (0..width).filter(|x| (0..height).any(|y| ink(*x, y))).collect();
        let (top, bottom, left, right) = (rows[0], rows[rows.len() - 1] + 1, cols[0], cols[cols.len() - 1] + 1);
        let text = (bottom - top) as f64;
        let (pv, ph) = (((0.6 * text).round() as usize).max(2), ((1.5 * text).round() as usize).max(2));
        (x0, y0, x1, y1) = (left.saturating_sub(ph), top.saturating_sub(pv), (right + ph).min(width), (bottom + pv).min(height));
    } else if max == min {
        return None;
    }
    let (cw, ch) = (x1 - x0, y1 - y0);
    let cols = ((cw as f64 * LINE_HEIGHT as f64 / ch as f64).round() as usize).clamp(8, MAX_WIDTH);
    // Area average: each output pixel is the mean of the source area it covers.
    let (sx, sy) = (cw as f64 / cols as f64, ch as f64 / LINE_HEIGHT as f64);
    let mut out = vec![0f32; LINE_HEIGHT * cols];
    for oy in 0..LINE_HEIGHT {
        let (fy0, fy1) = (oy as f64 * sy, (oy + 1) as f64 * sy);
        for ox in 0..cols {
            let (fx0, fx1) = (ox as f64 * sx, (ox + 1) as f64 * sx);
            let (mut sum, mut area) = (0f64, 0f64);
            for y in fy0.floor() as usize..(fy1.ceil() as usize).min(ch) {
                let wy = (fy1.min(y as f64 + 1.0) - fy0.max(y as f64)).max(0.0);
                for x in fx0.floor() as usize..(fx1.ceil() as usize).min(cw) {
                    let wx = (fx1.min(x as f64 + 1.0) - fx0.max(x as f64)).max(0.0);
                    sum += grey[(y0 + y) * width + x0 + x] as f64 * wx * wy;
                    area += wx * wy;
                }
            }
            out[oy * cols + ox] = 1.0 - (sum / area.max(1e-9) / 255.0) as f32;
        }
    }
    Some((out, cols))
}

/// The 1st and 99th percentiles of the grey levels.
fn percentiles(grey: &[u8]) -> (f32, f32) {
    let mut hist = [0usize; 256];
    grey.iter().for_each(|v| hist[*v as usize] += 1);
    let at = |q: f64| {
        let want = (q * (grey.len().saturating_sub(1)) as f64).round() as usize;
        let mut seen = 0;
        hist.iter()
            .position(|n| {
                seen += n;
                seen > want
            })
            .unwrap_or(255) as f32
    };
    (at(0.01), at(0.99))
}

/// The model's log-probabilities `[steps, classes]` as a line of text: the best class per step,
/// CTC blanks and repeats dropped, then turned into reading order.
fn decode(data: &[f32], steps: usize, classes: usize, alphabet: &[char]) -> ReadLine {
    let mut visual = String::new();
    let mut letters: Vec<f32> = Vec::new();
    let mut previous = 0usize;
    for row in data.chunks_exact(classes).take(steps) {
        let (best, score) = row.iter().enumerate().fold((0usize, f32::MIN), |acc, (i, v)| if *v > acc.1 { (i, *v) } else { acc });
        let p = score.exp();
        if best != 0 && best != previous {
            if let Some(ch) = alphabet.get(best - 1) {
                visual.push(*ch);
                letters.push(p);
            }
        } else if best != 0 {
            // A letter held over several steps keeps its surest one.
            if let Some(last) = letters.last_mut() {
                *last = last.max(p);
            }
        }
        previous = best;
    }
    let confidence = if letters.is_empty() { 0.0 } else { letters.iter().sum::<f32>() / letters.len() as f32 };
    ReadLine { text: logical_order(visual.trim()).trim().to_string(), confidence, rect: [0.0; 4] }
}

/// The model reads a right-to-left line left to right, so its text comes out in visual order.
/// Reverse it, but keep each left-to-right stretch (Latin words, numbers and what lies between
/// them) together and in its own order, and turn mirrored brackets and guillemets round: Ketab
/// OCR's `_islands` candidate (its `bidi.py`, Apache-2.0), which on every line of the test scan
/// gives what its full UAX #9 check gives.
pub fn logical_order(visual: &str) -> String {
    use unicode_bidi::{BidiClass::*, bidi_class};
    let ltr = |c: char| matches!(bidi_class(c), L | EN | AN);
    let rtl = |c: char| matches!(bidi_class(c), R | AL);
    let mirror = |c: char| match c {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        '‹' => '›',
        '›' => '‹',
        c => c,
    };
    if !visual.chars().any(rtl) {
        return visual.to_string();
    }
    let chars: Vec<char> = visual.chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !ltr(chars[i]) {
            tokens.push(mirror(chars[i]).to_string());
            i += 1;
            continue;
        }
        // The stretch runs to the last left-to-right character before the next right-to-left one.
        let mut last = i;
        let mut j = i;
        while j < chars.len() && !rtl(chars[j]) {
            if ltr(chars[j]) {
                last = j;
            }
            j += 1;
        }
        // A stretch that opens a bracket also takes its closing bracket.
        let open = |s: &[char]| s.iter().map(|c| matches!(c, '(' | '[' | '{') as i32 - matches!(c, ')' | ']' | '}') as i32).sum::<i32>();
        while last + 1 < chars.len() && matches!(chars[last + 1], ')' | ']' | '}') && open(&chars[i..=last]) > 0 {
            last += 1;
        }
        tokens.push(chars[i..=last].iter().collect());
        i = last + 1;
    }
    tokens.into_iter().rev().collect()
}

/// Whether `text` is mostly Arabic script: how the app decides a scan is Persian, and which
/// voice reads it aloud. Counts only letters (digits and punctuation say nothing about script).
pub fn is_arabic_text(text: &str) -> bool {
    let (mut arabic, mut latin) = (0usize, 0usize);
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        if matches!(u32::from(c), 0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff | 0xfb50..=0xfdff | 0xfe70..=0xfeff) {
            arabic += 1;
        } else if c.is_ascii_alphabetic() || ('\u{00c0}'..='\u{024f}').contains(&c) {
            latin += 1;
        }
    }
    arabic > 0 && arabic >= latin
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Visual-order readings and the text they stand for, made with Ketab OCR's own `visual_label`
    /// (UAX #9) from lines of the test scan and a few mixed ones.
    #[test]
    fn visual_order_turns_into_reading_order() {
        for (visual, logical) in [
            ("دیسرپ رد :«یلاها» (ریمم)", "(ممیر) «اهالی»: در پرسید"),
            ("تسا ناموت 1200 تمیق", "قیمت 1200 تومان است"),
            ("دوب 2019 لاس", "سال 2019 بود"),
            ("۴۰ زا ۱۲ ٔهحفص", "صفحهٔ ۱۲ از ۴۰"),
            (".میهد حیضوت ار یراگتسر زا ،(مالسلا", "السلام)، از رستگاری را توضیح دهیم."),
            ("Annual report 2019", "Annual report 2019"),
        ] {
            assert_eq!(logical_order(visual), logical, "{visual}");
        }
    }

    #[test]
    fn latin_rubbish_is_told_from_a_real_reading() {
        // What the Latin models make of a Persian line.
        assert!(crate::looks_unread("to a "));
        assert!(crate::looks_unread("u u"));
        // What they make of Latin text: left alone.
        assert!(!crate::looks_unread("Annual report"));
        assert!(!crate::looks_unread("Table"));
        assert!(!crate::looks_unread("Note"));
        assert!(!crate::looks_unread("2019"));
        assert!(!crate::looks_unread(""));
    }

    #[test]
    fn mostly_arabic_text_is_recognised_by_script() {
        assert!(is_arabic_text("سلام دنیا"));
        assert!(is_arabic_text("Report: گزارش سالانه 2019"));
        assert!(!is_arabic_text("Annual report 2019"));
        assert!(!is_arabic_text("12345"));
    }

    #[test]
    fn the_alphabet_matches_the_models_output_classes() {
        // 181 characters and the blank: the model's 182 classes. The space and the half space
        // survive the file.
        let a = alphabet();
        assert_eq!(a.len(), 181);
        assert_eq!((a[0], a[16]), (' ', '\u{200c}'));
        // Class 2 is ا; a repeat without a blank between is one letter, a blank splits two.
        let (mut data, classes) = (vec![-20f32; 182 * 4], 182);
        for (step, class) in [(0, 2), (1, 2), (2, 0), (3, 2)] {
            data[step * classes + class] = -0.01;
        }
        let line = decode(&data, 4, classes, &a);
        assert_eq!(line.text, "اا");
        assert!(line.confidence > 0.98);
    }

    #[test]
    fn a_blank_crop_reads_as_nothing() {
        assert!(normalise(&[255u8; 30 * 10 * 3], 30, 10).is_none());
    }
}
