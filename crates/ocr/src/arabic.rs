//! Arabic-script recognition (Persian, Arabic, Urdu) with PaddleOCR's PP-OCRv5 Arabic model.
//!
//! The bundled ocrs models read Latin script only. A Persian scan read with them comes out as
//! Latin-looking rubbish (`to a `, `u u`), which then sits on the page as if it were the text.
//! This model reads Arabic script; it is run on the line boxes the existing detection model
//! finds, so detection stays as it is and each line is read by the model that can read it.
//!
//! Two things are taken from MinerU's PaddleOCR integration (both Apache-2.0, see
//! ATTRIBUTION.toml): the language routing that sends fa/ar/ur/ps/ku to the Arabic model, and
//! the CTC post-processing that reverses the output to logical reading order while keeping
//! Latin and digit runs upright (`pred_reverse`). Without the reversal Persian comes out
//! backwards, which is exactly what a Latin reader meeting `سلام` would see.
//!
//! The model is an ONNX file ([`ARABIC_MODEL`]); its alphabet is [`ARABIC_ALPHABET`], the
//! `character_dict` of its `inference.yml`, with the CTC blank at index 0 and a space appended
//! (PaddleOCR's `use_space_char`). A line is normalised the way PaddleOCR does it: resized to
//! 48 pixels high at its own aspect ratio, padded with white to at least 320 wide.

use rten::Model;
use rten_tensor::NdTensor;

/// The model's file name, beside the other text-recognition models.
pub const ARABIC_MODEL: &str = "arabic_ppocrv5_rec.onnx";

/// The model's alphabet (`character_dict` in its `inference.yml`), in code order. CTC index 0 is
/// the blank, then this string's characters, then a space.
pub const ARABIC_ALPHABET: &str = include_str!("arabic_alphabet.txt");

/// The languages the Arabic model reads (MinerU's `_ARABIC_LANG_ALIASES`, the ISO 639-1 codes).
pub const ARABIC_LANGUAGES: &[(&str, &str)] =
    &[("fa", "Persian"), ("ar", "Arabic"), ("ur", "Urdu"), ("ps", "Pashto"), ("ku", "Kurdish"), ("ug", "Uyghur")];

/// Height the model reads at, and the width/height ratio it was trained on (PaddleOCR's
/// `image_shape: [3, 48, 320]`: 48 high, and never narrower than 320).
const LINE_HEIGHT: u32 = 48;
const WIDEST: u32 = 320;
/// The widest line read in one go: a full-width line of a page at 300 dpi is ratio 20 or so
/// (960 columns); this only bounds a strange crop (a page-wide band of ink a few pixels high).
const WIDEST_LINE: u32 = 48 * 60;

/// A line the model read: its text in logical reading order, and how sure it is (the mean of
/// its kept columns' best class probabilities, 0–1).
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
        boxes.push([
            x0.saturating_sub(pad) as f32,
            y0.saturating_sub(pad) as f32,
            (x1 + pad + 1).min(w) as f32,
            (y1 + pad).min(h) as f32,
        ]);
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

/// The Arabic recogniser, loaded once (it takes a moment) and shared.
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

/// Whether the Arabic model is where the other models are.
pub fn available(models: &std::path::Path) -> bool {
    models.join(ARABIC_MODEL).is_file()
}

pub struct Recognizer {
    model: Model,
    input: rten::NodeId,
    outputs: Vec<rten::NodeId>,
}

impl Recognizer {
    /// Find the lines of text in an image (RGB, `width` × `height`) and read each with the model.
///
/// The bundled Latin detector cannot find Arabic-script lines: it finds fragments of them (a
/// word or two of a full-width line), so reading those boxes gives the model half a line and it
/// answers with the half it saw. Lines are found here instead by the ink on the page: a band of
/// rows with dark pixels is a line, and its extent across is the line's width. That is the
/// horizontal-lines case a scanned page almost always is.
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
            for x in l..r {
                let i = ((y * width + x) * 3) as usize;
                crop.extend_from_slice(&pixels[i..i + 3]);
            }
        }
        if let Ok(mut read) = self.read_line(&crop, cw, ch) {
            if !read.text.trim().is_empty() {
                read.rect = rect;
                out.push(read);
            }
        }
    }
    out
}
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let model = Model::load_file(path).map_err(|e| format!("loading {}: {e}", path.display()))?;
        let input = model.node_id("x").map_err(|e| format!("{}: no input x: {e}", path.display()))?;
        let outputs = model.output_ids().to_vec();
        Ok(Recognizer { model, input, outputs })
    }

    /// Read one line of `pixels` (RGB, `width` × `height`), a crop of a larger image.
    pub fn read_line(&self, pixels: &[u8], width: u32, height: u32) -> Result<ReadLine, String> {
        if width == 0 || height == 0 || pixels.len() < (width * height * 3) as usize {
            return Err("empty line".into());
        }
        let (batch, cols) = normalise(pixels, width, height);
        let input: NdTensor<f32, 4> = NdTensor::from_data([1, 3, LINE_HEIGHT as usize, cols], batch);
        let out = self.model.run(vec![(self.input, input.into())], &self.outputs, None).map_err(|e| e.to_string())?;
        let value = out.into_iter().next().ok_or("the model returned nothing")?;
        let (shape, data): ([usize; 3], Vec<f32>) = value.into_shape_vec().map_err(|e| format!("output shape: {e}"))?;
        Ok(decode(&data, shape[1], shape[2]))
    }
}

/// One line as the model's input: 3 × 48 × `cols` floats, resized to 48 high at the line's own
/// aspect ratio, padded to a multiple of the model's width step with white, and normalised to
/// −1…1 in the order PaddleOCR feeds it (each channel scaled to −1..1, mean 0.5, std 0.5).
fn normalise(pixels: &[u8], width: u32, height: u32) -> (Vec<f32>, usize) {
    let ratio = width as f64 / height as f64;
    // PaddleOCR keeps the line's aspect ratio: 48 high and as wide as that makes it, padded to
    // at least the 320 it was trained on (`max_wh_ratio` starts at 320 / 48). Squeezing a
    // full-width line into 320 columns left about four columns a letter, and the model read a
    // line of Persian as `الحللللين`.
    let resized_w = ((LINE_HEIGHT as f64 * ratio).ceil() as u32).clamp(1, WIDEST_LINE);
    let cols = resized_w.max(WIDEST) as usize;
    let (rw, rh, c) = (resized_w as usize, LINE_HEIGHT as usize, cols);
    let mut out = vec![0f32; 3 * rh * c];
    // White where nothing is drawn.
    for ch in 0..3 {
        for y in 0..rh {
            for x in 0..rw {
                out[ch * rh * c + y * c + x] = -1.0;
            }
        }
    }
    // Bilinear sample of the source line into the resized grid.
    let sx = width as f64 / rw as f64;
    let sy = height as f64 / rh as f64;
    for y in 0..rh {
        let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, height as f64 - 1.0);
        let (y0, wy) = (fy.floor() as u32, fy.fract());
        let y1 = (y0 + 1).min(height - 1);
        for x in 0..rw {
            let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, width as f64 - 1.0);
            let (x0, wx) = (fx.floor() as u32, fx.fract());
            let x1 = (x0 + 1).min(width - 1);
            let at = |xx: u32, yy: u32, ch: usize| pixels[((yy * width + xx) * 3) as usize + ch] as f64;
            for ch in 0..3 {
                let top = at(x0, y0, ch) * (1.0 - wx) + at(x1, y0, ch) * wx;
                let bottom = at(x0, y1, ch) * (1.0 - wx) + at(x1, y1, ch) * wx;
                let v = top * (1.0 - wy) + bottom * wy;
                // PaddleOCR: img / 255, then (x - 0.5) / 0.5.
                out[ch * rh * c + y * c + x] = ((v / 255.0 - 0.5) / 0.5) as f32;
            }
        }
    }
    (out, c)
}

/// The model's output `[T, classes]` as a line of text: the best class per column, CTC blanks and
/// repeats dropped, then reversed to logical order (Persian is written right to left, the model
/// reads visually).
fn decode(data: &[f32], cols: usize, classes: usize) -> ReadLine {
    let alphabet: Vec<char> = ARABIC_ALPHABET.chars().collect();
    let mut text = String::new();
    let mut kept = 0usize;
    let mut confidence = 0f32;
    let mut previous = 0usize;
    for col in 0..cols {
        let row = &data[col * classes..(col + 1) * classes];
        let (best, score) = row
            .iter()
            .enumerate()
            .fold((0usize, 0f32), |acc, (i, v)| if *v > acc.1 { (i, *v) } else { acc });
        // Index 0 is the CTC blank: it ends a run. Repeats of one class are one character.
        if best != 0 && best != previous {
            let ch = match best {
                1..=747 => alphabet.get(best - 1).copied(),
                748 => Some(' '),
                _ => None,
            };
            if let Some(ch) = ch {
                text.push(ch);
                confidence += score;
                kept += 1;
            }
        }
        previous = best;
    }
    let confidence = if kept == 0 { 0.0 } else { confidence / kept as f32 };
    ReadLine { text: logical_order(&text), confidence, rect: [0.0; 4] }
}

/// MinerU's `pred_reverse` (Apache-2.0): the model reads a right-to-left line left to right
/// visually, so the characters come out reversed. Reverse them back, but keep runs of Latin
/// letters, digits and the punctuation that joins them (`[a-zA-Z0-9 :*./%+-]`) in their own
/// order, so `2019` or `e-mail` are not spelled backwards.
pub fn logical_order(visual: &str) -> String {
    let is_ltr = |c: char| c.is_ascii_alphanumeric() || " :*./%+-".contains(c);
    let mut runs: Vec<String> = Vec::new();
    let mut current = String::new();
    for c in visual.chars() {
        if is_ltr(c) {
            current.push(c);
        } else {
            if !current.is_empty() {
                runs.push(std::mem::take(&mut current));
            }
            runs.push(c.to_string());
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs.into_iter().rev().collect()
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

    /// MinerU's own example, and the cases its regex guards: Persian reversed, Latin runs kept.
    #[test]
    fn reversed_script_keeps_latin_and_digit_runs_upright() {
        // The model reads visually, so a Persian line arrives backwards.
        assert_eq!(logical_order("ايند حالس"), "سلاح دنيا");
        // Latin, digits and their punctuation stay as they are.
        assert_eq!(logical_order("1234"), "1234");
        assert_eq!(logical_order("e-mail 2019"), "e-mail 2019");
        // A mixed line: the Latin run (with the space in front of it) is not spelled backwards,
        // the script is.
        assert_eq!(logical_order("سلام World"), " Worldمالس");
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
        // 747 characters, then a space: 749 classes including the blank.
        assert_eq!(ARABIC_ALPHABET.chars().count(), 747);
        let out = vec![0f32; 749 * 2];
        let mut data = out.clone();
        // class 468 is the first Arabic letter; class 748 is the space.
        data[0] = 0.0;
        data[1 * 749 + 468] = 0.9;
        let line = decode(&data, 2, 749);
        assert_eq!(line.text.chars().count(), 1, "{:?}", line);
        assert!(line.confidence > 0.8);
    }
}
