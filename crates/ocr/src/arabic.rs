//! Persian (Arabic-script) recognition with Ketab OCR's line reader.
//!
//! The bundled Latin models (PP-OCRv6) read Latin script only. A Persian scan read with them comes out as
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

/// The least sureness a line is kept at. On the test scan every real line read at 0.93 or more;
/// what the model makes of a photo or a strip of marks read at 0.17 to 0.64 (`خ` for a picture
/// of a fish, then put over the Latin reading of its caption).
const MIN_CONFIDENCE: f32 = 0.8;

/// A line the model read: its text in logical reading order, and how sure it is (the mean of
/// its letters' probabilities, 0–1).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadLine {
    pub text: String,
    pub confidence: f32,
    /// The line's box in the image it was read from: `[left, top, right, bottom]` pixels.
    pub rect: [f32; 4],
    /// Its words in reading order, each with its own box in the same image. The text layer
    /// writes one entry per word, so search, selection and copy find a word, not the whole line.
    pub words: Vec<crate::Word>,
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
        is_ink(pixels[i], pixels[i + 1], pixels[i + 2])
    };
    // A vertical rule (the sides of a framed note) is ink on every row it passes, so it would
    // join the framed lines into one band read as one line. Ink that runs down a column further
    // than any letter reaches is a rule, not text, and is left out.
    let rule_len = (h / 20).max(40);
    let mut rule = vec![false; w * h];
    for x in 0..w {
        let mut y = 0;
        while y < h {
            if !dark(x, y) {
                y += 1;
                continue;
            }
            let start = y;
            while y < h && dark(x, y) {
                y += 1;
            }
            if y - start > rule_len {
                (start..y).for_each(|r| rule[r * w + x] = true);
            }
        }
    }
    let ink = |x: usize, y: usize| dark(x, y) && !rule[y * w + x];
    // Rows with ink. Two dark pixels are enough: the tops of the letters of a short line (an
    // alef's head, a dot) are only a few pixels across, and a higher bar cut such a line down to
    // its middle, so `می‌دهد.` read as `م دهد.`.
    let rows: Vec<bool> = (0..h).map(|y| (0..w).filter(|x| ink(*x, y)).count() >= 2).collect();
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (y, &has) in rows.iter().enumerate() {
        match (has, start) {
            (true, None) => start = Some(y),
            (false, Some(s)) => {
                bands.push((s, y));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        bands.push((s, h));
    }
    // A band much thinner than a line is part of one: the dots or the tails of the letters of the
    // line above or below, set apart by a blank row. Read alone it gave `۰`, `ممم` or `-۳`, and the
    // line it came from lost those marks. It joins the nearer line when that one is close enough.
    let mut heights: Vec<usize> = bands.iter().map(|(a, b)| b - a).filter(|h| *h >= 6).collect();
    heights.sort_unstable();
    let line = heights.get(heights.len() / 2).copied().unwrap_or(0);
    let thin = |b: &(usize, usize)| (b.1 - b.0) * 2 < line;
    let mut i = 0;
    while i < bands.len() && bands.len() > 1 {
        if !thin(&bands[i]) {
            i += 1;
            continue;
        }
        let gap = |j: usize| if j < i { bands[i].0 - bands[j].1 } else { bands[j].0 - bands[i].1 };
        let above = (i > 0 && !thin(&bands[i - 1])).then(|| gap(i - 1));
        let below = (i + 1 < bands.len() && !thin(&bands[i + 1])).then(|| gap(i + 1));
        let target = match (above, below) {
            (Some(a), Some(b)) => Some(if a <= b { i - 1 } else { i + 1 }),
            (Some(_), None) => Some(i - 1),
            (None, Some(_)) => Some(i + 1),
            (None, None) => None,
        };
        match target {
            Some(j) if gap(j) * 2 < line => {
                let (a, b) = (bands[i].0.min(bands[j].0), bands[i].1.max(bands[j].1));
                bands[j] = (a, b);
                bands.remove(i);
                i = i.saturating_sub(1);
            }
            _ => i += 1,
        }
    }
    let mut boxes = Vec::new();
    for (y0, y1) in bands {
        // A line of text is taller than a few pixels; a hairline rule is not.
        if y1 - y0 < 6 {
            continue;
        }
        let (mut x0, mut x1) = (w, 0usize);
        for y in y0..y1 {
            for x in 0..w {
                if ink(x, y) {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                }
            }
        }
        let (lw, lh) = ((x1 + 1).saturating_sub(x0), y1 - y0);
        if lw < 8 || lh > lw * 2 {
            continue;
        }
        // A little room around the ink. The band already holds the line's marks (its dots and
        // tails join it above), so more only brings in the next line's ascenders and descenders,
        // which shift the model's crop: with a quarter of the line's height on the test scan,
        // `اگر` read `ا گر`, `ان‌شاءالله` `ان‌شاءاله` and `الأئمة` `الأثمة`; with 2 to 8 pixels all
        // three read right.
        let pad = 4;
        boxes.push([x0.saturating_sub(pad) as f32, y0.saturating_sub(pad) as f32, (x1 + pad + 1).min(w) as f32, (y1 + pad).min(h) as f32]);
    }
    boxes
}

/// Whether an RGB pixel is ink: dark on light paper, mid-grey counting so a soft scan still
/// reads. A light grey watermark (`منتشر نشود` across the page, grey 221) is not.
pub(crate) fn is_ink(r: u8, g: u8, b: u8) -> bool {
    (r as u32 * 3 + g as u32 * 6 + b as u32) / 10 < 160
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
                && read.confidence >= MIN_CONFIDENCE
            {
                read.rect = rect;
                for w in &mut read.words {
                    w.rect = [w.rect[0] + rect[0], rect[1], w.rect[2] + rect[0], rect[3]];
                }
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
        let (ink, cols, [x0, x1]) = normalise(pixels, width as usize, height as usize).ok_or("no ink on the line")?;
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
        let mut read = decode(&data, steps, shape[2], &self.alphabet);
        // Words come back in model steps (4 columns each, from the left of the line as the model
        // saw it); in the crop's pixels, the step's columns scaled back to the crop's width.
        let per_col = (x1 - x0) as f32 / cols as f32;
        for w in &mut read.words {
            let [s0, s1] = [w.rect[0], w.rect[2]];
            w.rect = [x0 as f32 + s0 * 4.0 * per_col, 0.0, (x0 as f32 + s1 * 4.0 * per_col).min(width as f32), height as f32];
        }
        Ok(read)
    }
}

fn alphabet() -> Vec<char> {
    KETAB_ALPHABET.strip_suffix('\n').unwrap_or(KETAB_ALPHABET).split('\n').filter_map(|l| l.chars().next()).collect()
}

/// One line as the model reads it, as the `ketab-ocr` package prepares it: grey; light text on a
/// dark background turned round; faint print stretched; margins wider than the package keeps cut
/// (0.6 of the text's height above and below, 1.5 across); scaled to 48 high by averaging (the
/// package's `INTER_AREA`), at most 1600 wide; ink 1, paper 0. Returns the pixels row by row and
/// the line's width, and the columns of the crop it covers (`[from, to)`). `None` for a blank
/// crop.
fn normalise(pixels: &[u8], width: usize, height: usize) -> Option<(Vec<f32>, usize, [usize; 2])> {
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
    Some((out, cols, [x0, x1]))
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
/// CTC blanks and repeats dropped, then turned into reading order. Each word's box is given in
/// model steps (`[first, _, past last, _]`); [`Recognizer::read_line`] turns them into pixels.
fn decode(data: &[f32], steps: usize, classes: usize, alphabet: &[char]) -> ReadLine {
    // Each letter as the model wrote it, left to right, with the steps it held.
    let mut visual: Vec<(char, f32, usize, usize)> = Vec::new();
    let mut previous = 0usize;
    for (step, row) in data.chunks_exact(classes).take(steps).enumerate() {
        let (best, score) = row.iter().enumerate().fold((0usize, f32::MIN), |acc, (i, v)| if *v > acc.1 { (i, *v) } else { acc });
        let p = score.exp();
        if best != 0 && best != previous {
            if let Some(ch) = alphabet.get(best - 1) {
                visual.push((*ch, p, step, step));
            }
        } else if best != 0 {
            // A letter held over several steps keeps its surest one, and spans them all.
            if let Some(last) = visual.last_mut() {
                last.1 = last.1.max(p);
                last.3 = step;
            }
        }
        previous = best;
    }
    let letters: Vec<f32> = visual.iter().map(|v| v.1).collect();
    let confidence = if letters.is_empty() { 0.0 } else { letters.iter().sum::<f32>() / letters.len() as f32 };
    let chars: Vec<char> = visual.iter().map(|v| v.0).collect();
    let logical = logical_indexed(&chars);
    let text: String = logical.iter().map(|(c, _)| *c).collect::<String>().trim().to_string();
    // Words: the reading-order letters between spaces, each over the steps its letters held.
    let mut spans: Vec<(String, usize, usize)> = Vec::new();
    let mut word = String::new();
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for (c, at) in logical.iter().chain([(' ', usize::MAX)].iter()) {
        if c.is_whitespace() {
            if !word.is_empty() {
                spans.push((std::mem::take(&mut word), lo, hi + 1));
            }
            (lo, hi) = (usize::MAX, 0);
            continue;
        }
        word.push(*c);
        lo = lo.min(visual[*at].2);
        hi = hi.max(visual[*at].3);
    }
    // A letter's peak sits inside its ink, so each word reaches out by a step, though never past
    // halfway to the word beside it.
    let mut by_x: Vec<usize> = (0..spans.len()).collect();
    by_x.sort_by_key(|i| spans[*i].1);
    let mut edges: Vec<[f32; 2]> = spans.iter().map(|w| [w.1 as f32 - 1.0, w.2 as f32 + 1.0]).collect();
    for k in 1..by_x.len() {
        let (l, r) = (by_x[k - 1], by_x[k]);
        let mid = (spans[l].2 as f32 + spans[r].1 as f32) / 2.0;
        edges[l][1] = edges[l][1].min(mid);
        edges[r][0] = edges[r][0].max(mid);
    }
    let words =
        spans.into_iter().zip(edges).map(|((text, ..), [a, b])| crate::Word { text, rect: [a.max(0.0), 0.0, b.min(steps as f32), 0.0] }).collect();
    ReadLine { text, confidence, rect: [0.0; 4], words }
}

/// The model reads a right-to-left line left to right, so its text comes out in visual order.
/// Reverse it, but keep each left-to-right stretch (Latin words, numbers and what lies between
/// them) together and in its own order, and turn mirrored brackets and guillemets round: Ketab
/// OCR's `_islands` candidate (its `bidi.py`, Apache-2.0), which on every line of the test scan
/// gives what its full UAX #9 check gives.
pub fn logical_order(visual: &str) -> String {
    let chars: Vec<char> = visual.chars().collect();
    logical_indexed(&chars).into_iter().map(|(c, _)| c).collect()
}

/// [`logical_order`] of `chars`, each with the index of the visual character it came from.
fn logical_indexed(chars: &[char]) -> Vec<(char, usize)> {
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
    if !chars.iter().any(|c| rtl(*c)) {
        return chars.iter().copied().zip(0..).collect();
    }
    let mut tokens: Vec<Vec<(char, usize)>> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !ltr(chars[i]) {
            tokens.push(vec![(mirror(chars[i]), i)]);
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
        tokens.push((i..=last).map(|k| (chars[k], k)).collect());
        i = last + 1;
    }
    let mut out: Vec<(char, usize)> = tokens.into_iter().rev().flatten().collect();
    // A bracket is known by where it stands: one that follows a word and ends it closes, one that
    // starts a word opens. Documents typed in a word processor often show a bracket at the edge of
    // a right-to-left line unmirrored (`السلام)،` printed with the shape of `(`), and the model
    // reads the shape it sees, so the mirror above turns that one the wrong way round.
    let word = |k: Option<&(char, usize)>| k.is_some_and(|(c, _)| c.is_alphanumeric());
    for k in 0..out.len() {
        let (before, after) = (word(k.checked_sub(1).and_then(|p| out.get(p))), word(out.get(k + 1)));
        let fixed = match out[k].0 {
            '(' if before && !after => ')',
            ')' if !before && after => '(',
            '[' if before && !after => ']',
            ']' if !before && after => '[',
            c => c,
        };
        out[k].0 = fixed;
    }
    out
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
            // The same line as the test PDF prints it, its closing bracket unmirrored, so the
            // model reads `)` there; and an opening one the same way.
            (".میهد حیضوت ار یراگتسر زا ،)مالسلا", "السلام)، از رستگاری را توضیح دهیم."),
            ("درک هانگ )یلاعت و هناحبس) دنوادخ", "خداوند (سبحانه و تعالی) گناه کرد"),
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
        // A title in capitals (the cover of the test scan).
        assert!(!crate::looks_unread("THISSIN DOES THIS."));
        assert!(!crate::looks_unread("NOTE"));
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
    fn a_line_comes_back_word_by_word_with_boxes() {
        // Steps 0-2 `ا`, 3 blank, 4 space, 5-6 `ب`: visual `ا ب`, so reading order `ب ا`, each
        // word over the steps its letter held, reaching out a step but not past the middle.
        let a = alphabet();
        let classes = 182;
        let class = |c: char| a.iter().position(|x| *x == c).unwrap() + 1;
        let mut data = vec![-20f32; classes * 7];
        for (step, c) in [(0, Some('ا')), (1, Some('ا')), (2, Some('ا')), (3, None), (4, Some(' ')), (5, Some('ب')), (6, Some('ب'))] {
            data[step * classes + c.map_or(0, class)] = -0.01;
        }
        let line = decode(&data, 7, classes, &a);
        assert_eq!(line.text, "ب ا");
        let words: Vec<(&str, f32, f32)> = line.words.iter().map(|w| (w.text.as_str(), w.rect[0], w.rect[2])).collect();
        assert_eq!(words, vec![("ب", 4.0, 7.0), ("ا", 0.0, 4.0)]);
    }

    #[test]
    fn dots_join_their_line_and_a_frame_does_not_join_lines() {
        let (w, h) = (400usize, 300usize);
        let mut img = vec![255u8; w * h * 3];
        let mut ink = |x0: usize, y0: usize, x1: usize, y1: usize| {
            for y in y0..y1 {
                for x in x0..x1 {
                    img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0, 0, 0]);
                }
            }
        };
        ink(50, 50, 350, 80); // a line of text
        ink(100, 84, 120, 88); // its dots, under a blank row
        ink(50, 150, 350, 180); // the next line
        ink(20, 10, 23, 290); // a frame's sides, down the whole page
        ink(377, 10, 380, 290);
        let boxes = line_boxes(&img, w as u32, h as u32);
        assert_eq!(boxes.len(), 2, "{boxes:?}");
        assert!(boxes[0][3] >= 88.0 && boxes[0][1] <= 50.0, "the dots are in the first line: {boxes:?}");
        assert!(boxes[1][1] >= 140.0, "{boxes:?}");
    }

    #[test]
    fn a_light_grey_watermark_is_not_ink() {
        assert!(!is_ink(221, 221, 221));
        assert!(is_ink(0, 0, 0));
        // Red title text is.
        assert!(is_ink(180, 30, 30));
    }

    #[test]
    fn a_blank_crop_reads_as_nothing() {
        assert!(normalise(&[255u8; 30 * 10 * 3], 30, 10).is_none());
    }
}
