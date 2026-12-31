//! Latin text recognition with PaddleOCR's PP-OCRv6 small models (Apache-2.0), run by rten.
//!
//! A page is read in two steps, as PaddleOCR does:
//! - detection: the page, shrunk so its longer side is at most [`DET_MAX_SIDE`] pixels (a page
//!   much taller than wide in page-shaped slices, see [`det_tiles`]), gives a map of how likely
//!   each pixel is to be text; its connected regions become line boxes (differentiable
//!   binarisation post-processing: threshold, score, unclip);
//! - recognition: each box is cut out, scaled to [`REC_HEIGHT`] pixels high and read; the
//!   model's per-step classes are decoded with CTC over the model's own character list.
//!
//! The character list has about 18,700 entries, most of them CJK. The text layer writes words in
//! standard Helvetica (WinAnsiEncoding), so a step whose best class is a character it can't
//! write counts as a blank: the line keeps the Latin it read, and the model's choice is never
//! second-guessed. A line in another script reads as little or nothing; the Persian model's
//! lines replace it, as before.

use rten::Model;
use rten_tensor::NdTensor;

use crate::{Line, Word};

/// The model files, as named in ATTRIBUTION.toml.
pub const DET_MODEL: &str = "ppocrv6-small-det.onnx";
pub const REC_MODEL: &str = "ppocrv6-small-rec.onnx";

/// The recognition model's characters, one per line, in class order (class 0 is the CTC blank,
/// then these, then a space), from the model's `inference.yml`.
const DICT: &str = include_str!("ppocrv6_dict.txt");

/// Detection reads the page with its longer side at most this many pixels. Measured on a 200 dpi
/// letter page: the full 1696 x 2208 merged a title's two words into one box and read it worse,
/// and took 2.5 s; 960 read it right.
pub const DET_MAX_SIDE: usize = 960;
/// A pixel is text when the map says at least this.
const DET_THRESH: f32 = 0.2;
/// A region is a line when its mean score is at least this.
const BOX_THRESH: f32 = 0.45;
/// How far a region is grown back out (the model draws shrunk text regions).
const UNCLIP: f32 = 1.4;
/// At most this many line boxes per page.
const MAX_CANDIDATES: usize = 3000;
/// Lines are read this many pixels high.
const REC_HEIGHT: usize = 48;
/// The narrowest crop the recogniser is given.
const REC_MIN_WIDTH: usize = 16;
/// At most this many pixels wide (a whole line of small print at 300 dpi is about 2,500).
const REC_MAX_WIDTH: usize = 4096;

pub struct Recognizer {
    det: Model,
    rec: Model,
    /// Class index → character; `None` for the blank and for classes Latin text never uses.
    classes: Vec<Option<String>>,
}

/// A line box: its four corners (top-left, top-right, bottom-right, bottom-left) in page pixels.
type Quad = [[f32; 2]; 4];

impl Recognizer {
    pub fn load(det: &std::path::Path, rec: &std::path::Path) -> Result<Recognizer, String> {
        let load = |p: &std::path::Path| Model::load_file(p).map_err(|e| format!("loading {}: {e}", p.display()));
        Ok(Recognizer { det: load(det)?, rec: load(rec)?, classes: classes() })
    }

    /// Read the Latin lines of an RGB image, `width` × `height` pixels. They come in the order
    /// the detector found them; the caller puts the page's lines in reading order.
    pub fn read_page(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<Line>, String> {
        let (w, h) = (width as usize, height as usize);
        if w == 0 || h == 0 || rgb.len() < w * h * 3 {
            return Err("empty image".into());
        }
        let mut lines = Vec::new();
        for quad in self.detect(rgb, w, h)? {
            let Some((crop, cw, ch)) = crop(rgb, w, h, &quad) else { continue };
            let Ok(read) = self.read_crop(&crop, cw, ch) else { continue };
            let words = place_words(&read, &quad);
            if !words.is_empty() {
                lines.push(Line { words });
            }
        }
        Ok(lines)
    }

    /// The line boxes of the image, read slice by slice ([`det_tiles`]).
    fn detect(&self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<Quad>, String> {
        let mut quads = Vec::new();
        for tile in det_tiles(w, h) {
            let rows = rgb.get(tile.y0 * w * 3..tile.y1 * w * 3).ok_or("tile past the image")?;
            let pred = self.text_map(rows, w, tile.y1 - tile.y0, tile.nw, tile.nh)?;
            let (sx, sy) = (w as f32 / tile.nw as f32, (tile.y1 - tile.y0) as f32 / tile.nh as f32);
            for quad in boxes(&pred, tile.nw, tile.nh, sx, sy) {
                let middle = quad.iter().map(|p| p[1]).sum::<f32>() / 4.0 + tile.y0 as f32;
                if tile.keep.0 <= middle && middle < tile.keep.1 {
                    quads.push(quad.map(|[x, y]| [x, y + tile.y0 as f32]));
                }
            }
        }
        quads.truncate(MAX_CANDIDATES);
        Ok(quads)
    }

    /// The detector's map of how likely each pixel is to be text, for an RGB image `w` × `h`
    /// read at `nw` × `nh`.
    fn text_map(&self, rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Result<Vec<f32>, String> {
        let small = resize(rgb, w, h, nw, nh);
        // BGR, as the model was trained (PaddleOCR reads images with OpenCV).
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let mut x = vec![0f32; 3 * nw * nh];
        for i in 0..nw * nh {
            for c in 0..3 {
                let v = small[i * 3 + (2 - c)] as f32 / 255.0;
                x[c * nw * nh + i] = (v - MEAN[c]) / STD[c];
            }
        }
        let input: NdTensor<f32, 4> = NdTensor::from_data([1, 3, nh, nw], x);
        let (inp, out) = (self.det.input_ids()[0], self.det.output_ids()[0]);
        let value = self.det.run(vec![(inp, input.into())], &[out], None).map_err(|e| e.to_string())?.into_iter().next().ok_or("no output")?;
        let (shape, pred): ([usize; 4], Vec<f32>) = value.into_shape_vec().map_err(|e| format!("detection output: {e}"))?;
        if shape[2] != nh || shape[3] != nw {
            return Err(format!("detection output is {shape:?}, not {nh} x {nw}"));
        }
        Ok(pred)
    }

    /// Read one cut-out line (RGB, `cw` × `ch`).
    fn read_crop(&self, crop: &[u8], cw: usize, ch: usize) -> Result<Read, String> {
        let rw = ((REC_HEIGHT as f32 * cw as f32 / ch as f32).ceil() as usize).clamp(REC_MIN_WIDTH, REC_MAX_WIDTH);
        let line = resize(crop, cw, ch, rw, REC_HEIGHT);
        let mut x = vec![0f32; 3 * rw * REC_HEIGHT];
        for i in 0..rw * REC_HEIGHT {
            for c in 0..3 {
                x[c * rw * REC_HEIGHT + i] = (line[i * 3 + (2 - c)] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        let input: NdTensor<f32, 4> = NdTensor::from_data([1, 3, REC_HEIGHT, rw], x);
        let (inp, out) = (self.rec.input_ids()[0], self.rec.output_ids()[0]);
        let value = self.rec.run(vec![(inp, input.into())], &[out], None).map_err(|e| e.to_string())?.into_iter().next().ok_or("no output")?;
        let (shape, probs): ([usize; 3], Vec<f32>) = value.into_shape_vec().map_err(|e| format!("recognition output: {e}"))?;
        Ok(decode(&probs, shape[1], shape[2], &self.classes))
    }
}

/// The line boxes of a detection map `nw` × `nh`, in image pixels (`sx`, `sy` pixels per map
/// pixel): its regions that are line-sized and score at least [`BOX_THRESH`], grown back out,
/// at most [`MAX_CANDIDATES`] of them. The cap counts boxes, not regions: a page speckled with
/// noise has thousands of regions too small to be a line, which came first in the scan and used
/// up the cap before the page's lines were reached.
fn boxes(pred: &[f32], nw: usize, nh: usize, sx: f32, sy: f32) -> Vec<Quad> {
    regions(pred, nw, nh)
        .into_iter()
        .filter_map(|pixels| {
            let score = pixels.iter().map(|&(x, y)| pred[y as usize * nw + x as usize]).sum::<f32>() / pixels.len() as f32;
            let rect = min_area_rect(&pixels)?;
            if rect.size[0].min(rect.size[1]) < 3.0 || score < BOX_THRESH {
                return None;
            }
            // Grow by area × ratio / perimeter on every side, as pyclipper's offset of the
            // box does (its round corners leave the bounding rectangle exactly this).
            let d = rect.size[0] * rect.size[1] * UNCLIP / (2.0 * (rect.size[0] + rect.size[1]));
            let grown = Rect { size: [rect.size[0] + 2.0 * d, rect.size[1] + 2.0 * d], ..rect };
            if grown.size[0].min(grown.size[1]) < 5.0 {
                return None;
            }
            Some(order(grown.corners().map(|[x, y]| [x * sx, y * sy])))
        })
        .take(MAX_CANDIDATES)
        .collect()
}

/// A page taller than this many times its width is read in slices ([`det_tiles`]).
const TALL: usize = 2;
/// At most this many slices per image ([`det_tiles`]): past it the slices grow, and shrink.
const MAX_DET_TILES: usize = 64;

/// One slice of the image the detector reads: rows `y0..y1`, read at `nw` × `nh`; of its boxes,
/// those whose middles fall in `keep` (image rows) are kept.
#[derive(Clone, Debug, PartialEq)]
struct DetTile {
    y0: usize,
    y1: usize,
    keep: (f32, f32),
    nw: usize,
    nh: usize,
}

/// The size the detector reads a `w` × `h` image at: its longer side at most [`DET_MAX_SIDE`],
/// both sides multiples of 32 (the network's stride).
fn det_size(w: usize, h: usize) -> (usize, usize) {
    let r = (DET_MAX_SIDE as f32 / w.max(h) as f32).min(1.0);
    let round32 = |v: usize| (((v as f32 * r) / 32.0).round() as usize * 32).max(32);
    (round32(w), round32(h))
}

/// The slices the detector reads a `w` × `h` image in. A page is one slice, shrunk so its longer
/// side is [`DET_MAX_SIDE`]. A page more than [`TALL`] times as tall as it is wide (a receipt, a
/// long screenshot) shrunk that way left its letters a pixel or two high: a 1080 × 6000 receipt
/// went to 160 × 960, its 12-pixel text to 2, and read as nothing. It is read instead in
/// page-shaped slices (4 : 3 tall, each shrunk as a page is, so the detector's memory and the
/// letters' size are a page's; a narrow strip's slices are [`DET_MAX_SIDE`] high and not shrunk,
/// and past [`MAX_DET_TILES`] slices they grow and shrink), a quarter of each overlapping the next. Each box is kept from
/// the one slice whose share of the overlaps holds its middle: a line up to an eighth of a slice
/// high that one slice cuts through lies whole inside the slice that keeps it.
///
/// (PaddleOCR 3 reads at full size up to a 4000-pixel side, `limit_type: min`, `max_side_limit:
/// 4000`; on a phone a 1080 × 4000 page would take six times a page's detector memory.)
fn det_tiles(w: usize, h: usize) -> Vec<DetTile> {
    if h <= TALL * w {
        let (nw, nh) = det_size(w, h);
        return vec![DetTile { y0: 0, y1: h, keep: (f32::MIN, f32::MAX), nw, nh }];
    }
    // A slice is at least as tall as the detector reads (a narrower slice gains nothing: it is
    // not shrunk, and a strip a few pixels wide cut 4 : 3 made thousands of slices), and tall
    // enough that there are at most MAX_DET_TILES of them; at most the image.
    let tile = (w * 4).div_ceil(3).max(DET_MAX_SIDE).max((h * 4).div_ceil(3 * MAX_DET_TILES)).min(h);
    // When there is more than one slice, each is at least DET_MAX_SIDE high, so the overlap is
    // at least 240 rows.
    let overlap = tile / 4;
    let stride = tile - overlap;
    let mut starts: Vec<usize> = (0..).map(|k| k * stride).take_while(|&y0| y0 + tile < h).collect();
    // The last slice ends at the bottom of the page (strictly below the last start: no repeat).
    starts.push(h - tile);
    let (nw, nh) = det_size(w, tile);
    let n = starts.len();
    (0..n)
        .map(|k| {
            let (y0, y1) = (starts[k], starts[k] + tile);
            let from = if k == 0 { f32::MIN } else { (y0 + (starts[k - 1] + tile)) as f32 / 2.0 };
            let to = if k + 1 == n { f32::MAX } else { (starts[k + 1] + y1) as f32 / 2.0 };
            DetTile { y0, y1, keep: (from, to), nw, nh }
        })
        .collect()
}

/// The class list: blank, the dictionary, a space. Characters the text layer can't write
/// ([`pdfcraft_fonts::first_undrawable`]: outside WinAnsiEncoding) are `None`.
fn classes() -> Vec<Option<String>> {
    let mut out = vec![None];
    out.extend(DICT.lines().map(|c| (!c.is_empty() && pdfcraft_fonts::first_undrawable(c).is_none()).then(|| c.to_string())));
    out.push(Some(" ".into()));
    out
}

/// A decoded line: its characters and the model step each was read at, of `steps`.
#[derive(Debug, Default)]
struct Read {
    chars: Vec<(String, usize)>,
    steps: usize,
}

/// Greedy CTC decoding, as PaddleOCR does it: the best class per step, repeats merged, blanks
/// dropped. A best class the text layer can't write is dropped like a blank.
fn decode(probs: &[f32], steps: usize, n: usize, classes: &[Option<String>]) -> Read {
    let mut read = Read { steps, ..Default::default() };
    let mut prev = usize::MAX;
    for t in 0..steps {
        let Some(row) = probs.get(t * n..(t + 1) * n) else { break };
        let (best, _) = row.iter().enumerate().fold((0, f32::MIN), |acc, (i, &p)| if p > acc.1 { (i, p) } else { acc });
        if best != 0
            && best != prev
            && let Some(Some(c)) = classes.get(best)
        {
            read.chars.push((c.clone(), t));
        }
        prev = best;
    }
    read
}

/// The words of a read line, each with its box on the page: the steps its letters were read at,
/// mapped along the line's box.
fn place_words(read: &Read, quad: &Quad) -> Vec<Word> {
    let mut words = Vec::new();
    let steps = read.steps.max(1) as f32;
    // Along the box from its left edge to its right, top and bottom.
    let at = |f: f32| {
        let lerp = |a: [f32; 2], b: [f32; 2]| [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
        (lerp(quad[0], quad[1]), lerp(quad[3], quad[2]))
    };
    let mut current: Vec<&(String, usize)> = Vec::new();
    let mut flush = |current: &mut Vec<&(String, usize)>| {
        if let (Some(first), Some(last)) = (current.first(), current.last()) {
            let text: String = current.iter().map(|(c, _)| c.as_str()).collect();
            let (f0, f1) = (first.1 as f32 / steps, ((last.1 + 1) as f32 / steps).min(1.0));
            let ((t0, b0), (t1, b1)) = (at(f0), at(f1));
            let xs = [t0[0], b0[0], t1[0], b1[0]];
            let ys = [t0[1], b0[1], t1[1], b1[1]];
            let min = |v: [f32; 4]| v.into_iter().fold(f32::MAX, f32::min);
            let max = |v: [f32; 4]| v.into_iter().fold(f32::MIN, f32::max);
            if !text.trim().is_empty() {
                words.push(Word { text, rect: [min(xs), min(ys), max(xs), max(ys)] });
            }
        }
        current.clear();
    };
    for ch in &read.chars {
        if ch.0 == " " {
            flush(&mut current);
        } else {
            current.push(ch);
        }
    }
    flush(&mut current);
    words
}

/// Bilinear resize of an RGB image, sampling at pixel centres (OpenCV's `INTER_LINEAR`).
fn resize(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    if (w, h) == (nw, nh) {
        return src[..w * h * 3].to_vec();
    }
    let axis = |n: usize, from: usize| -> Vec<(usize, usize, f32)> {
        let scale = from as f32 / n as f32;
        (0..n)
            .map(|i| {
                let s = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (s.floor() as usize).min(from - 1);
                let i1 = (i0 + 1).min(from - 1);
                (i0, i1, s - i0 as f32)
            })
            .collect()
    };
    let (xs, ys) = (axis(nw, w), axis(nh, h));
    let mut out = vec![0u8; nw * nh * 3];
    for (y, &(y0, y1, fy)) in ys.iter().enumerate() {
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            for c in 0..3 {
                let p = |xx: usize, yy: usize| src[(yy * w + xx) * 3 + c] as f32;
                let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
                let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
                out[(y * nw + x) * 3 + c] = (top + (bottom - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// The 8-connected regions of the pixels at or above [`DET_THRESH`], each as its pixels.
fn regions(pred: &[f32], w: usize, h: usize) -> Vec<Vec<(u32, u32)>> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if seen[start] || pred[start] <= DET_THRESH {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut pixels = Vec::new();
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            pixels.push((x as u32, y as u32));
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && pred[j] > DET_THRESH {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(pixels);
    }
    out
}

/// A rotated rectangle: centre, side lengths and the direction of its first side.
#[derive(Clone, Copy, Debug)]
struct Rect {
    center: [f32; 2],
    size: [f32; 2],
    /// Unit vector along the first side.
    axis: [f32; 2],
}

impl Rect {
    fn corners(&self) -> [[f32; 2]; 4] {
        let [ux, uy] = self.axis;
        let (vx, vy) = (-uy, ux);
        let (hw, hh) = (self.size[0] / 2.0, self.size[1] / 2.0);
        let [cx, cy] = self.center;
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|[a, b]| [cx + a * hw * ux + b * hh * vx, cy + a * hw * uy + b * hh * vy])
    }
}

/// The smallest rotated rectangle around the pixels (their centres), found over the edges of
/// their convex hull (OpenCV's `minAreaRect`).
fn min_area_rect(pixels: &[(u32, u32)]) -> Option<Rect> {
    let hull = convex_hull(pixels);
    if hull.len() < 3 {
        // A line of pixels: a rectangle of no width along it.
        let (min_x, max_x) = pixels.iter().fold((u32::MAX, 0), |(a, b), &(x, _)| (a.min(x), b.max(x)));
        let (min_y, max_y) = pixels.iter().fold((u32::MAX, 0), |(a, b), &(_, y)| (a.min(y), b.max(y)));
        return Some(Rect {
            center: [(min_x + max_x) as f32 / 2.0, (min_y + max_y) as f32 / 2.0],
            size: [(max_x - min_x) as f32, (max_y - min_y) as f32],
            axis: [1.0, 0.0],
        });
    }
    let mut best: Option<(f32, Rect)> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        if len == 0.0 {
            continue;
        }
        let (ux, uy) = (dx / len, dy / len);
        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &hull {
            let (u, v) = (p[0] * ux + p[1] * uy, -p[0] * uy + p[1] * ux);
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let area = (hi_u - lo_u) * (hi_v - lo_v);
        if best.is_none_or(|(a, _)| area < a) {
            let (cu, cv) = ((lo_u + hi_u) / 2.0, (lo_v + hi_v) / 2.0);
            let center = [cu * ux - cv * uy, cu * uy + cv * ux];
            best = Some((area, Rect { center, size: [hi_u - lo_u, hi_v - lo_v], axis: [ux, uy] }));
        }
    }
    best.map(|(_, r)| r)
}

/// The convex hull of the points (Andrew's monotone chain), counter-clockwise.
fn convex_hull(pixels: &[(u32, u32)]) -> Vec<[f32; 2]> {
    let mut pts: Vec<(u32, u32)> = pixels.to_vec();
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return pts.into_iter().map(|(x, y)| [x as f32, y as f32]).collect();
    }
    let cross = |o: (u32, u32), a: (u32, u32), b: (u32, u32)| {
        (a.0 as i64 - o.0 as i64) * (b.1 as i64 - o.1 as i64) - (a.1 as i64 - o.1 as i64) * (b.0 as i64 - o.0 as i64)
    };
    let mut hull: Vec<(u32, u32)> = Vec::with_capacity(pts.len() * 2);
    for &p in pts.iter().chain(pts.iter().rev().skip(1)) {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull.into_iter().map(|(x, y)| [x as f32, y as f32]).collect()
}

/// The corners in the order top-left, top-right, bottom-right, bottom-left (by the sums and
/// differences of their coordinates, as PaddleOCR orders them).
fn order(p: [[f32; 2]; 4]) -> Quad {
    let by = |f: &dyn Fn(&[f32; 2]) -> f32, max: bool| {
        let mut best = p[0];
        for q in &p[1..] {
            if (max && f(q) > f(&best)) || (!max && f(q) < f(&best)) {
                best = *q;
            }
        }
        best
    };
    let sum = |q: &[f32; 2]| q[0] + q[1];
    let diff = |q: &[f32; 2]| q[1] - q[0];
    [by(&sum, false), by(&diff, false), by(&sum, true), by(&diff, true)]
}

/// Cut the box out of the image, straightened, `cw` × `ch` pixels (the longer of each pair of
/// opposite sides); a box much taller than wide is turned a quarter, as PaddleOCR does.
fn crop(rgb: &[u8], w: usize, h: usize, q: &Quad) -> Option<(Vec<u8>, usize, usize)> {
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let cw = dist(q[0], q[1]).max(dist(q[2], q[3])) as usize;
    let ch = dist(q[0], q[3]).max(dist(q[1], q[2])) as usize;
    if cw == 0 || ch == 0 {
        return None;
    }
    let m = homography([[0.0, 0.0], [cw as f32, 0.0], [cw as f32, ch as f32], [0.0, ch as f32]], *q)?;
    let mut out = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        for x in 0..cw {
            let (fx, fy) = (x as f64, y as f64);
            let d = m[6] * fx + m[7] * fy + 1.0;
            let sx = ((m[0] * fx + m[1] * fy + m[2]) / d) as f32;
            let sy = ((m[3] * fx + m[4] * fy + m[5]) / d) as f32;
            // Bilinear, the edge pixels repeated beyond the image.
            let x0 = sx.floor().clamp(0.0, (w - 1) as f32) as usize;
            let y0 = sy.floor().clamp(0.0, (h - 1) as f32) as usize;
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (ax, ay) = ((sx - x0 as f32).clamp(0.0, 1.0), (sy - y0 as f32).clamp(0.0, 1.0));
            for c in 0..3 {
                let p = |xx: usize, yy: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * ax;
                let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * ax;
                out[(y * cw + x) * 3 + c] = (top + (bottom - top) * ay).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    if ch as f32 / cw as f32 >= 1.5 {
        // A quarter turn anticlockwise (numpy's rot90): the right edge becomes the top.
        let mut turned = vec![0u8; cw * ch * 3];
        for y in 0..ch {
            for x in 0..cw {
                let (nx, ny) = (y, cw - 1 - x);
                turned[(ny * ch + nx) * 3..(ny * ch + nx) * 3 + 3].copy_from_slice(&out[(y * cw + x) * 3..(y * cw + x) * 3 + 3]);
            }
        }
        return Some((turned, ch, cw));
    }
    Some((out, cw, ch))
}

/// The perspective transform taking each `from` point to its `to` point, as the 8 free entries
/// of a 3 × 3 matrix (the last is 1).
fn homography(from: [[f32; 2]; 4], to: [[f32; 2]; 4]) -> Option<[f64; 8]> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (from[i].map(f64::from), to[i].map(f64::from));
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..8 {
        let pivot = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let pivot_row = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let f = row[col] / pivot_row[col];
                for (v, p) in row.iter_mut().zip(pivot_row).skip(col) {
                    *v -= f * p;
                }
            }
        }
    }
    Some(std::array::from_fn(|i| a[i][8] / a[i][i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classes_are_the_models_own_and_only_what_the_text_layer_writes() {
        let classes = classes();
        // The blank, the 18,708 characters of the model's inference.yml, and the space: the
        // recognition model's 18,710 outputs.
        assert_eq!(classes.len(), 18_710);
        assert_eq!(classes[0], None);
        assert_eq!(classes.last().cloned().flatten().as_deref(), Some(" "));
        let has = |c: &str| classes.iter().any(|k| k.as_deref() == Some(c));
        for c in ["A", "z", "0", "€", "é", "_", "@"] {
            assert!(has(c), "{c} is read");
        }
        for c in ["\u{4e00}", "\u{3000}"] {
            assert!(!has(c), "{c} can't be written by the text layer");
        }
    }

    #[test]
    fn decoding_merges_repeats_and_drops_blanks_and_unwritable_classes() {
        let classes: Vec<Option<String>> = vec![None, Some("a".into()), None, Some("b".into())];
        // steps: a a blank a (CJK-like class 2) a b
        let best = [1, 1, 0, 1, 2, 1, 3];
        let probs: Vec<f32> = best.iter().flat_map(|&k| (0..4).map(move |i| if i == k { 0.9 } else { 0.01 })).collect();
        let read = decode(&probs, best.len(), 4, &classes);
        let text: String = read.chars.iter().map(|(c, _)| c.as_str()).collect();
        assert_eq!(text, "aaab");
        assert_eq!(read.chars.iter().map(|(_, t)| *t).collect::<Vec<_>>(), vec![0, 3, 5, 6]);
    }

    /// A page is read whole at the size it always was; a tall receipt in page-shaped slices
    /// whose letters keep a readable size, which cover every row, overlap, and share the page
    /// out between them with no row kept twice or left out.
    #[test]
    fn a_tall_page_is_read_in_page_shaped_slices() {
        // A 200 dpi letter page: one slice, 736 x 960, as measured for DET_MAX_SIDE.
        assert_eq!(det_tiles(1696, 2208), vec![DetTile { y0: 0, y1: 2208, keep: (f32::MIN, f32::MAX), nw: 736, nh: 960 }]);
        // A landscape page and a legal page stay whole too.
        assert_eq!(det_tiles(3300, 2550).len(), 1);
        assert_eq!(det_tiles(2550, 4200).len(), 1);
        // A 1080 x 6000 receipt with 12-pixel text.
        let (w, h) = (1080, 6000);
        let tiles = det_tiles(w, h);
        assert!(tiles.len() > 1, "{tiles:?}");
        assert_eq!((tiles[0].y0, tiles.last().map(|t| t.y1)), (0, Some(h)));
        for t in &tiles {
            let scale = t.nh as f32 / (t.y1 - t.y0) as f32;
            assert!(12.0 * scale >= 8.0, "12-pixel text read {} pixels high: {t:?}", 12.0 * scale);
            assert!(t.nw * t.nh <= 736 * 960 + 32 * 960, "no more than a page's pixels: {t:?}");
            assert!(t.nw % 32 == 0 && t.nh % 32 == 0);
            // A box kept from a slice has its middle inside it, an eighth of a slice from its cut edges.
            let margin = (t.y1 - t.y0) as f32 / 8.0;
            assert!(t.keep.0 == f32::MIN || t.keep.0 >= t.y0 as f32 + margin, "{t:?}");
            assert!(t.keep.1 == f32::MAX || t.keep.1 <= t.y1 as f32 - margin, "{t:?}");
        }
        for pair in tiles.windows(2) {
            assert!(pair[1].y0 < pair[0].y1, "slices overlap: {pair:?}");
            assert_eq!(pair[0].keep.1, pair[1].keep.0, "kept shares meet: {pair:?}");
        }
        // Old size for comparison: the whole receipt at 960 high left its text 2 pixels.
        let (_, nh) = det_size(w, h);
        assert!(12.0 * nh as f32 / h as f32 <= 2.0);
    }

    /// A very narrow, very tall image (a strip a few pixels wide) is read in slices at least a
    /// page high, never shrunk, overlapping, a bounded number of them, each row's box kept by
    /// exactly one slice.
    #[test]
    fn a_narrow_strip_is_read_in_few_slices() {
        for (w, h) in [(1, 5000), (2, 5000), (3, 27_800), (20, 4000), (700, 1500), (1, 10_000_000)] {
            let tiles = det_tiles(w, h);
            let n = tiles.len();
            assert!(n <= MAX_DET_TILES, "{w} x {h}: {n} slices");
            assert!(n <= h.div_ceil(720), "{w} x {h}: {n} slices");
            assert_eq!((tiles[0].y0, tiles[n - 1].y1, tiles[0].keep.0, tiles[n - 1].keep.1), (0, h, f32::MIN, f32::MAX));
            for t in &tiles {
                let tile = t.y1 - t.y0;
                assert!(tile >= DET_MAX_SIDE.min(h), "{w} x {h}: {t:?}");
                // Letters keep their size: rows are not shrunk while the slice fits the detector.
                if tile <= DET_MAX_SIDE {
                    assert!(t.nh.abs_diff(tile) <= 16, "{w} x {h}: {t:?}");
                }
            }
            for pair in tiles.windows(2) {
                assert!(pair[1].y0 < pair[0].y1, "{w} x {h}: slices overlap: {pair:?}");
                assert_eq!(pair[0].keep.1, pair[1].keep.0, "{w} x {h}: kept shares meet: {pair:?}");
            }
            // Every row, slice boundaries included, is kept by exactly one slice.
            let step = (h / 5000).max(1);
            for y in (0..h).step_by(step).chain([h - 1]) {
                for middle in [y as f32, y as f32 + 0.5] {
                    let keepers = tiles.iter().filter(|t| t.keep.0 <= middle && middle < t.keep.1).count();
                    assert_eq!(keepers, 1, "{w} x {h}: row {middle}");
                }
            }
            for t in &tiles {
                for edge in [t.keep.0, t.keep.1] {
                    if edge != f32::MIN && edge != f32::MAX {
                        assert_eq!(tiles.iter().filter(|u| u.keep.0 <= edge && edge < u.keep.1).count(), 1, "{w} x {h}: edge {edge}");
                    }
                }
            }
        }
        // 3 x 27 800 took about 9 000 detector runs; now one per 720 rows.
        assert!(det_tiles(3, 27_800).len() <= 27_800usize.div_ceil(720));
        assert!(det_tiles(20, 4000).len() <= 4000usize.div_ceil(720));
    }

    /// The candidate cap counts line boxes, not regions: a page whose top is speckled with more
    /// specks than the cap (each too small to be a line) still gives the line below them.
    #[test]
    fn specks_do_not_use_up_the_box_cap() {
        let (w, h) = (200, 160);
        let mut pred = vec![0f32; w * h];
        let mut specks = 0;
        'rows: for y in (0..64).step_by(2) {
            for x in (0..w).step_by(2) {
                pred[y * w + x] = 1.0;
                specks += 1;
                if specks > MAX_CANDIDATES {
                    break 'rows;
                }
            }
        }
        for y in 100..112 {
            for x in 40..160 {
                pred[y * w + x] = 1.0;
            }
        }
        let found = boxes(&pred, w, h, 1.0, 1.0);
        assert_eq!(found.len(), 1, "the line, and no speck: {found:?}");
        let ys: Vec<f32> = found[0].iter().map(|p| p[1]).collect();
        assert!(ys.iter().all(|&y| (90.0..122.0).contains(&y)), "{ys:?}");
    }

    #[test]
    fn a_box_is_straightened_by_its_homography() {
        let to = [[10.0, 20.0], [110.0, 30.0], [100.0, 80.0], [5.0, 70.0]];
        let m = homography([[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]], to).expect("solvable");
        for (from, want) in [[0.0f32, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]].iter().zip(to) {
            let (x, y) = (from[0] as f64, from[1] as f64);
            let d = m[6] * x + m[7] * y + 1.0;
            let got = [(m[0] * x + m[1] * y + m[2]) / d, (m[3] * x + m[4] * y + m[5]) / d];
            assert!((got[0] - want[0] as f64).abs() < 1e-6 && (got[1] - want[1] as f64).abs() < 1e-6, "{got:?} vs {want:?}");
        }
    }
}
