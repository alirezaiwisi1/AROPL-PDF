//! pdfcraft-ocr — Scan & OCR ▸ Recognize text (L4).
//!
//! Recognition runs the ocrs engine (MIT/Apache-2.0) with its pre-trained models (CC-BY-SA-4.0,
//! fetched by `cargo xtask models`; see ATTRIBUTION.toml). The caller renders a page to pixels;
//! [`Ocr::recognize`] finds the words in them, and [`text_layer`] turns words placed in user space
//! into page content: invisible text (rendering mode 3) over each word, so the page becomes a
//! searchable image (Acrobat's "Searchable Image (Exact)": the image is left untouched).
//!
//! The models read the Latin alphabet (English and other languages written without accents).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::path::{Path, PathBuf};

pub use pdfcraft_fonts::helvetica_width;

/// Persian (Arabic-script) recognition with Ketab OCR's reader, for lines the Latin models can't
/// read.
pub mod arabic;

/// The model files, as named in ATTRIBUTION.toml.
pub const DETECTION_MODEL: &str = "text-detection.onnx";
pub const RECOGNITION_MODEL: &str = "text-recognition.onnx";

/// The recognition model's alphabet, as it was trained (ocrs-models' `DEFAULT_ALPHABET`): its
/// output classes follow this order. The ocrs crate's own copy has an `E` where the training had
/// `€`, which made a scanned "€250" read as "E250".
pub const ALPHABET: &str = " 0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~€ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The languages the models read (ISO 639-1); all use the Latin alphabet without accents.
pub const LANGUAGES: &[(&str, &str)] = &[("en", "English")];

#[derive(Debug, thiserror::Error)]
pub enum OcrError {
    /// Shown to end users (release packages ship the models; a source build fetches them with
    /// `cargo xtask models`). The UI catalogs key this exact text.
    #[error("the text recognition models are not installed (reinstall PdfCraft, or set PDFCRAFT_MODELS to the folder that holds them)")]
    NoModels,
    #[error("loading {0}: {1}")]
    Load(String, String),
    #[error("text recognition failed: {0}")]
    Recognize(String),
    #[error("the image is empty")]
    EmptyImage,
}

/// Where the two model files are.
#[derive(Clone, Debug, PartialEq)]
pub struct Models {
    pub detection: PathBuf,
    pub recognition: PathBuf,
}

impl Models {
    /// A complete model pair in `dir`, preferring current ONNX files over legacy RTEN files.
    /// An incomplete update never mixes formats or hides an intact legacy pair.
    pub fn in_dir(dir: &Path) -> Option<Models> {
        [(DETECTION_MODEL, RECOGNITION_MODEL), ("text-detection.rten", "text-recognition.rten")].into_iter().find_map(|(detection, recognition)| {
            let m = Models { detection: dir.join(detection), recognition: dir.join(recognition) };
            (m.detection.is_file() && m.recognition.is_file()).then_some(m)
        })
    }

    /// Look for the models: `$PDFCRAFT_MODELS`, then where the release packages install them
    /// beside the executable ([`Models::dirs_beside_exe`]), then the source tree's `assets/models/`.
    pub fn find() -> Option<Models> {
        Self::search_dirs().iter().find_map(|d| Self::in_dir(d))
    }

    /// The directories [`Models::find`] looks in, in order.
    pub fn search_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(d) = std::env::var_os("PDFCRAFT_MODELS") {
            dirs.push(PathBuf::from(d));
        }
        if let Some(exe) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
            dirs.extend(Self::dirs_beside_exe(&exe));
        }
        // (not on Android: the app passes its own folder, and the build machine's path in the
        // library would keep two builds of the same source from being byte-identical)
        #[cfg(not(target_os = "android"))]
        dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        dirs
    }

    /// Where the release packages put the models, relative to the directory holding the
    /// executable (packaging/*):
    /// - `models/` beside it: the Windows MSI and portable zip;
    /// - `../Resources/models`: the macOS app bundle (`Contents/MacOS` → `Contents/Resources`);
    /// - `../share/pdfcraft/models`: the FHS-style trees (`bin/` → `share/`) of the Linux
    ///   deb/rpm/tar.gz/AppImage/Flatpak and the FreeBSD tarball, wherever they are installed.
    pub fn dirs_beside_exe(exe_dir: &Path) -> Vec<PathBuf> {
        vec![exe_dir.join("models"), exe_dir.join("../Resources/models"), exe_dir.join("../share/pdfcraft/models")]
    }
}

/// A recognised word: its text and its box in image pixels `[left, top, right, bottom]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub rect: [f32; 4],
}

/// A recognised line of words, in reading order.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Line {
    pub words: Vec<Word>,
}

impl Line {
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
    }
}

/// A loaded recogniser. Loading takes a moment; keep one and reuse it.
pub struct Ocr {
    engine: ocrs::OcrEngine,
}

impl Ocr {
    pub fn load(models: &Models) -> Result<Ocr, OcrError> {
        let load = |p: &Path| rten::Model::load_file(p).map_err(|e| OcrError::Load(p.display().to_string(), e.to_string()));
        let params = ocrs::OcrEngineParams {
            detection_model: Some(load(&models.detection)?),
            recognition_model: Some(load(&models.recognition)?),
            alphabet: Some(ALPHABET.into()),
            ..Default::default()
        };
        let engine = ocrs::OcrEngine::new(params).map_err(|e| OcrError::Load("ocr engine".into(), e.to_string()))?;
        Ok(Ocr { engine })
    }

    /// Load the models found by [`Models::find`].
    pub fn find() -> Result<Ocr, OcrError> {
        Self::load(&Models::find().ok_or(OcrError::NoModels)?)
    }

    /// Recognise the text in an RGBA (or RGB, or grey) image, `width` × `height` pixels.
    ///
    /// The Latin models read every line first. When the Arabic model is installed it also reads
    /// the page's own lines ([`arabic::read_page`]); each line is then kept from whichever model
    /// read it as a real line of text — Arabic script from the Arabic model, or a Latin reading
    /// that is not rubbish.
    pub fn recognize(&self, pixels: &[u8], width: u32, height: u32) -> Result<Vec<Line>, OcrError> {
        self.recognize_with(pixels, width, height, None)
    }

    /// [`Ocr::recognize`] with the Arabic model (when `arabic` is given and installed) reading
    /// the page's Arabic-script lines.
    pub fn recognize_with(&self, pixels: &[u8], width: u32, height: u32, arabic: Option<&crate::arabic::Recognizer>) -> Result<Vec<Line>, OcrError> {
        if width == 0 || height == 0 || pixels.is_empty() {
            return Err(OcrError::EmptyImage);
        }
        // ocrs wants 1 or 3 channels.
        let rgb: std::borrow::Cow<[u8]> = if pixels.len() == (width * height * 4) as usize {
            pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect::<Vec<u8>>().into()
        } else {
            pixels.into()
        };
        let err = |e: &dyn std::fmt::Display| OcrError::Recognize(e.to_string());
        let source = ocrs::ImageSource::from_bytes(&rgb, (width, height)).map_err(|e| err(&e))?;
        let input = self.engine.prepare_input(source).map_err(|e| err(&e))?;
        let found = self.engine.detect_words(&input).map_err(|e| err(&e))?;
        let lines = self.engine.find_text_lines(&input, &found);
        let read = self.engine.recognize_text(&input, &lines).map_err(|e| err(&e))?;
        use ocrs::TextItem;
        let latin: Vec<Line> = read
            .into_iter()
            .flatten()
            .map(|line| Line {
                words: line
                    .words()
                    .map(|w| {
                        let r = w.bounding_rect();
                        Word { text: w.to_string(), rect: [r.left() as f32, r.top() as f32, r.right() as f32, r.bottom() as f32] }
                    })
                    .filter(|w| !w.text.trim().is_empty() && has_ink(&rgb, width, height, w.rect))
                    .collect(),
            })
            .filter(|l| !l.words.is_empty())
            .collect();
        let Some(arabic) = arabic else { return Ok(latin) };
        Ok(combine(latin, arabic.read_page(&rgb, width, height)))
    }
}

/// Put the two models' readings of a page together, line by line.
///
/// A line the Arabic model read as Arabic script is that line, whatever the Latin models made of
/// it (their reading of a Persian line is Latin letters that look like words, so nothing about
/// the letters can tell the two apart — the script can). A line the Arabic model did not read as
/// script keeps the Latin reading, unless that reading is rubbish, in which case the Arabic
/// model's reading is kept if it read anything at all.
///
/// Overlap is by box: the Latin detector's boxes for a Persian line are fragments of the line the
/// Arabic model read whole, so any Latin line that falls inside an Arabic line's box is replaced
/// by it.
fn combine(latin: Vec<Line>, arabic: Vec<crate::arabic::ReadLine>) -> Vec<Line> {
    let mut out: Vec<Line> = Vec::new();
    let mut used = vec![false; latin.len()];
    for ar in arabic {
        let script = crate::arabic::is_arabic_text(&ar.text);
        // Which Latin lines this Arabic line covers: any word of theirs inside its box.
        let mut inside = Vec::new();
        for (i, line) in latin.iter().enumerate() {
            if used[i] {
                continue;
            }
            if line.words.iter().any(|w| overlaps(w.rect, ar.rect)) {
                inside.push(i);
            }
        }
        // The Latin reading of the same stretch of page, for comparison.
        let latin_text: String = inside.iter().flat_map(|i| latin[*i].words.iter()).map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        let keep_arabic = script || (!inside.is_empty() && looks_unread(&latin_text));
        if keep_arabic && !ar.text.trim().is_empty() {
            for i in &inside {
                used[*i] = true;
            }
            // Word by word, each over its own ink: as one entry the whole line was one glyph to
            // search, select and copy.
            let words = if ar.words.is_empty() { vec![Word { text: ar.text, rect: ar.rect }] } else { ar.words };
            out.push(Line { words });
        }
    }
    for (i, line) in latin.into_iter().enumerate() {
        if !used[i] {
            out.push(line);
        }
    }
    // Reading order: top to bottom, then left to right.
    out.sort_by(|a, b| {
        let ay = a.words.first().map(|w| w.rect[1]).unwrap_or(0.0);
        let by = b.words.first().map(|w| w.rect[1]).unwrap_or(0.0);
        ay.total_cmp(&by)
    });
    out
}

/// Whether any pixel inside `rect` of an RGB image is ink ([`arabic::is_ink`]). The Latin models
/// read the strokes of a light grey watermark as letters (`C`, `O`, `B N` across a Persian page);
/// a word with no ink in its box is one of those.
fn has_ink(rgb: &[u8], width: u32, height: u32, rect: [f32; 4]) -> bool {
    let (w, h) = (width as usize, height as usize);
    if rgb.len() < w * h * 3 {
        return true;
    }
    let clamp = |v: f32, max: usize| (v.max(0.0) as usize).min(max);
    let (x0, y0, x1, y1) = (clamp(rect[0], w), clamp(rect[1], h), clamp(rect[2], w), clamp(rect[3], h));
    (y0..y1).any(|y| {
        (x0..x1).any(|x| {
            let i = (y * w + x) * 3;
            crate::arabic::is_ink(rgb[i], rgb[i + 1], rgb[i + 2])
        })
    })
}

/// Whether two `[x0, y0, x1, y1]` boxes share any area.
fn overlaps(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Whether a Latin model's reading of a line looks like the rubbish it produces on Arabic script:
/// short or wordless, with no vowel and no lowercase run of three letters, so `to a ` and `u u`
/// qualify while `Annual report` and `2019` do not.
pub fn looks_unread(text: &str) -> bool {
    let letters: Vec<char> = text.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if letters.is_empty() {
        return false;
    }
    // A reading has a vowel and a word of at least three letters; the rubbish the Latin models
    // make of Arabic script is vowel-less or wordless ("to a ", "u u", "|").
    let vowels = letters.iter().filter(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u' | 'y')).count();
    let longest = text.split(|c: char| !c.is_ascii_alphabetic()).map(|w| w.chars().filter(|c| c.is_ascii_lowercase()).count()).max().unwrap_or(0);
    vowels == 0 || longest < 3
}

/// A word placed on a page, in PDF user space: the bottom-left corner of its box, and the
/// vectors along its bottom edge (`across`, left → right as read) and its left edge (`up`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedWord {
    pub text: String,
    pub origin: [f64; 2],
    pub across: [f64; 2],
    pub up: [f64; 2],
}

impl PlacedWord {
    /// Place a pixel-space word with `to_user`, which maps an image pixel (x right, y down) to
    /// user space.
    pub fn place(word: &Word, to_user: impl Fn(f32, f32) -> [f64; 2]) -> PlacedWord {
        let [l, t, r, b] = word.rect;
        let o = to_user(l, b);
        let br = to_user(r, b);
        let tl = to_user(l, t);
        PlacedWord { text: word.text.clone(), origin: o, across: [br[0] - o[0], br[1] - o[1]], up: [tl[0] - o[0], tl[1] - o[1]] }
    }
}

/// Helvetica's ascender and descender (em fractions): a word box spans about this much.
const BOX_EM: f64 = 0.93;
const DESCENT: f64 = 0.21;
/// Helvetica's cap height and x-height (em fractions).
const CAP_HEIGHT: f64 = 0.718;
const X_HEIGHT: f64 = 0.523;

/// How far `text`'s ink reaches above and below the baseline, in em fractions: a word box is
/// tight around the ink, so "DT" spans the cap height only, "sun" the x-height, and "gap" reaches
/// down to the descender. Text without letters or digits keeps the full ascender-descender span.
fn ink_extent(text: &str) -> (f64, f64) {
    if !text.chars().any(char::is_alphanumeric) {
        return (BOX_EM - DESCENT, -DESCENT);
    }
    let tall = text
        .chars()
        .any(|c| c.is_uppercase() || c.is_ascii_digit() || "bdfhijklt!?/\\()[]{}|'\"#$%&@".contains(c) || (c.is_alphabetic() && !c.is_ascii()));
    let low = text.chars().any(|c| "gjpqy()[]{}|_".contains(c));
    (if tall { CAP_HEIGHT } else { X_HEIGHT }, if low { -DESCENT } else { 0.0 })
}

fn num(v: f64) -> String {
    let s = format!("{:.4}", if v.abs() < 1e-9 { 0.0 } else { v });
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

/// Whether `text` has Arabic-script letters (Persian, Arabic, Urdu): a word written right to left.
pub fn is_arabic_script(text: &str) -> bool {
    text.chars().any(|c| matches!(u32::from(c), 0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff | 0xfb50..=0xfdff | 0xfe70..=0xfeff))
}

/// The Arabic face's shapes of one layer's words: what the `/PCAr` Type 3 font holds and where
/// each glyph sits inside its word's box.
pub struct ArabicLayer {
    words: Vec<WordShape>,
}

/// One Arabic word's shaped glyphs, in drawing order (right to left).
struct WordShape {
    /// Which word of the layer this is, so the layer can find it again.
    word: usize,
    /// Each glyph's code in the font, where it starts along the word (a fraction of the word's
    /// width), its id, the characters it stands for, and its advance (a fraction of the word's
    /// width).
    glyphs: Vec<(u8, f64, u32, String, f64)>,
    /// The shaped run's advance, in em.
    advance: f64,
}

impl ArabicLayer {
    /// The resource name the layer draws the font with.
    pub const NAME: &'static str = "PCAr";

    /// Shape every Arabic-script word of `words` in the bundled Arabic face (Persian, Arabic,
    /// Urdu). `None` when there are none.
    ///
    /// A Type 3 font holds 255 codes, so each distinct glyph gets one code, shared by every word
    /// that draws it: a page of Persian draws a few thousand glyphs but only a couple of hundred
    /// different ones. (One code per drawn glyph overran the font on any real page, and the whole
    /// page's Persian was left out of the layer, leaving only the Latin models' rubbish.) A word
    /// whose new glyphs no longer fit is left out on its own, like a word no font can show.
    pub fn new(words: &[PlacedWord]) -> Option<Self> {
        let face = pdfcraft_fonts::document_arabic_font()?;
        let mut out = Vec::new();
        let mut codes: std::collections::HashMap<(u32, String), u8> = std::collections::HashMap::new();
        for (i, w) in words.iter().enumerate() {
            if !is_arabic_script(&w.text) {
                continue;
            }
            let Ok(run) = pdfcraft_fonts::source_shaping::shape(face.bytes, &w.text) else { continue };
            if run.glyphs.is_empty() || !(run.advance.is_finite() && run.advance > 0.0) {
                continue;
            }
            let mut fresh: Vec<(u32, String)> = Vec::new();
            for g in &run.glyphs {
                let key = (g.id.to_u32(), g.text.clone());
                if !codes.contains_key(&key) && !fresh.contains(&key) {
                    fresh.push(key);
                }
            }
            if codes.len() + fresh.len() > usize::from(u8::MAX) {
                continue;
            }
            for key in fresh {
                let Ok(code) = u8::try_from(codes.len() + 1) else { continue };
                codes.insert(key, code);
            }
            let mut glyphs = Vec::with_capacity(run.glyphs.len());
            for g in &run.glyphs {
                let Some(&code) = codes.get(&(g.id.to_u32(), g.text.clone())) else { continue };
                let advance = pdfcraft_fonts::arabic_glyph(g.id.to_u32()).map_or(0.0, |o| o.width);
                glyphs.push((code, g.position[0] / run.advance, g.id.to_u32(), g.text.clone(), advance / run.advance));
            }
            out.push(WordShape { word: i, glyphs, advance: run.advance });
        }
        (!out.is_empty()).then_some(ArabicLayer { words: out })
    }

    /// The glyphs of word `word` (its index in the layer's words), if it has Arabic in it.
    fn word(&self, word: usize) -> Option<&WordShape> {
        self.words.iter().find(|w| w.word == word)
    }
}

/// The `/PCAr` Type 3 font of `layer`: a code per glyph, drawn from the bundled Arabic face and
/// mapped back to its characters, so the layer carries Persian text and no font file is embedded.
pub fn arabic_font_object(doc: &mut pdfcraft_cos::Document, layer: &ArabicLayer) -> pdfcraft_cos::ObjRef {
    use pdfcraft_cos::{Dict, Object, PdfString, Stream};
    let mut charprocs = Dict::new();
    let mut differences = vec![Object::Int(1)];
    let mut widths = Vec::new();
    let mut bbox = [0.0f64; 4];
    let mut to_unicode = Vec::new();
    // Codes are shared by the words that draw the same glyph, and handed out in the order the
    // glyphs first appear: each code is defined once, in code order, as Differences and Widths
    // need.
    let mut defined = 0u8;
    for (code, _start, id, text, _advance) in layer.words.iter().flat_map(|w| &w.glyphs) {
        if *code <= defined {
            continue;
        }
        defined = *code;
        // Glyph space is 1000 units per em.
        let mut paths = Vec::new();
        let mut ink: Option<[f64; 4]> = None;
        if let Ok(g) = pdfcraft_fonts::arabic_glyph(*id) {
            for contour in &g.contours {
                for (j, p) in contour.iter().enumerate() {
                    paths.extend(format!("{} {} {}\n", num(p[0] * 1000.0), num(p[1] * 1000.0), if j == 0 { "m" } else { "l" }).bytes());
                }
                paths.extend_from_slice(b"h\n");
                ink = Some(ink.map_or(g.bbox, |a| [a[0].min(g.bbox[0]), a[1].min(g.bbox[1]), a[2].max(g.bbox[2]), a[3].max(g.bbox[3])]));
            }
        }
        let [x0, y0, x1, y1] =
            ink.map_or([0.0; 4], |b| [(b[0] * 1000.0).floor(), (b[1] * 1000.0).floor(), (b[2] * 1000.0).ceil(), (b[3] * 1000.0).ceil()]);
        bbox = [bbox[0].min(x0), bbox[1].min(y0), bbox[2].max(x1), bbox[3].max(y1)];
        let mut proc = format!("0 0 {} {} {} {} d1\n", num(x0), num(y0), num(x1), num(y1)).into_bytes();
        if !paths.is_empty() {
            proc.extend(paths);
            proc.extend_from_slice(b"f\n");
        }
        let glyph = format!("g{code:02X}");
        charprocs.set(glyph.clone().into_bytes(), Object::Ref(doc.add(Object::Stream(Stream::flate(Dict::new(), &proc)))));
        differences.push(Object::name(&glyph));
        // The glyph's own advance: a glyph 1000 units wide (a full em, as tall as the line) ran
        // past its word into the next one, so the word's box in the text took in its neighbours.
        let advance = pdfcraft_fonts::arabic_glyph(*id).map_or(0.0, |g| g.width);
        widths.push(Object::Real((advance * 1000.0).round()));
        if !text.is_empty() {
            let hex: String = text.encode_utf16().map(|u| format!("{u:04X}")).collect();
            to_unicode.push(format!("<{code:02X}> <{hex}>\n"));
        }
    }
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CMapType 2 def\n1 begincodespacerange\n<01> <FF>\nendcodespacerange\n",
    );
    // A CMap block holds at most 100 entries.
    for block in to_unicode.chunks(100) {
        cmap.push_str(&format!("{} beginbfchar\n{}endbfchar\n", block.len(), block.concat()));
    }
    cmap.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    let cmap = doc.add(Object::Stream(Stream::flate(Dict::new(), cmap.as_bytes())));
    let family = pdfcraft_fonts::document_arabic_font().map_or("Arabic", |f| f.family);
    let mut descriptor = Dict::new();
    descriptor.set(b"Type".to_vec(), Object::name("FontDescriptor"));
    descriptor.set(b"FontName".to_vec(), Object::name(&family.replace(' ', "")));
    descriptor.set(b"FontFamily".to_vec(), Object::String(PdfString::literal(family.as_bytes().to_vec())));
    descriptor.set(b"Flags".to_vec(), Object::Int(4));
    descriptor.set(b"ItalicAngle".to_vec(), Object::Int(0));
    let mut encoding = Dict::new();
    encoding.set(b"Type".to_vec(), Object::name("Encoding"));
    encoding.set(b"Differences".to_vec(), Object::Array(differences));
    let mut font = Dict::new();
    font.set(b"Type".to_vec(), Object::name("Font"));
    font.set(b"Subtype".to_vec(), Object::name("Type3"));
    font.set(b"FontDescriptor".to_vec(), Object::Ref(doc.add(Object::Dict(descriptor))));
    font.set(b"FontBBox".to_vec(), Object::Array(bbox.iter().map(|v| Object::Real(*v)).collect()));
    font.set(
        b"FontMatrix".to_vec(),
        Object::Array(vec![Object::Real(0.001), Object::Int(0), Object::Int(0), Object::Real(0.001), Object::Int(0), Object::Int(0)]),
    );
    font.set(b"FirstChar".to_vec(), Object::Int(1));
    font.set(b"LastChar".to_vec(), Object::Int(i64::from(widths.len() as u16)));
    font.set(b"Widths".to_vec(), Object::Array(widths));
    font.set(b"Encoding".to_vec(), Object::Dict(encoding));
    font.set(b"CharProcs".to_vec(), Object::Dict(charprocs));
    font.set(b"ToUnicode".to_vec(), Object::Ref(cmap));
    doc.add(Object::Dict(font))
}

/// Page content that writes `words` as invisible text in `/PCHelv` (standard Helvetica,
/// WinAnsiEncoding), each word stretched to its box so selection and search highlight the
/// right place. Marked content `/OCR` so it can be told apart from the page's own text.
///
/// Arabic-script words (Persian, Arabic, Urdu) can't be held by WinAnsiEncoding, so when
/// `arabic` names the page's [`arabic_font_object`] they are drawn glyph by glyph in it, each
/// over its own part of the word's box. Words neither font can show are left out rather than
/// written as `?`, which would put `?????` in the page for good.
pub fn text_layer(words: &[PlacedWord], arabic: Option<(&str, &ArabicLayer)>) -> Vec<u8> {
    // `3 Tr` and the font are graphics state, which `ET` doesn't reset: without `q … Q` they
    // would stay set for every later content stream on the page, so text added after OCR (a
    // header or footer) drew invisibly (#3029).
    let mut out = b"/OCR BMC\nq\nBT\n3 Tr\n/PCHelv 1 Tf\n".to_vec();
    for (i, w) in words.iter().enumerate() {
        if is_arabic_script(&w.text) {
            let Some((name, layer)) = arabic else { continue };
            let Some(shape) = layer.word(i) else { continue };
            if shape.glyphs.is_empty() {
                continue;
            }
            // The word's box in user space: the shaped run runs right to left, so glyph `s` sits
            // `s` of the word's width back from its right end, and ends there. The size is the
            // box's height, so each glyph is as tall as the word; it is squeezed or stretched
            // across so the word's glyphs fill its box and no more. The span's `/ActualText`
            // keeps the word in typing order for copy, search and reading aloud, which would
            // otherwise follow the glyphs right to left.
            let size = w.up[0].hypot(w.up[1]);
            let length = w.across[0].hypot(w.across[1]);
            if size <= 0.0 || length <= 0.0 || shape.advance <= 0.0 {
                continue;
            }
            // Text space at size `size`: the run's advance across is the word's length, an em up
            // is the box's height.
            let sx = 1.0 / (shape.advance * size);
            let (ax, ay, ux, uy) = (w.across[0] * sx, w.across[1] * sx, w.up[0] / size, w.up[1] / size);
            let logical: String = w.text.encode_utf16().map(|u| format!("{u:04X}")).collect();
            out.extend_from_slice(format!("/Span <</ActualText <FEFF{logical}>>> BDC\n").as_bytes());
            out.extend_from_slice(format!("/{name} {} Tf\n", num(size)).as_bytes());
            for (code, start, _, _, advance) in &shape.glyphs {
                let from = (1.0 - start - advance).max(0.0);
                let at = [w.origin[0] + w.across[0] * from, w.origin[1] + w.across[1] * from];
                out.extend_from_slice(format!("{} {} {} {} {} {} Tm ", num(ax), num(ay), num(ux), num(uy), num(at[0]), num(at[1])).as_bytes());
                out.extend(pdfcraft_fonts::literal(&[*code]));
                out.extend_from_slice(b" Tj\n");
            }
            out.extend_from_slice(b"EMC\n");
            // The gap to the next word of the line gets a space. One entry per word leaves no
            // letter gaps to measure word gaps against, so without it the line's words ran
            // together (`پسرستگارییک`) for copy, search and Read aloud.
            if let Some(next) = words.get(i + 1)
                && let Some(space) = space_between(w, next)
            {
                write_latin(&mut out, &space);
            }
            continue;
        }
        write_latin(&mut out, w);
    }
    out.extend_from_slice(b"ET\nQ\nEMC\n");
    out
}

/// One word in `/PCHelv`, stretched to its box. Words the font can't show are left out.
fn write_latin(out: &mut Vec<u8>, w: &PlacedWord) {
    let (top, bottom) = ink_extent(&w.text);
    if pdfcraft_fonts::first_undrawable(&w.text).is_some() {
        return;
    }
    let width = helvetica_width(&w.text, 1.0);
    let height = w.up[0].hypot(w.up[1]);
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    // The em square: the word's own ink (cap height or x-height, descenders or not) spans the
    // box, so the text is as tall as the scanned word; its width is stretched to fit the word.
    let em = [w.up[0] / (top - bottom), w.up[1] / (top - bottom)];
    let ax = [w.across[0] / width, w.across[1] / width];
    let o = [w.origin[0] - em[0] * bottom, w.origin[1] - em[1] * bottom];
    let m = [ax[0], ax[1], em[0], em[1], o[0], o[1]];
    out.extend_from_slice(b"/PCHelv 1 Tf\n");
    let nums: Vec<String> = m.iter().map(|v| num(*v)).collect();
    out.extend_from_slice(nums.join(" ").as_bytes());
    out.extend_from_slice(b" Tm ");
    out.extend(pdfcraft_fonts::literal(&pdfcraft_fonts::win_ansi(&w.text)));
    out.extend_from_slice(b" Tj\n");
}

/// The space between Arabic-script word `w` and the next one, `next`, when that one is on the same
/// line and further along it (to its left): a blank word over the gap between them, or a narrow
/// one where they touch.
fn space_between(w: &PlacedWord, next: &PlacedWord) -> Option<PlacedWord> {
    if !is_arabic_script(&next.text) {
        return None;
    }
    let (len, h) = (w.across[0].hypot(w.across[1]), w.up[0].hypot(w.up[1]));
    if len <= 0.0 || h <= 0.0 {
        return None;
    }
    let u = [w.across[0] / len, w.across[1] / len];
    let v = [w.up[0] / h, w.up[1] / h];
    let along = |p: [f64; 2]| p[0] * u[0] + p[1] * u[1];
    let rise = |p: [f64; 2]| p[0] * v[0] + p[1] * v[1];
    let (left, right) = (along(w.origin), along(next.origin) + next.across[0].hypot(next.across[1]));
    if (rise(w.origin) - rise(next.origin)).abs() > h * 0.5 || right > left + h * 0.5 {
        return None;
    }
    let width = (left - right).max(h * 0.1);
    let start = (left + right - width) / 2.0 - left;
    Some(PlacedWord {
        text: " ".into(),
        origin: [w.origin[0] + u[0] * start, w.origin[1] + u[1] * start],
        across: [u[0] * width, u[1] * width],
        up: w.up,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_of_a_persian_line_are_entries_of_their_own_with_spaces_between() {
        if pdfcraft_fonts::document_arabic_font().is_none() {
            eprintln!("skipping: this build has no Arabic face");
            return;
        }
        // `سلام دنیا`: the first word on the right, the second to its left, a gap between.
        let words = [
            PlacedWord { text: "سلام".into(), origin: [300.0, 700.0], across: [60.0, 0.0], up: [0.0, 20.0] },
            PlacedWord { text: "دنیا".into(), origin: [230.0, 700.0], across: [60.0, 0.0], up: [0.0, 20.0] },
        ];
        let layer = ArabicLayer::new(&words).expect("shaped");
        let content = String::from_utf8_lossy(&text_layer(&words, Some(("PCAr", &layer)))).into_owned();
        assert_eq!(content.matches("/ActualText").count(), 2, "one entry per word: {content}");
        assert_eq!(content.matches("( ) Tj").count(), 1, "a space between them: {content}");
        // The space sits in the gap, between 290 and 300.
        let before: Vec<&str> = content.split("( ) Tj").next().unwrap().split_whitespace().collect();
        let tm = before.iter().rposition(|t| *t == "Tm").unwrap();
        let x: f64 = before[tm - 2].parse().unwrap();
        assert!((289.0..300.0).contains(&x), "{x}");
    }

    #[test]
    fn places_words_through_the_mapping() {
        // 2 pixels per point, page 612 × 792, y flipped.
        let to_user = |x: f32, y: f32| [x as f64 / 2.0, 792.0 - y as f64 / 2.0];
        let w = PlacedWord::place(&Word { text: "Hello".into(), rect: [100.0, 200.0, 300.0, 240.0] }, to_user);
        assert_eq!(w.origin, [50.0, 672.0]);
        assert_eq!(w.across, [100.0, 0.0]);
        assert_eq!(w.up, [0.0, 20.0]);
    }

    /// The text layer is Helvetica in WinAnsiEncoding: every character the model can recognise
    /// must be one it can hold, or recognised text would be saved as `?`. A model with a wider
    /// alphabet (Chinese, for example) needs a text layer in another font first.
    #[test]
    fn the_model_alphabet_fits_the_text_layer_font() {
        assert_eq!(pdfcraft_fonts::first_undrawable(ALPHABET), None);
    }

    #[test]
    fn persian_words_are_written_in_the_arabic_font_and_never_as_question_marks() {
        let arabic = PlacedWord { text: "سلام".into(), origin: [10.0, 20.0], across: [30.0, 0.0], up: [0.0, 9.3] };
        let latin = PlacedWord { text: "Hi".into(), origin: [50.0, 20.0], across: [10.0, 0.0], up: [0.0, 9.3] };
        let words = [arabic, latin];
        let Some(layer) = ArabicLayer::new(&words) else {
            eprintln!("skipping: this build has no Arabic face");
            return;
        };
        let s = String::from_utf8(text_layer(&words, Some(("PCAr", &layer)))).unwrap();
        assert!(!s.contains('?'), "{s}");
        assert!(s.contains("/PCAr 9.3 Tf"), "{s}");
        assert!(s.contains("(Hi) Tj"), "{s}");
        // Without the font the Persian word is left out, never written as `?`.
        let alone = String::from_utf8(text_layer(&words[..1], None)).unwrap();
        assert!(!alone.contains('?') && !alone.contains("Tj"), "{alone}");
    }

    /// A real page of Persian: far more glyphs than a Type 3 font has codes. Every word is still
    /// written in the Arabic font, glyphs shared between words share a code, and each code is
    /// defined once.
    #[test]
    fn a_full_page_of_persian_stays_in_the_layer() {
        let line = "از اینکه به من پیوستید متشکرم و از شما پروفسور هالیفولک متشکرم که امشب به ما پیوستید";
        let words: Vec<PlacedWord> = (0..40)
            .flat_map(|row| line.split(' ').enumerate().map(move |(i, t)| (row, i, t)))
            .map(|(row, i, t)| PlacedWord {
                text: t.into(),
                origin: [500.0 - 30.0 * i as f64, 700.0 - 15.0 * row as f64],
                across: [25.0, 0.0],
                up: [0.0, 10.0],
            })
            .collect();
        if pdfcraft_fonts::document_arabic_font().is_none() {
            eprintln!("skipping: this build has no Arabic face");
            return;
        }
        let layer = ArabicLayer::new(&words).expect("a page of Persian has a layer");
        let drawn: usize = layer.words.iter().map(|w| w.glyphs.len()).sum();
        assert!(drawn > 255, "the page draws {drawn} glyphs");
        assert_eq!(layer.words.len(), words.len(), "every Persian word is in the layer");
        let s = String::from_utf8(text_layer(&words, Some(("PCAr", &layer)))).unwrap();
        assert_eq!(s.matches("/ActualText").count(), words.len());
        let mut doc = pdfcraft_cos::Document::new_empty();
        let font = arabic_font_object(&mut doc, &layer);
        let pdfcraft_cos::Object::Dict(d) = &*doc.get(font) else { panic!("font") };
        let Some(pdfcraft_cos::Object::Array(widths)) = d.get(b"Widths") else { panic!("widths") };
        let codes = layer.words.iter().flat_map(|w| &w.glyphs).map(|g| g.0).max().unwrap();
        assert_eq!(widths.len(), usize::from(codes), "one width per code, each defined once");
    }

    #[test]
    fn text_layer_is_invisible_text_fitted_to_each_box() {
        let w = PlacedWord { text: "Hi".into(), origin: [10.0, 20.0], across: [30.0, 0.0], up: [0.0, 9.3] };
        let s = String::from_utf8(text_layer(&[w], None)).unwrap();
        assert!(s.contains("3 Tr") && s.contains("/PCHelv 1 Tf"), "{s}");
        let width = helvetica_width("Hi", 1.0);
        // "Hi" has no descender: its box spans the cap height, from the baseline up.
        assert!(s.contains(&format!("{} 0 0 {} 10 20 Tm (Hi) Tj", num(30.0 / width), num(9.3 / CAP_HEIGHT))), "{s}");
        assert!(s.starts_with("/OCR BMC") && s.ends_with("EMC\n"));
    }

    /// #3029: the layer's invisible rendering mode and font end with the layer. Every operator
    /// that sets them sits inside a `q … Q` pair that the layer closes itself, so content drawn
    /// after it on the page starts from the graphics state it had before.
    #[test]
    fn the_layer_restores_the_graphics_state_it_changes() {
        let w = PlacedWord { text: "Hi".into(), origin: [10.0, 20.0], across: [30.0, 0.0], up: [0.0, 9.3] };
        let s = String::from_utf8(text_layer(&[w], None)).unwrap();
        let mut depth = 0_i32;
        for token in s.split_ascii_whitespace() {
            match token {
                "q" => depth += 1,
                "Q" => depth -= 1,
                "Tr" | "Tf" | "Tm" => assert!(depth > 0, "`{token}` outside q … Q in {s:?}"),
                _ => {}
            }
            assert!(depth >= 0, "unbalanced Q in {s:?}");
        }
        assert_eq!(depth, 0, "the layer leaves a q open: {s:?}");
    }

    /// A word box is tight around the ink, so the text's size and baseline come from the letters:
    /// capitals, lowercase without ascenders, descenders.
    #[test]
    fn the_text_is_as_tall_as_the_scanned_word() {
        assert_eq!(ink_extent("DT"), (CAP_HEIGHT, 0.0));
        assert_eq!(ink_extent("402337"), (CAP_HEIGHT, 0.0));
        assert_eq!(ink_extent("sun"), (X_HEIGHT, 0.0));
        assert_eq!(ink_extent("gap"), (X_HEIGHT, -DESCENT));
        assert_eq!(ink_extent("Gallus.Ze@camtel.cm"), (CAP_HEIGHT, 0.0));
        assert_eq!(ink_extent("Corporation"), (CAP_HEIGHT, -DESCENT));
        assert_eq!(ink_extent("--"), (BOX_EM - DESCENT, -DESCENT));
        let w = PlacedWord { text: "gap".into(), origin: [0.0, 100.0], across: [20.0, 0.0], up: [0.0, 7.3] };
        let s = String::from_utf8(text_layer(&[w], None)).unwrap();
        let em = 7.3 / (X_HEIGHT + DESCENT);
        assert!(s.contains(&format!(" 0 0 {} 0 {} Tm (gap) Tj", num(em), num(100.0 + em * DESCENT))), "{s}");
    }

    #[test]
    fn rotated_pages_keep_the_reading_direction() {
        // A page turned 90°: image x runs up the page.
        let to_user = |x: f32, y: f32| [y as f64, x as f64];
        let w = PlacedWord::place(&Word { text: "Up".into(), rect: [0.0, 0.0, 50.0, 10.0] }, to_user);
        assert_eq!(w.across, [0.0, 50.0]);
        assert_eq!(w.up, [-10.0, 0.0]);
    }

    /// The current ONNX pair wins when an installation also retains both legacy models.
    #[test]
    fn model_discovery_prefers_the_complete_onnx_pair() {
        let dir = tempfile::tempdir().unwrap();
        for file in ["text-detection.onnx", "text-recognition.onnx"] {
            std::fs::write(dir.path().join(file), b"model").unwrap();
        }
        let expected = Some(Models { detection: dir.path().join("text-detection.onnx"), recognition: dir.path().join("text-recognition.onnx") });
        assert_eq!(Models::in_dir(dir.path()), expected, "a complete ONNX pair is sufficient");
        for file in ["text-detection.rten", "text-recognition.rten"] {
            std::fs::write(dir.path().join(file), b"model").unwrap();
        }
        assert_eq!(Models::in_dir(dir.path()), expected, "the complete ONNX pair takes precedence over legacy models");
    }

    /// An interrupted ONNX update still permits an intact legacy pair in the same directory.
    #[test]
    fn model_discovery_falls_back_to_legacy_when_the_onnx_pair_is_incomplete() {
        for current in ["text-detection.onnx", "text-recognition.onnx"] {
            let dir = tempfile::tempdir().unwrap();
            for file in [current, "text-detection.rten", "text-recognition.rten"] {
                std::fs::write(dir.path().join(file), b"model").unwrap();
            }
            assert_eq!(
                Models::in_dir(dir.path()),
                Some(Models { detection: dir.path().join("text-detection.rten"), recognition: dir.path().join("text-recognition.rten") }),
                "{current} alone must not hide a complete legacy pair"
            );
        }
    }

    /// Detection and recognition must come from one complete format pair, never a mixed update.
    #[test]
    fn model_discovery_refuses_mixed_format_pairs() {
        for pair in [["text-detection.onnx", "text-recognition.rten"], ["text-detection.rten", "text-recognition.onnx"]] {
            let dir = tempfile::tempdir().unwrap();
            for file in pair {
                std::fs::write(dir.path().join(file), b"model").unwrap();
            }
            assert_eq!(Models::in_dir(dir.path()), None, "{pair:?} is not a complete model pair");
        }
    }

    /// Existing source builds and PDFCRAFT_MODELS overrides retain their complete RTEN pair.
    #[test]
    fn model_discovery_keeps_legacy_only_installations() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Models::in_dir(dir.path()), None);
        std::fs::write(dir.path().join("text-detection.rten"), b"model").unwrap();
        assert_eq!(Models::in_dir(dir.path()), None, "one legacy model is incomplete");
        std::fs::write(dir.path().join("text-recognition.rten"), b"model").unwrap();
        assert_eq!(
            Models::in_dir(dir.path()),
            Some(Models { detection: dir.path().join("text-detection.rten"), recognition: dir.path().join("text-recognition.rten") })
        );
    }

    /// #103: every release package's layout puts the models where the installed app looks.
    /// Mirrors packaging/{windows/package.ps1,macos/package.sh,linux/package.sh,freebsd/package.sh}.
    #[test]
    fn finds_the_models_in_every_release_package_layout() {
        let base = std::env::temp_dir().join(format!("pdfcraft-ocr-layouts-{}", std::process::id()));
        let layouts = [
            ("windows", "PdfCraft", "PdfCraft/models"),
            ("macos", "PdfCraft.app/Contents/MacOS", "PdfCraft.app/Contents/Resources/models"),
            ("linux-deb-rpm", "usr/bin", "usr/share/pdfcraft/models"),
            ("linux-tar", "pdfcraft-1.0.0-linux-x86_64/bin", "pdfcraft-1.0.0-linux-x86_64/share/pdfcraft/models"),
            ("appimage", "PdfCraft.AppDir/usr/bin", "PdfCraft.AppDir/usr/share/pdfcraft/models"),
            ("flatpak", "app/bin", "app/share/pdfcraft/models"),
            ("freebsd", "usr/local/bin", "usr/local/share/pdfcraft/models"),
        ];
        for (name, exe_dir, models_dir) in layouts {
            let root = base.join(name);
            let (exe_dir, models_dir) = (root.join(exe_dir), root.join(models_dir));
            std::fs::create_dir_all(&exe_dir).unwrap();
            std::fs::create_dir_all(&models_dir).unwrap();
            let found = || Models::dirs_beside_exe(&exe_dir).iter().find_map(|d| Models::in_dir(d));
            assert_eq!(found(), None, "{name}: no models yet");
            for file in [DETECTION_MODEL, RECOGNITION_MODEL] {
                std::fs::write(models_dir.join(file), b"model").unwrap();
            }
            let models = found().unwrap_or_else(|| panic!("{name}: models in {} not found", models_dir.display()));
            assert_eq!(models.detection.canonicalize().unwrap(), models_dir.join(DETECTION_MODEL).canonicalize().unwrap(), "{name}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The message tells end users what to do; release builds have no cargo.
    #[test]
    fn the_alphabet_is_the_trained_one() {
        let chars: Vec<char> = ALPHABET.chars().collect();
        assert_eq!(chars.len(), 96);
        // The euro sign follows the ASCII punctuation (class 44; 0 is the CTC blank), not a second E.
        assert_eq!(chars.iter().position(|&c| c == '€'), Some(43));
        assert_eq!(chars.iter().filter(|&&c| c == 'E').count(), 1);
    }

    #[test]
    fn missing_models_message_is_for_end_users() {
        let message = OcrError::NoModels.to_string();
        assert!(!message.contains("cargo") && message.contains("PDFCRAFT_MODELS"), "{message}");
    }

    /// End to end on rendered text, when the models are installed (`cargo xtask models`).
    #[test]
    fn reads_rendered_text() {
        let Some(models) = Models::find() else {
            eprintln!("skipped: OCR models not installed");
            return;
        };
        let ocr = Ocr::load(&models).unwrap();
        let (w, h, px) = test_image::hello();
        let lines = ocr.recognize(&px, w, h).unwrap();
        let text: Vec<String> = lines.iter().map(Line::text).collect();
        assert!(text.iter().any(|t| t.contains("HELL") && t.contains("WOR")), "{text:?}");
        let word = lines.iter().flat_map(|l| &l.words).find(|w| w.text.contains("HELL")).unwrap();
        assert!(word.rect[0] >= 10.0 && word.rect[0] < 60.0, "{word:?}");
    }

    mod test_image {
        /// "HELLO WORLD" drawn with blocky 5×7 letters, 4 pixels per dot, black on white.
        pub fn hello() -> (u32, u32, Vec<u8>) {
            const GLYPHS: &[(char, [&str; 7])] = &[
                ('H', ["X...X", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"]),
                ('E', ["XXXXX", "X....", "X....", "XXXX.", "X....", "X....", "XXXXX"]),
                ('L', ["X....", "X....", "X....", "X....", "X....", "X....", "XXXXX"]),
                ('O', [".XXX.", "X...X", "X...X", "X...X", "X...X", "X...X", ".XXX."]),
                ('W', ["X...X", "X...X", "X...X", "X.X.X", "X.X.X", "XX.XX", "X...X"]),
                ('R', ["XXXX.", "X...X", "X...X", "XXXX.", "X.X..", "X..X.", "X...X"]),
                ('D', ["XXXX.", "X...X", "X...X", "X...X", "X...X", "X...X", "XXXX."]),
            ];
            let text = "HELLO WORLD";
            let (dot, x0, y0) = (4u32, 40u32, 40u32);
            let (w, h) = (x0 * 2 + text.len() as u32 * 6 * dot, y0 * 2 + 7 * dot);
            let mut px = vec![255u8; (w * h * 4) as usize];
            for (i, c) in text.chars().enumerate() {
                let Some((_, rows)) = GLYPHS.iter().find(|g| g.0 == c) else { continue };
                for (ry, row) in rows.iter().enumerate() {
                    for (rx, b) in row.bytes().enumerate() {
                        if b != b'X' {
                            continue;
                        }
                        for dy in 0..dot {
                            for dx in 0..dot {
                                let x = x0 + (i as u32 * 6 + rx as u32) * dot + dx;
                                let y = y0 + ry as u32 * dot + dy;
                                let o = ((y * w + x) * 4) as usize;
                                px[o..o + 3].copy_from_slice(&[0, 0, 0]);
                            }
                        }
                    }
                }
            }
            (w, h, px)
        }
    }
}
