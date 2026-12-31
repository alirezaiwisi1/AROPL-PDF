//! Shaping an explicitly selected source/document face, with OpenType features and UAX #9.
use harfrust::{Buffer, ClusterLevel, Direction, ShapeOptions, ShaperFont};
use skrifa::instance::{LocationRef, Size};
use skrifa::raw::TableProvider;
use skrifa::{FontRef, GlyphId, MetadataProvider};
use unicode_bidi::{Level, ParagraphBidiInfo};

#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    pub id: GlyphId,
    pub position: [f64; 2],
    pub text: String,
}
#[derive(Clone, Debug)]
pub struct ShapedRun {
    pub glyphs: Vec<ShapedGlyph>,
    pub advance: f64,
}

/// Complex scripts/marks require shaping instead of independently encoding characters.
pub fn required(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(u32::from(c), 0x0300..=0x036f | 0x0590..=0x0fff | 0x1780..=0x17ff | 0x200c..=0x200f | 0x202a..=0x202e | 0x2066..=0x2069))
}

/// A face read for shaping: harfrust's font, which holds the face's data and its parsed layout
/// tables, and that same data, shared with the font (an `Arc` or a `'static` slice, not a copy),
/// for the tables harfrust does not read and for [`shape`]'s cache. Make one per face and shape
/// every run of it with [`shape_with`] (an OCR layer shapes every word of a page in the same face).
#[derive(Clone)]
pub struct ShapingFace {
    font: harfrust::Font,
    bytes: harfrust::font::Blob,
}

impl ShapingFace {
    /// A face over bytes that live as long as the program (a bundled font): nothing is copied.
    pub fn new_static(bytes: &'static [u8]) -> Option<ShapingFace> {
        Self::from_blob(bytes.into())
    }

    /// A face over a copy of `bytes`.
    pub fn new(bytes: &[u8]) -> Option<ShapingFace> {
        Self::from_blob(bytes.to_vec().into())
    }

    fn from_blob(bytes: harfrust::font::Blob) -> Option<ShapingFace> {
        Some(ShapingFace { font: harfrust::Font::new(bytes.clone(), 0)?, bytes })
    }

    /// The face's own data.
    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Shape `text` in the face `bytes`. A caller shaping many runs of one face makes a
/// [`ShapingFace`] once and uses [`shape_with`].
pub fn shape(bytes: &[u8], text: &str) -> Result<ShapedRun, String> {
    if let Some(early) = check(text) {
        return early;
    }
    shape_with(&shaping_face(bytes).ok_or("the font cannot be read for shaping")?, text)
}

/// The answer for a row [`shape`] does not shape: one too long or of several lines, or empty.
fn check(text: &str) -> Option<Result<ShapedRun, String>> {
    if text.len() > 262_144 || text.contains(['\n', '\r']) {
        return Some(Err("shape one bounded text row at a time".into()));
    }
    text.is_empty().then(|| Ok(ShapedRun { glyphs: Vec::new(), advance: 0.0 }))
}

/// [`shape`] in a face already read.
pub fn shape_with(face: &ShapingFace, text: &str) -> Result<ShapedRun, String> {
    if let Some(early) = check(text) {
        return early;
    }
    let tables = FontRef::new(face.bytes()).map_err(|e| e.to_string())?;
    if text.chars().any(|c| matches!(u32::from(c), 0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x0fff | 0x1780..=0x17ff)) && tables.gsub().is_err() {
        return Err("the source subset has no contextual substitution tables; select its full font".into());
    }
    let font = &face.font;
    let shaper = ShaperFont::new(font);
    let em = f64::from(font.units_per_em().max(1));
    let base = if unicode_bidi::get_base_direction(text) == unicode_bidi::Direction::Rtl { Level::rtl() } else { Level::ltr() };
    let bidi = ParagraphBidiInfo::new(text, Some(base));
    let (levels, runs) = bidi.visual_runs(0..text.len());
    let mut glyphs = Vec::new();
    let mut x = 0.0;
    for run in runs {
        let Some(input) = text.get(run.clone()) else { continue };
        let rtl = levels.get(run.start).is_some_and(Level::is_rtl);
        let mut buffer = Buffer::new();
        buffer.push_str(input);
        buffer.set_cluster_level(ClusterLevel::MonotoneGraphemes);
        buffer.set_direction(if rtl { Direction::RightToLeft } else { Direction::LeftToRight });
        buffer.guess_segment_properties();
        harfrust::shape(&shaper, &mut buffer, ShapeOptions::new()).map_err(|e| e.to_string())?;
        let output = &buffer;
        let mut starts: Vec<_> = output.glyph_infos().iter().map(|g| g.cluster as usize).collect();
        starts.sort_unstable();
        starts.dedup();
        let mut seen = std::collections::HashSet::new();
        for (g, p) in output.glyph_infos().iter().zip(output.glyph_positions()) {
            if g.glyph_id == 0 {
                return Err("the full font lacks a required contextual glyph; choose the complete source face".into());
            }
            let start = g.cluster as usize;
            let end = starts.get(starts.partition_point(|i| *i <= start)).copied().unwrap_or(input.len());
            let logical = if seen.insert(start) { input.get(start..end).unwrap_or_default().to_string() } else { String::new() };
            glyphs.push(ShapedGlyph {
                id: GlyphId::new(g.glyph_id),
                position: [x + f64::from(p.x_offset) / em, f64::from(p.y_offset) / em],
                text: logical,
            });
            x += f64::from(p.x_advance) / em;
        }
    }
    if !x.is_finite() || glyphs.len() > 65_534 {
        return Err("shaped row exceeds its geometry budget".into());
    }
    Ok(ShapedRun { glyphs, advance: x })
}

/// The face for `bytes`, for [`shape`]. The last face shaped on this thread is kept: it holds one
/// copy of the data, shared with its font, which is what a new call is compared against.
fn shaping_face(bytes: &[u8]) -> Option<ShapingFace> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<ShapingFace>> = const { std::cell::RefCell::new(None) };
    }
    LAST.with_borrow_mut(|last| {
        if let Some(face) = last.as_ref()
            && face.bytes() == bytes
        {
            return Some(face.clone());
        }
        let face = ShapingFace::new(bytes)?;
        *last = Some(face.clone());
        Some(face)
    })
}

/// A bounded outline of glyph `id` from the same font bytes that shaped it, in em units.
/// [`crate::GlyphError::Missing`] for a glyph the font lacks, [`crate::GlyphError::TooComplex`]
/// for one whose outline is past the drawing budget.
pub fn outline(bytes: &[u8], id: GlyphId) -> Result<crate::GlyphOutline, crate::GlyphError> {
    let font = FontRef::new(bytes).map_err(|_| crate::GlyphError::Missing)?;
    if font.maxp().map_or(true, |m| id.to_u32() >= u32::from(m.num_glyphs())) {
        return Err(crate::GlyphError::Missing);
    }
    let loc = LocationRef::default();
    let scale = 1.0 / font.metrics(Size::unscaled(), loc).units_per_em.max(1) as f64;
    let width = font.glyph_metrics(Size::unscaled(), loc).advance_width(id).unwrap_or(0.0) as f64 * scale;
    if font.outline_glyphs().get(id).is_none() {
        return Ok(crate::GlyphOutline { contours: Vec::new(), width, bbox: [0.0, 0.0, width, 0.0] });
    }
    crate::script::bounded_outline(&font, id, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The face kept for the next call holds one copy of the bytes, shared by the font and the
    /// comparison (a copy kept beside it held a 16 MB face twice per thread); the same bytes again
    /// make no new copy.
    #[test]
    fn the_kept_face_holds_its_bytes_once() {
        let bytes = crate::document_arabic_font().expect("bundled Arabic face").bytes;
        let first = shaping_face(bytes).expect("face");
        assert_eq!(first.bytes(), bytes);
        assert!(!std::ptr::eq(first.bytes(), bytes), "a borrowed slice is copied once, into the font");
        let again = shaping_face(bytes).expect("face");
        assert!(std::ptr::eq(first.bytes(), again.bytes()), "the kept font's own bytes are reused");
        // A face over bundled bytes copies nothing.
        let fixed = ShapingFace::new_static(bytes).expect("face");
        assert!(std::ptr::eq(fixed.bytes(), bytes));
        // The bytes a face holds are the font's own data, shared rather than copied again.
        for face in [&first, &fixed] {
            let harfrust::font::Source::Blob(data) = face.font.source() else { panic!("the font is read from the face's bytes") };
            assert!(std::ptr::eq(&**data, face.bytes()));
        }
    }

    /// A row [`shape`] does not shape is answered before the font is read: an empty row is empty
    /// whatever the bytes, a row of several lines is refused as such.
    #[test]
    fn a_row_not_shaped_is_answered_before_the_font_is_read() {
        let run = shape(b"not a font", "").expect("an empty row");
        assert!(run.glyphs.is_empty() && run.advance == 0.0);
        assert_eq!(shape(b"not a font", "a\nb").err().as_deref(), Some("shape one bounded text row at a time"));
    }
}
