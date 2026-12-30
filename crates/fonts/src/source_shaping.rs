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

pub fn shape(bytes: &[u8], text: &str) -> Result<ShapedRun, String> {
    if text.len() > 262_144 || text.contains(['\n', '\r']) {
        return Err("shape one bounded text row at a time".into());
    }
    if text.is_empty() {
        return Ok(ShapedRun { glyphs: Vec::new(), advance: 0.0 });
    }
    let face = FontRef::new(bytes).map_err(|e| e.to_string())?;
    if text.chars().any(|c| matches!(u32::from(c), 0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x0fff | 0x1780..=0x17ff)) && face.gsub().is_err() {
        return Err("the source subset has no contextual substitution tables; select its full font".into());
    }
    let font = shaping_font(bytes).ok_or("the font cannot be read for shaping")?;
    let shaper = ShaperFont::new(&font);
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

/// harfrust's font for `bytes`. harfrust owns its font data and keeps its layout tables with it,
/// so the last face shaped on this thread is kept (compared by content, which is cheap next to
/// reading its tables again): an OCR layer shapes every word of a page in the same face.
fn shaping_font(bytes: &[u8]) -> Option<harfrust::Font> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(Vec<u8>, harfrust::Font)>> = const { std::cell::RefCell::new(None) };
    }
    LAST.with_borrow_mut(|last| {
        if let Some((kept, font)) = last.as_ref()
            && kept.as_slice() == bytes
        {
            return Some(font.clone());
        }
        let font = harfrust::Font::new(bytes.to_vec(), 0)?;
        *last = Some((bytes.to_vec(), font.clone()));
        Some(font)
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
