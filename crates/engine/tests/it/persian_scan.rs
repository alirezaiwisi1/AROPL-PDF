//! Persian OCR end to end, the way the phone does it: a *scanned page* (an image of Persian text),
//! Recognise text, then the page's text layer read back — that layer is what search, select and
//! Read aloud use.
//!
//! The page image is drawn from the bundled Arabic face's own shaped outlines (no font renderer,
//! no external tool), so the test needs nothing but the models.

use std::path::PathBuf;

use pdfcraft_engine::ocr::{self, OcrSettings};
use pdfcraft_engine::{Session};
use pdfcraft_render::{PageRenderer, RenderRequest, RequestKind};

/// Draw shaped Persian text on a white page-sized image, right to left, one line per string.
fn persian_page(lines: &[&str], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let mut pixels = vec![255u8; (width * height * 3) as usize];
    let font_size = (height as f64 / (lines.len() as f64 * 2.2)).min(64.0).max(16.0);
    let step = font_size * 1.8;
    let top = font_size * 1.4;
    for (n, text) in lines.iter().enumerate() {
        let face = pdfcraft_fonts::document_arabic_font().expect("arabic face");
        let run = pdfcraft_fonts::source_shaping::shape(face.bytes, text).expect("shape");
        if run.advance <= 0.0 {
            continue;
        }
        // Right to left: the run starts at the right margin.
        let left = width as f64 - 24.0 - run.advance * font_size;
        let baseline = top + n as f64 * step;
        for g in &run.glyphs {
            let Ok(outline) = pdfcraft_fonts::arabic_glyph(g.id.to_u32()) else { continue };
            let pen = left + g.position[0] * font_size;
            let base = baseline - g.position[1] * font_size;
            let x0 = (pen + outline.bbox[0] * font_size - 1.0).max(0.0) as u32;
            let x1 = ((pen + outline.bbox[2] * font_size + 1.0) as u32).min(width);
            let y0 = ((base - outline.bbox[3] * font_size - 1.0).max(0.0)) as u32;
            let y1 = ((base - outline.bbox[1] * font_size + 1.0) as u32).min(height);
            for y in y0..y1 {
                let fy = (base - (y as f64 + 0.5)) / font_size;
                for x in x0..x1 {
                    let fx = (x as f64 + 0.5 - pen) / font_size;
                    let mut inside = false;
                    for c in &outline.contours {
                        let mut j = c.len().wrapping_sub(1);
                        for i in 0..c.len() {
                            let (ax, ay) = (c[i][0], c[i][1]);
                            let (bx, by) = (c[j][0], c[j][1]);
                            if (ay > fy) != (by > fy) && fx < (bx - ax) * (fy - ay) / (by - ay) + ax {
                                inside = !inside;
                            }
                            j = i;
                        }
                    }
                    if inside {
                        let i = ((y * width + x) * 3) as usize;
                        pixels[i] = 0;
                        pixels[i + 1] = 0;
                        pixels[i + 2] = 0;
                    }
                }
            }
        }
    }
    (pixels, width, height)
}

/// PNG bytes for RGB pixels.
fn png(pixels: &[u8], w: u32, h: u32) -> Vec<u8> {
    let rgba: Vec<u8> = pixels.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    pdfcraft_engine::export::encode_png(w, h, &rgba).expect("png")
}

/// The page's text layer, as Read aloud and search see it.
fn page_text(s: &Session, id: pdfcraft_engine::DocId) -> String {
    let doc = s.get(id).unwrap();
    let out = PageRenderer::new(doc.bytes.clone(), Default::default())
        .render(RenderRequest { page: 0, kind: RequestKind::Text, scale: 1.0, ..Default::default() });
    let Some(text) = out.text else { return String::new() };
    // Join every glyph's text, as the renderer hands them out.
    text.glyphs.iter().map(|g| g.text.as_str()).collect::<Vec<_>>().join(" ")
}

#[test]
fn a_persian_scan_gives_persian_text_to_read_aloud() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    if !pdfcraft_ocr::arabic::available(&dir) {
        eprintln!("skipping: the Persian (Ketab OCR) model is not in assets/models");
        return;
    }
    if !ocr::available() {
        eprintln!("skipping: the Latin OCR models are not installed");
        return;
    }
    // A scan: an image of Persian text, no text layer of its own.
    let lines = ["گزارش سالانه شرکت نمونه", "این متن برای آزمایش است"];
    let (rgb, w, h) = persian_page(&lines, 620, 240);
    let mut s = Session::new();
    let doc = s.create_from_images(&[("scan.png".into(), png(&rgb, w, h))]).unwrap();
    let id = s.open("scan.pdf", None, doc, None).unwrap();
    assert_eq!(page_text(&s, id).trim(), "", "a scan has no text layer to begin with");

    let found = s.recognize_text(id, &[0], OcrSettings::default()).expect("recognize");
    assert!(!found.is_empty(), "the page was read");
    let text = page_text(&s, id);
    // Real Persian words, not the Latin rubbish the Latin models make of them.
    let persian = text.chars().filter(|c| ('\u{0600}'..='\u{06ff}').contains(c)).count();
    assert!(persian >= 8, "the page's text is Persian script: {text:?}");
    let wanted = ["گزارش", "شرکت", "آزمایش"];
    let hit = wanted.iter().filter(|w| text.contains(*w)).count();
    assert!(hit >= 1, "at least one of {wanted:?} is in the page's text: {text:?}");
    assert!(
        !text.contains("digai") && !text.contains("ciyl") && !text.contains("loojlaw"),
        "no Latin rubbish from the Latin models: {text:?}"
    );
}
