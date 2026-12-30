//! Persian OCR on a scan line, end to end: an image with a Persian line is read by the Ketab OCR
//! Arabic model. The line is drawn from the bundled Arabic face's own shaped outlines, at the
//! positions shaping gives them, so the test needs no font renderer and no external tool.
//!
//! The model lives in `assets/models/`, beside the Latin ones; a build without it skips, like the
//! other OCR tests.

use std::path::PathBuf;

use pdfcraft_ocr::arabic;

/// Draw `text`'s shaped glyphs on a white image, as a scan of the line would look: the face's
/// outlines filled at each glyph's own pen position, scaled to the image.
fn persian_line(text: &str, width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![255u8; (width * height * 3) as usize];
    let Some(face) = pdfcraft_fonts::document_arabic_font() else { return pixels };
    let run = pdfcraft_fonts::source_shaping::shape(face.bytes, text).expect("shape");
    if run.advance <= 0.0 {
        return pixels;
    }
    // The line spans a margin-to-margin width; the glyphs sit along it at shaping's positions.
    let size = (width as f64 * 0.85) / run.advance;
    let size = size.min(height as f64 * 0.7);
    let left = (width as f64 - run.advance * size) / 2.0;
    let baseline = height as f64 * 0.72;
    for g in &run.glyphs {
        let Ok(outline) = pdfcraft_fonts::arabic_glyph(g.id.to_u32()) else { continue };
        let pen = left + g.position[0] * size;
        let base = baseline - g.position[1] * size;
        let x0 = (pen + outline.bbox[0] * size - 2.0).max(0.0) as u32;
        let x1 = ((pen + outline.bbox[2] * size + 2.0) as u32).min(width);
        let y0 = ((base - outline.bbox[3] * size - 2.0).max(0.0)) as u32;
        let y1 = ((base - outline.bbox[1] * size + 2.0) as u32).min(height);
        for y in y0..y1 {
            // Font units are y up; image rows go down.
            let fy = (base - (y as f64 + 0.5)) / size;
            for x in x0..x1 {
                let fx = (x as f64 + 0.5 - pen) / size;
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
    pixels
}

#[test]
fn a_persian_scan_line_is_read_as_persian_text() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    if !arabic::available(&dir) {
        eprintln!("skipping: the Persian (Ketab OCR) model is not in assets/models");
        return;
    }
    let recognizer = match arabic::engine(&dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let line = persian_line("سلام دنیا", 420, 90);
    let ink = line.chunks(3).filter(|p| p[0] < 128).count();
    assert!(ink > 500, "the drawn line has ink: {ink} px");
    let read = recognizer.read_line(&line, 420, 90).expect("read");
    // The model reads Persian: most of the words' letters come back, in Arabic script.
    assert_eq!(read.text, "سلام دنیا", "confidence {:.2}", read.confidence);
    assert!(arabic::is_arabic_text(&read.text), "the reading is Arabic script, not Latin rubbish: {:?}", read.text);
}

/// A full-width line, as a page of a book has: about twenty times as wide as it is tall. The
/// model reads it at its own width; squeezed into 320 columns it read `الحللللين`.
#[test]
fn a_full_width_persian_line_is_read_whole() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    if !arabic::available(&dir) || pdfcraft_fonts::document_arabic_font().is_none() {
        eprintln!("skipping: the Persian (Ketab OCR) model or the Arabic face is not here");
        return;
    }
    let recognizer = arabic::engine(&dir).expect("load");
    let text = "از اینکه به من پیوستید متشکرم و از شما متشکرم که امشب به ما پیوستید";
    let (w, h) = (2000, 100);
    let line = persian_line(text, w, h);
    let read = recognizer.read_line(&line, w, h).expect("read");
    let words: Vec<&str> = text.split(' ').collect();
    let found = words.iter().filter(|word| read.text.contains(**word)).count();
    // Every word: PaddleOCR's Arabic model, used before, got about half and still passed a
    // half-the-words bar, so that bar could not tell a weaker reader from this one.
    assert_eq!(found, words.len(), "read {:?} (confidence {:.2}): {found} of {} words", read.text, read.confidence, words.len());
}
