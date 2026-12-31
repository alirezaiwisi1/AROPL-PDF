//! Persian shaping regression: one sentence with a zero-width non-joiner (U+200C), the lam-alef
//! ligature, kasra and shadda marks, and Persian and ASCII digits, shaped in the bundled
//! Noto Sans Arabic (OFL). The glyph ids, offsets and advances were recorded with harfrust 0.12 /
//! skrifa 0.44; a shaping-library upgrade must leave them as they were (or this snapshot is
//! updated on purpose, saying which upstream fix changed it).

/// ZWNJ in «می‌خواهند», lam-alef in «لا», kasra and shadda in «کِتابِ مُحَمَّد», digits both kinds.
const SENTENCE: &str = "آن‌ها لا می‌خواهند کِتابِ مُحَمَّد را ۱۴۰۵ و 2026 بخوانند";

fn em(v: f64) -> String {
    format!("{v:.4}")
}

/// [`pdfcraft_fonts::shape_arabic`] (the Arabic document face, one right-to-left run): per cluster
/// its text, then each glyph as `id@x,y`, then the cluster's advance.
fn document_face_snapshot() -> String {
    let clusters = pdfcraft_fonts::shape_arabic(SENTENCE, true).expect("the bundled Arabic face shapes the sentence");
    clusters
        .iter()
        .map(|c| {
            let glyphs: Vec<String> = c.glyphs.iter().map(|(id, at)| format!("{id}@{},{}", em(at[0]), em(at[1]))).collect();
            format!("{:?} {} +{}", c.text, glyphs.join(" "), em(c.advance))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// [`pdfcraft_fonts::source_shaping::shape`] (any face, bidi runs): each glyph as
/// `id@x,y "text"`, then the run's advance.
fn source_face_snapshot() -> String {
    let bytes = pdfcraft_fonts::document_arabic_font().expect("the bundled Arabic face").bytes;
    let run = pdfcraft_fonts::source_shaping::shape(bytes, SENTENCE).expect("shaped");
    let mut out: Vec<String> =
        run.glyphs.iter().map(|g| format!("{}@{},{} {:?}", g.id.to_u32(), em(g.position[0]), em(g.position[1]), g.text)).collect();
    out.push(format!("advance {}", em(run.advance)));
    out.join("\n")
}

fn check(name: &str, got: &str, want: &str) {
    if got != want {
        eprintln!("--- {name}: got\n{got}\n---");
    }
    assert_eq!(got, want, "{name} changed");
}

#[test]
fn persian_sentence_shapes_as_recorded_in_the_document_face() {
    check("shape_arabic", &document_face_snapshot(), DOCUMENT_FACE.trim());
}

#[test]
fn persian_sentence_shapes_as_recorded_in_source_shaping() {
    check("source_shaping::shape", &source_face_snapshot(), SOURCE_FACE.trim());
}

const DOCUMENT_FACE: &str = r#"
"د" 29@0.0000,0.0000 +0.5320
"ن" 283@0.0800,-0.1800 16@0.0000,0.0000 +0.3430
"ن" 283@0.0520,-0.0590 19@0.0000,0.0000 +0.2690
"ا" 8@0.0000,0.0000 +0.2380
"و" 100@0.0000,0.0000 +0.4720
"خ" 283@0.0810,-0.1110 26@0.0000,0.0000 +0.6370
"ب" 317@0.0310,-0.0030 19@0.0000,0.0000 +0.2690
" " 3@0.0000,0.0000 +0.2600
"6" 126@0.0000,0.0000 +0.5720
"2" 122@0.0000,0.0000 +0.5720
"0" 120@0.0000,0.0000 +0.5720
"2" 122@0.0000,0.0000 +0.5720
" " 3@0.0000,0.0000 +0.2600
"و" 98@0.0000,0.0000 +0.4470
" " 3@0.0000,0.0000 +0.2600
"۵" 143@0.0000,0.0000 +0.5720
"۰" 140@0.0000,0.0000 +0.5720
"۴" 142@0.0000,0.0000 +0.5720
"۱" 131@0.0000,0.0000 +0.5720
" " 3@0.0000,0.0000 +0.2600
"ا" 8@0.0000,0.0000 +0.2380
"ر" 30@-0.0250,0.0000 +0.3420
" " 3@0.0000,0.0000 +0.2600
"د" 29@0.0000,0.0000 +0.5320
"\u{64e}" 371@0.1200,0.1040 +0.0000
"\u{651}" 368@0.1280,-0.0960 +0.0000
"م" 78@0.0000,0.0000 +0.5780
"\u{64e}" 371@-0.0060,-0.1060 +0.0000
"ح" 26@0.0000,0.0000 +0.6370
"\u{64f}" 372@0.1300,-0.1000 +0.0000
"م" 79@0.0000,0.0000 +0.5250
" " 3@0.0000,0.0000 +0.2600
"\u{650}" 427@0.3440,-0.2110 +0.0000
"ب" 317@0.4100,-0.0230 14@0.0000,0.0000 +0.9930
"ا" 9@0.0000,0.0000 +0.2910
"ت" 288@0.0540,-0.1800 18@0.0000,0.0000 +0.3730
"\u{650}" 427@0.0210,0.0000 +0.0000
"ک" 61@0.0000,0.0000 +0.4120
" " 3@0.0000,0.0000 +0.2600
"د" 29@0.0000,0.0000 +0.5320
"ن" 283@0.0800,-0.1800 16@0.0000,0.0000 +0.3430
"ه" 87@0.0000,0.0000 +0.5740
"ا" 8@0.0000,0.0000 +0.2380
"و" 100@0.0000,0.0000 +0.4720
"خ" 283@0.0910,-0.1110 27@0.0000,0.0000 +0.5890
"\u{200c}" 3@0.0000,0.0000 +0.0000
"ی" 104@0.0000,0.0000 +0.7360
"م" 79@0.0000,0.0000 +0.5250
" " 3@0.0000,0.0000 +0.2600
"ا" 10@0.0000,0.0000 +0.3630
"ل" 73@0.0000,0.0000 +0.2190
" " 3@0.0000,0.0000 +0.2600
"ا" 9@0.0000,0.0000 +0.2910
"ه" 87@0.0000,0.0000 +0.5740
"\u{200c}" 3@0.0000,0.0000 +0.0000
"ن" 283@0.2560,-0.1680 80@0.0000,0.0000 +0.6850
"آ" 302@-0.0570,0.1260 12@0.0000,0.0000 +0.2350
"#;

const SOURCE_FACE: &str = r#"
29@0.0000,0.0000 "د"
283@0.6120,-0.1800 "ن"
16@0.5320,0.0000 ""
283@0.9270,-0.0590 "ن"
19@0.8750,0.0000 ""
8@1.1440,0.0000 "ا"
100@1.3820,0.0000 "و"
283@1.9350,-0.1110 "خ"
26@1.8540,0.0000 ""
317@2.5220,-0.0030 "ب"
19@2.4910,0.0000 ""
3@2.7600,0.0000 " "
122@3.0200,0.0000 "2"
120@3.5920,0.0000 "0"
122@4.1640,0.0000 "2"
126@4.7360,0.0000 "6"
3@5.3080,0.0000 " "
98@5.5680,0.0000 "و"
3@6.0150,0.0000 " "
131@6.2750,0.0000 "۱"
142@6.8470,0.0000 "۴"
140@7.4190,0.0000 "۰"
143@7.9910,0.0000 "۵"
3@8.5630,0.0000 " "
8@8.8230,0.0000 "ا"
30@9.0360,0.0000 "ر"
3@9.4030,0.0000 " "
29@9.6630,0.0000 "د"
371@10.3150,0.1040 "م\u{64e}\u{651}"
368@10.3230,-0.0960 ""
78@10.1950,0.0000 ""
371@10.7670,-0.1060 "ح\u{64e}"
26@10.7730,0.0000 ""
372@11.5400,-0.1000 "م\u{64f}"
79@11.4100,0.0000 ""
3@11.9350,0.0000 " "
427@12.5390,-0.2110 "ب\u{650}"
317@12.6050,-0.0230 ""
14@12.1950,0.0000 ""
9@13.1880,0.0000 "ا"
288@13.5330,-0.1800 "ت"
18@13.4790,0.0000 ""
427@13.8730,0.0000 "ک\u{650}"
61@13.8520,0.0000 ""
3@14.2640,0.0000 " "
29@14.5240,0.0000 "د"
283@15.1360,-0.1800 "ن"
16@15.0560,0.0000 ""
87@15.3990,0.0000 "ه"
8@15.9730,0.0000 "ا"
100@16.2110,0.0000 "و"
283@16.7740,-0.1110 "خ"
27@16.6830,0.0000 ""
3@17.2720,0.0000 "\u{200c}"
104@17.2720,0.0000 "ی"
79@18.0080,0.0000 "م"
3@18.5330,0.0000 " "
10@18.7930,0.0000 "ا"
73@19.1560,0.0000 "ل"
3@19.3750,0.0000 " "
9@19.6350,0.0000 "ا"
87@19.9260,0.0000 "ه"
3@20.5000,0.0000 "\u{200c}"
283@20.7560,-0.1680 "ن"
80@20.5000,0.0000 ""
302@21.1280,0.1260 "آ"
12@21.1850,0.0000 ""
advance 21.4200
"#;

/// [`pdfcraft_fonts::source_shaping::shape_with`] in a face read once shapes as `shape` does.
#[test]
fn shaping_in_a_face_read_once_is_the_same() {
    use pdfcraft_fonts::source_shaping::{ShapedRun, ShapingFace, shape, shape_with};
    let bytes = pdfcraft_fonts::document_arabic_font().expect("bundled Arabic face").bytes;
    let face = ShapingFace::new_static(bytes).expect("face");
    let glyphs = |r: &ShapedRun| r.glyphs.iter().map(|g| (g.id, g.position, g.text.clone())).collect::<Vec<_>>();
    for text in ["سلام", "کتاب‌ها", "ابا الصادق: ۵۹", ""] {
        let (a, b) = (shape(bytes, text).expect("shape"), shape_with(&face, text).expect("shape_with"));
        assert_eq!(a.advance, b.advance, "{text}");
        assert_eq!(glyphs(&a), glyphs(&b), "{text}");
    }
}
