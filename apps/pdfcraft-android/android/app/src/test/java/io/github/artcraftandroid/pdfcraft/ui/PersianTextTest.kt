package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.engine.PersianText
import org.junit.Assert.assertEquals
import org.junit.Test

/** The Persian model's hOCR words: boxes in points, escaped text, RTL words kept whole. */
class PersianTextTest {
    // Tesseract's own hOCR shape (tessdata_fast), one line of Persian words and an escaped '&'.
    private val hocr = """
        <span class='ocr_line' id='line_1_1' title="bbox 300 400 900 460; baseline 0.01 -4">
          <span class='ocrx_word' id='word_1_1' title='bbox 300 400 470 460; x_wconf 91'>سلام</span>
          <span class='ocrx_word' id='word_1_2' title='bbox 500 402 660 458; x_wconf 88'>دنیا</span>
          <span class='ocrx_word' id='word_1_3' title='bbox 700 405 860 457; x_wconf 90'>A&amp;B</span>
        </span>
    """.trimIndent()

    @Test
    fun wordsComeBackWithBoxesInPointsAndUnescapedText() {
        // 300 pixels per inch: 300 / 72 pixels per point.
        val words = PersianText.wordsOf(hocr, 300f / 72f)
        assertEquals(listOf("سلام", "دنیا", "A&B"), words.map { it.text })
        val box = words[0].rect
        assertEquals(72.0f, box[0], 0.01f)
        assertEquals(96.0f, box[1], 0.01f)
        assertEquals(112.8f, box[2], 0.01f)
        assertEquals(110.4f, box[3], 0.01f)
    }

    @Test
    fun emptyOrDegenerateBoxesAreDropped() {
        val bad = "<span class='ocrx_word' title='bbox 10 10 10 10'>x</span><span class='ocrx_word' title='bbox 0 0 20 20'> </span>"
        assertEquals(emptyList<String>(), PersianText.wordsOf(bad, 1f).map { it.text })
    }
}
