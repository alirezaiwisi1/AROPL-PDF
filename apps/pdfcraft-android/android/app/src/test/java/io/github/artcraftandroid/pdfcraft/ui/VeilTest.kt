package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.ui.viewer.NATIVE_DARK
import io.github.artcraftandroid.pdfcraft.ui.viewer.Veil
import io.github.artcraftandroid.pdfcraft.ui.viewer.isVeiled
import io.github.artcraftandroid.pdfcraft.ui.viewer.keptPictures
import io.github.artcraftandroid.pdfcraft.ui.viewer.meanLuminance
import io.github.artcraftandroid.pdfcraft.ui.viewer.veilMatrix
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VeilTest {
    /** [r], [g], [b] through the colour matrix, clamped as drawing does. */
    private fun apply(r: Int, g: Int, b: Int): List<Int> {
        val m = veilMatrix()
        return (0 until 3).map { row ->
            (m[row * 5] * r + m[row * 5 + 1] * g + m[row * 5 + 2] * b + m[row * 5 + 4]).coerceIn(0f, 255f).toInt()
        }
    }

    @Test
    fun whitePaperTurnsDarkGreyAndBlackTextLight() {
        assertEquals(listOf(35, 35, 35), apply(255, 255, 255))
        assertEquals(listOf(219, 219, 219), apply(0, 0, 0))
    }

    @Test
    fun hueRotationKeepsRedRed() {
        val (r, g, b) = apply(255, 0, 0)
        assertTrue("red stays the strongest channel: $r $g $b", r > g && r > b)
    }

    @Test
    fun darkPagesAndFlippedPagesDecide() {
        assertTrue(isVeiled(on = true, forced = null, nativeDark = false))
        assertFalse("a page dark already stays as it is", isVeiled(on = true, forced = null, nativeDark = true))
        assertFalse(isVeiled(on = false, forced = null, nativeDark = false))
        assertTrue("flipped dark with dark mode off", isVeiled(on = false, forced = true, nativeDark = false))
        assertFalse("flipped light with dark mode on", isVeiled(on = true, forced = false, nativeDark = false))
    }

    @Test
    fun switchingDarkModeForgetsFlippedPages() {
        val veil = Veil()
        veil.switch(true)
        veil.flip(3, nativeDark = false)
        assertFalse(veil.dark(3, nativeDark = false))
        veil.switch(false)
        veil.switch(true)
        assertTrue(veil.dark(3, nativeDark = false))
    }

    @Test
    fun luminanceTellsDarkPagesFromWhiteOnes() {
        fun page(v: Int, alpha: Int = 255) = ByteArray(40 * 40 * 4) { i -> (if (i % 4 == 3) alpha else v).toByte() }
        assertEquals(1f, meanLuminance(page(255), 40, 40), 0.001f)
        assertTrue(meanLuminance(page(20), 40, 40) < NATIVE_DARK)
        // transparent pixels count as white paper
        assertEquals(1f, meanLuminance(page(0, alpha = 0), 40, 40), 0.001f)
    }

    @Test
    fun specksAndScansAreNotKept() {
        val boxes = keptPictures(
            listOf(
                floatArrayOf(100f, 100f, 300f, 250f), // a figure
                floatArrayOf(10f, 10f, 12f, 30f), // a speck
                floatArrayOf(0f, 0f, 600f, 840f), // a scan over the whole page
            ),
            pageW = 600f, pageH = 840f,
        )
        assertEquals(1, boxes.size)
        assertEquals(listOf(100f, 100f, 300f, 250f), boxes[0].toList())
    }
}
