package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.ui.viewer.isMostlyArabic
import io.github.artcraftandroid.pdfcraft.ui.viewer.readAloudLanguage
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which voice reads a page: the reader's choice, else the script's own (a Persian scan). */
class ReadAloudScriptTest {
    private val fa = Locale.forLanguageTag("fa-IR")
    private val ar = Locale.forLanguageTag("ar")

    @Test
    fun mostlyArabicTextIsReadByScript() {
        assertTrue(isMostlyArabic("سلام دنیا"))
        // A year and a name do not make a Persian page English.
        assertTrue(isMostlyArabic("گزارش سالانه 2019 — Ali"))
        assertFalse(isMostlyArabic("Annual report 2019"))
        // Digits and punctuation alone say nothing about the script.
        assertFalse(isMostlyArabic("2019 — 12/05"))
    }

    @Test
    fun aPersianPagePicksAPersianVoice() {
        val hasFa = { candidate: Locale -> candidate == fa }
        assertEquals(fa, readAloudLanguage(null, "سلام دنیا", hasFa))
        // No Persian voice: Arabic is the next best for the script.
        val hasAr = { candidate: Locale -> candidate == ar }
        assertEquals(ar, readAloudLanguage(null, "سلام دنیا", hasAr))
        // Neither: leave it to the phone.
        assertNull(readAloudLanguage(null, "سلام دنیا") { false })
    }

    @Test
    fun theReadersChoiceWinsAndLatinPagesKeepThePhone() {
        val de = Locale.GERMAN
        assertEquals(de, readAloudLanguage(de, "سلام دنیا") { true })
        assertNull(readAloudLanguage(null, "Annual report") { true })
    }
}
