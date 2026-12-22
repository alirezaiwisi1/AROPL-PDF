package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.ui.viewer.languageIndex
import io.github.artcraftandroid.pdfcraft.ui.viewer.mergeReadAloudLanguages
import io.github.artcraftandroid.pdfcraft.ui.viewer.persianFallback
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Test

class ReadAloudLanguageTest {
    private val langs = listOf(Locale("deu", "DEU"), Locale("eng", "GBR"), Locale("eng", "USA"), Locale("fra", "FRA"))

    @Test
    fun twoLetterLocaleFindsItsThreeLetterTwin() {
        assertEquals(2, languageIndex(langs, Locale.US))
    }

    @Test
    fun sameLanguageWhenTheCountryIsMissing() {
        assertEquals(1, languageIndex(langs, Locale("en", "AU")))
    }

    @Test
    fun missingLanguage() {
        assertEquals(-1, languageIndex(langs, Locale.JAPAN))
    }

    @Test
    fun persianFallbackIsAddedWhenTheEngineReportsItAsSupported() {
        val persian = Locale.forLanguageTag("fa-IR")
        val merged = mergeReadAloudLanguages(emptyList(), listOf(persian))
        assertEquals(listOf(persian), merged)
    }

    @Test
    fun persianFallbackDoesNotDuplicateAnExistingPersianLocale() {
        val merged = mergeReadAloudLanguages(listOf(Locale.forLanguageTag("fa-IR")), listOf(Locale.forLanguageTag("fa")))
        assertEquals(1, merged.size)
        assertEquals("fa", merged.single().language)
    }

    @Test
    fun persianFallbackUsesAReportedPersianVoice() {
        val persianVoice = Locale.forLanguageTag("fa-IR")
        assertEquals(persianVoice, persianFallback(listOf(persianVoice)) { false })
    }

    @Test
    fun persianFallbackRecognizesThreeLetterVoiceLocales() {
        val persianVoice = Locale("fas", "IR")
        assertEquals(persianVoice, persianFallback(listOf(persianVoice)) { false })
    }

    @Test
    fun persianFallbackUsesEngineAvailabilityProbe() {
        assertEquals(
            Locale.forLanguageTag("fa-IR"),
            persianFallback(emptyList()) { it.language == "fa" },
        )
    }

    @Test
    fun persianFallbackIsNotInventedWhenUnsupported() {
        assertEquals(null, persianFallback(emptyList()) { false })
    }
}
