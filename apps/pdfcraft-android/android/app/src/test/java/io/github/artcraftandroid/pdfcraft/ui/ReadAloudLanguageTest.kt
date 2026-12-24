package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.ui.viewer.languageIndex
import io.github.artcraftandroid.pdfcraft.ui.viewer.offeredLanguages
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

    // TextToSpeech's LANG_* codes (android.speech.tts isn't on the JVM)
    private val langAvailable = 0
    private val langNotSupported = -2

    @Test
    fun languageTheEngineReadsWithoutAVoiceIsOffered() {
        val fa = Locale("fa", "IR")
        // the engine reads Persian but reports no voice for its country: Android's list leaves it out
        assertEquals(listOf(Locale.US, fa), offeredLanguages(listOf(Locale.US), listOf(fa)) { langAvailable })
        // an engine that can't read it doesn't offer it
        assertEquals(listOf(Locale.US), offeredLanguages(listOf(Locale.US), listOf(fa)) { langNotSupported })
    }

    @Test
    fun offeredLanguagesKeepTheirDuplicatesOut() {
        // the language of a reported voice, with the same country, once
        assertEquals(listOf(Locale.US), offeredLanguages(listOf(Locale.US), listOf(Locale("en", "US"))) { langAvailable })
        // the same language with another country stays: its voice has a different country's name
        assertEquals(listOf(Locale("fa"), Locale("fa", "IR")), offeredLanguages(listOf(Locale("fa")), listOf(Locale("fa", "IR"))) { langAvailable })
    }
}
