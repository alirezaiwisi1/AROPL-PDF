package io.github.artcraftandroid.pdfcraft.ui

import io.github.artcraftandroid.pdfcraft.engine.Convertible
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ConvertibleTest {
    @Test
    fun textTheConverterWouldNotRecogniseGetsATxtName() {
        assertEquals("notes.md.txt", Convertible.sourceName("notes.md", "text/markdown"))
        assertEquals("shared.txt", Convertible.sourceName("shared", "text/plain"))
        assertEquals("a.TXT", Convertible.sourceName("a.TXT", "text/plain"))
        // RTF is an Office file to the converter, and images keep their names
        assertEquals("letter.rtf", Convertible.sourceName("letter.rtf", "text/rtf"))
        assertEquals("photo.jpg", Convertible.sourceName("photo.jpg", "image/jpeg"))
    }

    @Test
    fun onlyImagesTheEngineCantEmbedAreReencoded() {
        assertFalse(Convertible.needsReencoding("image/jpeg"))
        assertFalse(Convertible.needsReencoding("image/png"))
        assertTrue(Convertible.needsReencoding("image/webp"))
        assertTrue(Convertible.needsReencoding("image/heic"))
        assertFalse(Convertible.needsReencoding("text/plain"))
        assertFalse(Convertible.needsReencoding(null))
    }

    @Test
    fun pdfHeaderIsFoundAfterJunk() {
        assertTrue(Convertible.isPdf("\n\n%PDF-1.7\n".toByteArray()))
        assertFalse(Convertible.isPdf(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte())))
    }
}
