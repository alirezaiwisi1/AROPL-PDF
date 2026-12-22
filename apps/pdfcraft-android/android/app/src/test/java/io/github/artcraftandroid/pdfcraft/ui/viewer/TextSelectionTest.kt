package io.github.artcraftandroid.pdfcraft.ui.viewer

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TextSelectionTest {
    @Test
    fun rtlSelectionBoundariesUseVisualRightThenLeft() {
        assertTrue(selectionBoundaryAtRight("سلام", start = true))
        assertFalse(selectionBoundaryAtRight("سلام", start = false))
    }

    @Test
    fun ltrSelectionBoundariesUseVisualLeftThenRight() {
        assertFalse(selectionBoundaryAtRight("hello", start = true))
        assertTrue(selectionBoundaryAtRight("hello", start = false))
    }

    @Test
    fun mixedDirectionBoundariesFollowTheirBidiRuns() {
        assertTrue(selectionBoundaryAtRight("سلام ABC", start = true))
        assertTrue(selectionBoundaryAtRight("سلام ABC", start = false))
        assertFalse(selectionBoundaryAtRight("ABC سلام", start = true))
        assertFalse(selectionBoundaryAtRight("ABC سلام", start = false))
    }
}
