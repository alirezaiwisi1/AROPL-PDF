package io.github.artcraftandroid.pdfcraft.ui.viewer

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix

/**
 * Veil, the website reader's smart dark mode (Persian-AROPL's reader), drawn natively: a page is
 * inverted (CSS `invert(.86) hue-rotate(180deg)`) while its pictures keep their colours; a page
 * that is dark already (slides) stays as it is; a scanned page (one picture over nearly all of it)
 * is inverted whole so its text reads; and each page can be flipped on its own.
 */
@Stable
class Veil {
    /** Dark mode for the document (More ▸ Dark mode). */
    var on by mutableStateOf(false)
        private set

    /** Pages flipped on their own: true dark, false light, whatever [on] says. */
    val forced = mutableStateMapOf<Int, Boolean>()

    /** The boxes (points, page view space) of each page's pictures, kept in colour; for [boxesGen]. */
    val boxes = mutableStateMapOf<Int, List<FloatArray>>()
    var boxesGen = Long.MIN_VALUE

    /** Whether page [page] draws dark; [nativeDark]: its pixels are dark already. */
    fun dark(page: Int, nativeDark: Boolean): Boolean = isVeiled(on, forced[page], nativeDark)

    /** Turn dark mode on or off for every page: pages flipped on their own follow again, as the site's switch does. */
    fun switch(value: Boolean) {
        on = value
        forced.clear()
    }

    /** Flip page [page] alone (the site's per-page ◐). */
    fun flip(page: Int, nativeDark: Boolean) {
        forced[page] = !dark(page, nativeDark)
    }

    companion object {
        /** The paper behind an inverted page (the site's `.page.dark` background). */
        val Paper = Color(0xFF0F1214)

        /** `invert(.86) hue-rotate(180deg)`: dark paper, light text, hues kept. */
        val filter: ColorFilter by lazy { ColorFilter.colorMatrix(ColorMatrix(veilMatrix())) }
    }
}

/** A page draws dark when flipped so, else when dark mode is on and the page isn't dark already. */
fun isVeiled(on: Boolean, forced: Boolean?, nativeDark: Boolean): Boolean = forced ?: (on && !nativeDark)

/**
 * CSS `invert(.86)` then `hue-rotate(180deg)` as one 4×5 colour matrix (0–255 offsets). invert(p)
 * maps c to (1 − 2p)c + p, and hue-rotate's rows each add up to 1, so the two make
 * (1 − 2p)·H·c + p·255.
 */
fun veilMatrix(p: Float = 0.86f): FloatArray {
    val h = arrayOf(
        floatArrayOf(-0.574f, 1.430f, 0.144f),
        floatArrayOf(0.426f, 0.430f, 0.144f),
        floatArrayOf(0.426f, 1.430f, -0.856f),
    )
    val k = 1f - 2f * p
    val off = p * 255f
    return floatArrayOf(
        k * h[0][0], k * h[0][1], k * h[0][2], 0f, off,
        k * h[1][0], k * h[1][1], k * h[1][2], 0f, off,
        k * h[2][0], k * h[2][1], k * h[2][2], 0f, off,
        0f, 0f, 0f, 1f, 0f,
    )
}

/** Below this mean luminance (0–1) a page counts as dark already, as the site decides. */
const val NATIVE_DARK = 0.35f

/**
 * The mean luminance (0–1, Rec. 709) of premultiplied RGBA pixels over white paper, from a grid of
 * up to [grid]×[grid] samples (the site averages the page shrunk to 16×16).
 */
fun meanLuminance(rgba: ByteArray, width: Int, height: Int, grid: Int = 32): Float {
    if (width <= 0 || height <= 0 || rgba.size < width * height * 4) return 1f
    val nx = minOf(grid, width)
    val ny = minOf(grid, height)
    var sum = 0.0
    for (j in 0 until ny) for (i in 0 until nx) {
        val x = (i * 2 + 1) * width / (nx * 2)
        val y = (j * 2 + 1) * height / (ny * 2)
        val o = (y * width + x) * 4
        val white = 255 - (rgba[o + 3].toInt() and 0xFF)
        val r = (rgba[o].toInt() and 0xFF) + white
        val g = (rgba[o + 1].toInt() and 0xFF) + white
        val b = (rgba[o + 2].toInt() and 0xFF) + white
        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
    }
    return (sum / (nx * ny) / 255.0).toFloat()
}

/**
 * The picture boxes a dark page keeps in colour, from each picture's box (points, [x0, y0, x1, y1])
 * on a [pageW]×[pageH] page: specks are left out, and so is a picture over most of the page (a
 * scan), which is inverted with the rest so its text reads.
 */
fun keptPictures(rects: List<FloatArray>, pageW: Float, pageH: Float): List<FloatArray> = rects.mapNotNull { r ->
    val x0 = maxOf(0f, minOf(r[0], r[2]))
    val y0 = maxOf(0f, minOf(r[1], r[3]))
    val x1 = minOf(pageW, maxOf(r[0], r[2]))
    val y1 = minOf(pageH, maxOf(r[1], r[3]))
    val w = x1 - x0
    val h = y1 - y0
    when {
        w < MIN_PICTURE_PT || h < MIN_PICTURE_PT -> null
        w * h > SCAN_SHARE * pageW * pageH -> null
        else -> floatArrayOf(x0, y0, x1, y1)
    }
}

/** Pictures narrower or lower than this (points) are icons and rules: inverted with the text. */
private const val MIN_PICTURE_PT = 4f

/** A picture over more of the page than this is a scan. */
private const val SCAN_SHARE = 0.85f
