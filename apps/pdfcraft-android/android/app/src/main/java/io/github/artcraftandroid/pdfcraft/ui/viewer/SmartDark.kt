package io.github.artcraftandroid.pdfcraft.ui.viewer

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asAndroidBitmap
import io.github.artcraftandroid.pdfcraft.engine.Engine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

/**
 * The Persian-AROPL website reader's "smart dark mode", natively: a dark page is the page drawn
 * through CSS `invert(.86) hue-rotate(180deg)`, with its raster pictures drawn again on top
 * untouched (so photos keep their colours), a page that is already dark (slides) left as it is,
 * and a per-page override (the small ◐ button) that the global switch clears.
 *
 * The picture boxes come from the engine's `page_images` tool (only kind "image", as the site
 * only keeps `paintImageXObject`s): boxes under 4 pt are skipped (icons, rules) and so is a
 * picture covering more than 85 % of the page (a scanned page stays inverted, so its text reads).
 */
@Stable
class SmartDark(private val engine: Engine, private val doc: ULong, private val scope: CoroutineScope) {
    /** Bumped when picture boxes arrive, so the canvas redraws. */
    var version by mutableIntStateOf(0)
        private set

    /** Pages the reader switched by hand with their ◐ button (true: dark). */
    val forced = mutableStateMapOf<Int, Boolean>()

    private val boxes = HashMap<Long, List<Rect>>()
    private val pending = HashSet<Long>()
    private val native = HashMap<Long, Boolean>()

    private fun key(page: Int, gen: Long) = (gen shl 20) or page.toLong()

    /** Whether page [page] shows dark: its override, else the switch unless the page is dark already. */
    fun isDark(page: Int, gen: Long, docDark: Boolean, sample: ImageBitmap?): Boolean {
        forced[page]?.let { return it }
        if (!docDark) return false
        return !(sample != null && nativeDark(page, gen, sample))
    }

    /** The global switch changed: every page follows it again, as the site's does. */
    fun clearOverrides() = forced.clear()

    fun toggle(page: Int, gen: Long, docDark: Boolean, sample: ImageBitmap?) {
        forced[page] = !isDark(page, gen, docDark, sample)
    }

    /** The page's picture boxes in page points (top-left origin), or null while they are fetched. */
    fun pictures(page: Int, gen: Long, pageW: Float, pageH: Float): List<Rect>? {
        val k = key(page, gen)
        synchronized(boxes) {
            boxes[k]?.let { return it }
            if (!pending.add(k)) return null
        }
        scope.launch {
            val found = runCatching {
                val r = engine.tool("page_images", mapOf("doc" to doc, "page" to page + 1))
                val arr = r.optJSONArray("images")
                buildList {
                    if (arr != null) for (i in 0 until arr.length()) {
                        val o = arr.optJSONObject(i) ?: continue
                        if (o.optString("kind") != "image") continue
                        val v = o.optJSONArray("visible_rect") ?: continue
                        val box = Rect(v.optDouble(0).toFloat(), v.optDouble(1).toFloat(), v.optDouble(2).toFloat(), v.optDouble(3).toFloat())
                        if (box.width < MIN_BOX_PT || box.height < MIN_BOX_PT) continue
                        if (box.width * box.height > SCAN_SHARE * pageW * pageH) continue
                        add(box)
                    }
                }
            }.getOrDefault(emptyList())
            synchronized(boxes) {
                boxes[k] = found
                pending.remove(k)
            }
            version++
        }
        return null
    }

    /** The site's test: the page's mean luminance (over a 16 × 16 thumbnail) under 0.35. */
    private fun nativeDark(page: Int, gen: Long, sample: ImageBitmap): Boolean {
        val k = key(page, gen)
        native[k]?.let { return it }
        val dark = runCatching {
            val src = sample.asAndroidBitmap()
            val small = android.graphics.Bitmap.createScaledBitmap(
                if (src.config == android.graphics.Bitmap.Config.HARDWARE) src.copy(android.graphics.Bitmap.Config.ARGB_8888, false) else src,
                16, 16, true,
            )
            val px = IntArray(256)
            small.getPixels(px, 0, 16, 0, 0, 16, 16)
            var l = 0.0
            for (p in px) l += 0.2126 * ((p shr 16) and 0xff) + 0.7152 * ((p shr 8) and 0xff) + 0.0722 * (p and 0xff)
            l / 256.0 / 255.0 < 0.35
        }.getOrDefault(false)
        native[k] = dark
        return dark
    }

    companion object {
        const val MIN_BOX_PT = 4f
        const val SCAN_SHARE = 0.85f

        /**
         * CSS `invert(.86) hue-rotate(180deg)` as one colour matrix (0–255 offsets). invert(p) is
         * c·(1 − 2p) + p; hue-rotate(180°) is the Filter Effects matrix with cos = −1, sin = 0. Its
         * rows sum to 1, so the offset of each channel is 0.86 · 255.
         */
        val filter: ColorFilter by lazy {
            val h = floatArrayOf(
                -0.574f, 1.430f, 0.144f,
                0.426f, 0.430f, 0.144f,
                0.426f, 1.430f, -0.856f,
            )
            val k = 1f - 2f * 0.86f
            val m = FloatArray(20)
            for (r in 0 until 3) {
                for (c in 0 until 3) m[r * 5 + c] = h[r * 3 + c] * k
                m[r * 5 + 4] = (h[r * 3] + h[r * 3 + 1] + h[r * 3 + 2]) * 0.86f * 255f
            }
            m[18] = 1f
            ColorFilter.colorMatrix(ColorMatrix(m))
        }
    }
}
