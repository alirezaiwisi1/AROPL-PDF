package io.github.artcraftandroid.pdfcraft.engine

import android.content.Context
import android.graphics.Bitmap
import com.googlecode.tesseract.android.TessBaseAPI
import java.io.File

/**
 * Persian (and other Arabic-script) text recognition for scanned pages, offline: Tesseract
 * (Apache-2.0) with the `fas` model from the app's assets.
 *
 * The bundled ocrs models read only Latin script, so a Persian scan had no text at all: the page
 * couldn't be searched, selected or read aloud. Tesseract's `fas` model reads it; [recognise]
 * returns its words with their boxes, which `ocr_add_words` writes as the page's invisible text
 * layer (drawn in the Arabic face, so it stays selectable and searchable).
 */
object PersianText {
    /** The scripts' models shipped in the app's assets, tried in this order. */
    private val LANGUAGES = listOf("fas", "ara")

    /** Whether the model is shipped (the engine ships the Latin ones instead). */
    fun available(context: Context): Boolean =
        LANGUAGES.any { name -> runCatching { context.assets.open("tessdata/$name.traineddata").close() }.isSuccess }

    /**
     * Unpack the models into the app's files once and return their folder, or null when none is
     * shipped. Blocking: call off the main thread.
     */
    fun prepare(context: Context): File? {
        val shipped = runCatching { context.assets.list("tessdata")?.toList() }.getOrNull().orEmpty()
        if (shipped.none { it.endsWith(".traineddata") }) return null
        val dir = File(context.filesDir, "tessdata").apply { mkdirs() }
        for (name in shipped.filter { it.endsWith(".traineddata") }) {
            val target = File(dir, name)
            if (target.isFile && target.length() > 0) continue
            val tmp = File(dir, "$name.part")
            context.assets.open("tessdata/$name").use { input -> tmp.outputStream().use { input.copyTo(it) } }
            tmp.renameTo(target)
        }
        return dir
    }

    /**
     * The words of [bitmap], which shows page [page] at `scale` pixels per point (its box is in
     * pixels), in the first shipped model that is ready. Empty when nothing was read.
     * Blocking: call off the main thread.
     */
    fun recognise(context: Context, page: Int, bitmap: Bitmap, scale: Float): List<RecognisedWord> {
        val dir = prepare(context) ?: return emptyList()
        val api = TessBaseAPI()
        try {
            val language = LANGUAGES.firstOrNull { File(dir, "$it.traineddata").isFile } ?: return emptyList()
            if (!api.init(dir.absolutePath, language)) return emptyList()
            api.pageSegMode = TessBaseAPI.PageSegMode.PSM_AUTO
            api.setImage(bitmap)
            val words = mutableListOf<RecognisedWord>()
            // The read words, each with its box, walking the page's lines in reading order.
            val iterator = api.resultIterator
            val level = TessBaseAPI.PageIteratorLevel.RIL_WORD
            var more = true
            while (more) {
                val text = iterator.getUTF8Text(level)?.trim().orEmpty()
                val box = iterator.boundingRect(level)
                if (text.isNotEmpty() && box != null && box.width() > 0 && box.height() > 0) {
                    // Pixels → points on the page as the viewer shows it.
                    words += RecognisedWord(
                        text = text.replace('\n', ' '),
                        rect = floatArrayOf(
                            box.left / scale, box.top / scale,
                            box.right / scale, box.bottom / scale,
                        ),
                    )
                }
                more = iterator.next(level)
            }
            return words
        } catch (e: Throwable) {
            return emptyList()
        } finally {
            runCatching { api.stop() }
            runCatching { api.recycle() }
        }
    }

    /** A word as the recogniser read it, and its box in points from the page's top-left corner. */
    data class RecognisedWord(val text: String, val rect: FloatArray)
}
