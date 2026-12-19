package io.github.artcraftandroid.pdfcraft.engine

/**
 * Files the reader opens besides PDFs: Create PDF's converter (the engine's `doc_create_multiple`)
 * turns them into a PDF in the cache, which then opens like any other. Images the engine can't
 * embed (WebP, HEIC, AVIF…) are decoded by Android and handed over as PNG or JPEG first.
 */
object Convertible {
    /** Office files the engine converts (the legacy binary ones only get "resave it as…", so aren't claimed). */
    val OFFICE = arrayOf(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/rtf", "text/rtf",
    )

    /** What Open offers besides PDF (keep in step with the manifest's intent filters). */
    val TYPES = arrayOf("image/*", "text/plain", "text/markdown", "text/x-markdown") + OFFICE

    /** Image types the engine embeds as they are. */
    private val ENGINE_IMAGES = setOf("image/jpeg", "image/jpg", "image/png", "image/tiff", "image/gif", "image/bmp", "image/x-ms-bmp", "image/jp2", "image/jpx")

    /** Whether the first bytes of a file are a PDF's (its header may come after some junk). */
    fun isPdf(head: ByteArray): Boolean = String(head, Charsets.ISO_8859_1).contains("%PDF-")

    /** Whether an image of [mime] must be re-encoded before the engine can embed it. */
    fun needsReencoding(mime: String?): Boolean = mime != null && mime.startsWith("image/") && mime.lowercase() !in ENGINE_IMAGES

    /**
     * The name to hand the converter [name] under: it knows plain text only as `.txt`/`.text`, so
     * other text (Markdown, a nameless `text/plain`) gets `.txt` added; anything else stays as it is.
     */
    fun sourceName(name: String, mime: String?): String {
        val lower = name.lowercase()
        val text = mime != null && mime.startsWith("text/") && mime !in OFFICE
        return if (text && !lower.endsWith(".txt") && !lower.endsWith(".text")) "$name.txt" else name
    }
}
