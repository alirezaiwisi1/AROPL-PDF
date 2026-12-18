package io.github.artcraftandroid.pdfcraft.ui.viewer

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.AnimationVector2D
import androidx.compose.animation.core.VectorConverter
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.splineBasedDecay
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.ui.input.pointer.PointerInputScope
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerEventTimeoutCancellationException
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.PointerType
import androidx.compose.ui.input.pointer.isCtrlPressed
import androidx.compose.ui.input.pointer.isSecondaryPressed
import androidx.compose.ui.input.pointer.isTertiaryPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** How the canvas draws pages: their surround and paper, and the page colour mode. */
data class CanvasLook(
    val background: Color,
    val pageShadow: Color,
    /** Veil, the smart dark mode: which pages draw dark, and the pictures they keep in colour. */
    val veil: Veil? = null,
)

/** Screen pixels a mouse wheel's notch scrolls (the reference's step). */
private const val WHEEL_STEP = 100f

/** How soon after one the wheel may turn another single page. */
private const val WHEEL_TURN_MS = 800L

/**
 * The document view: pages laid out by [state], pinch to zoom, drag and fling to scroll, double
 * tap to zoom in or back out (and [onDoubleTap]), tap for [onTap] (bars), long press for [onLongPress]. [overlay]
 * draws over the pages in screen space (selection, search hits, comments being made). When
 * [gesturesEnabled] is false a tool above takes the touches itself. A mouse wheel scrolls (zooms
 * with Ctrl, then [onWheelZoom]), a mouse drag goes to [onMouseSelect] when there is one, and a
 * hovering mouse to [onMouseHover].
 */
@Composable
fun PageCanvas(
    state: ViewerState,
    images: PageImages,
    generation: Long,
    look: CanvasLook,
    modifier: Modifier = Modifier,
    gap: Dp = 8.dp,
    margin: Dp = 0.dp,
    gesturesEnabled: Boolean = true,
    onTap: (Offset, PagePoint?) -> Unit = { _, _ -> },
    /** A tap that turned out not to be the first of a double tap (see [detectQuickTaps]). */
    onSingleTap: (Offset, PagePoint?) -> Unit = { _, _ -> },
    onLongPress: (Offset, PagePoint?) -> Unit = { _, _ -> },
    onDoubleTap: () -> Unit = {},
    onGestureStart: () -> Unit = {},
    /** A drag with the mouse's main button: from and to, on the page it began on (text selection). */
    onMouseSelect: ((PagePoint, PagePoint) -> Unit)? = null,
    /** The mouse moved over the pages with no button down (screen position). */
    onMouseHover: (Offset) -> Unit = {},
    /** Ctrl and the wheel zoomed. */
    onWheelZoom: () -> Unit = {},
    overlay: DrawScope.() -> Unit = {},
) {
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    state.gap = with(density) { gap.toPx() }
    state.margin = with(density) { margin.toPx() }
    // device pixels per point no render goes past (deep zoom stretches the last tiles); requests
    // and drawing must use the same cap, or tiles are looked up at one scale and placed at another
    val maxScale = with(density) { 16.dp.toPx() }
    val flinger = remember { arrayOfNulls<Job>(1) }
    val mouseSelect by rememberUpdatedState(onMouseSelect)
    val mouseHover by rememberUpdatedState(onMouseHover)
    val wheelZoom by rememberUpdatedState(onWheelZoom)

    // keep the renderers working on what is in view
    LaunchedEffect(state, images, generation) {
        snapshotFlow { listOf(state.zoom, state.scrollX to state.scrollY, state.layout, state.pinching) }.collect {
            images.want(state.requests(generation, maxScale))
        }
    }

    Box(
        modifier
            .fillMaxSize()
            .onSizeChanged { s: IntSize -> state.setViewport(s.width.toFloat(), s.height.toFloat()) }
            .pointerInput(state, gesturesEnabled) {
                if (!gesturesEnabled) return@pointerInput
                detectQuickTaps(
                    onDoubleTap = { p ->
                        onDoubleTap()
                        flinger[0]?.cancel()
                        val from = state.zoom
                        // zoomed out: back to fit-width; fit-width: in; zoomed in: back to fit-width
                        val to = if (from < 0.99f) 1f else if (from < 1.6f) 2.5f else 1f
                        flinger[0] = scope.launch {
                            val anim = Animatable(from)
                            anim.animateTo(to, tween(DOUBLE_TAP_MS)) { state.zoomTo(value, p) }
                            if (state.mode == PageMode.SinglePage && to <= 1f) state.goToPage(state.currentPage)
                        }
                    },
                    onTap = { p -> onTap(p, state.screenToPage(p)) },
                    onSingleTap = { p -> onSingleTap(p, state.screenToPage(p)) },
                    onLongPress = { p -> onLongPress(p, state.screenToPage(p)) },
                    onPress = { flinger[0]?.cancel() },
                )
            }
            // a mouse wheel scrolls, a single page turning at its edge, and with Ctrl zooms about
            // the pointer, as the reference's viewer does
            .pointerInput(state) {
                var lastTurn = 0L
                awaitPointerEventScope {
                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull() ?: continue
                        if (event.type == PointerEventType.Move && change.type == PointerType.Mouse && !change.pressed) mouseHover(change.position)
                        if (event.type != PointerEventType.Scroll) continue
                        val d = change.scrollDelta
                        if (d == Offset.Zero) continue
                        flinger[0]?.cancel()
                        when {
                            event.keyboardModifiers.isCtrlPressed -> {
                                state.zoomStep(if (d.y < 0f) 1 else -1, change.position)
                                wheelZoom()
                            }
                            state.mode == PageMode.SinglePage -> {
                                val rest = state.scrollBy(0f, -d.y * WHEEL_STEP)
                                if (rest.y != 0f && change.uptimeMillis - lastTurn > WHEEL_TURN_MS) {
                                    lastTurn = change.uptimeMillis
                                    state.goToPage(state.currentPage + if (d.y > 0f) 1 else -1)
                                }
                            }
                            else -> state.scrollBy(-d.x * WHEEL_STEP, -d.y * WHEEL_STEP)
                        }
                        change.consume()
                    }
                }
            }
            .pointerInput(state, gesturesEnabled) {
                if (!gesturesEnabled) return@pointerInput
                val touchSlop = viewConfiguration.touchSlop
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    flinger[0]?.cancel()
                    // a drag with the mouse's main button selects text instead of moving the page; the
                    // right and middle buttons still move it
                    val buttons = currentEvent.buttons
                    val select = mouseSelect
                        ?.takeIf { down.type == PointerType.Mouse && !buttons.isSecondaryPressed && !buttons.isTertiaryPressed }
                        ?.let { f -> state.screenToPage(down.position)?.let { from -> from to f } }
                    if (select != null) {
                        val (from, report) = select
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break
                            if ((change.position - down.position).getDistance() > touchSlop) {
                                state.screenToPageOf(from.page, change.position)?.let { report(from, it) }
                                change.consume()
                            }
                        }
                        return@awaitEachGesture
                    }
                    val tracker = VelocityTracker()
                    tracker.addPosition(down.uptimeMillis, down.position)
                    var moved = Offset.Zero
                    var zoomed = 1f
                    var started = false
                    var pinched = false
                    var centroid = down.position
                    var lastChange: PointerInputChange = down
                    // whole pages re-render for the new zoom once the fingers lift, not at every step
                    try { while (true) {
                        val event = awaitPointerEvent()
                        val pressed = event.changes.filter { it.pressed }
                        if (pressed.isEmpty()) break
                        val zoomChange = event.calculateZoom()
                        val pan = event.calculatePan()
                        if (!started) {
                            moved += pan
                            zoomed *= zoomChange
                            if (moved.getDistance() > touchSlop || abs(1f - zoomed) * size.width / 2f > touchSlop) {
                                started = true
                                onGestureStart()
                            }
                        }
                        if (started) {
                            if (pressed.size > 1) {
                                pinched = true
                                state.setPinching(true)
                                val c = event.calculateCentroid()
                                centroid = c
                                if (zoomChange != 1f) state.zoomBy(zoomChange, c)
                            }
                            if (pan != Offset.Zero) state.scrollBy(pan.x, pan.y)
                            event.changes.forEach { if (it.positionChanged()) it.consume() }
                        }
                        lastChange = pressed.first()
                        tracker.addPosition(lastChange.uptimeMillis, lastChange.position)
                    } } finally {
                        state.setPinching(false)
                    }
                    if (!started) return@awaitEachGesture
                    val v = tracker.calculateVelocity()
                    val velocity = if (pinched) Offset.Zero else Offset(v.x, v.y)
                    val rest = if (pinched) state.pinchRest() else null
                    flinger[0] = scope.launch {
                        if (rest != null) {
                            val anim = Animatable(state.zoom)
                            anim.animateTo(rest, tween(DOUBLE_TAP_MS)) { state.zoomTo(value, centroid) }
                        } else {
                            settle(state, velocity, density.density)
                        }
                    }
                }
            },
    ) {
        Canvas(Modifier.fillMaxSize()) {
            // read the image version so arrivals redraw
            images.version
            drawRect(look.background)
            drawPages(state, images, generation, look, maxScale)
            overlay()
        }
    }
}

/** After a gesture: fling (with decay), or in single-page mode come to rest on a page. */
private suspend fun settle(state: ViewerState, velocity: Offset, density: Float) {
    if (state.mode == PageMode.SinglePage && state.zoom <= 1.01f) {
        val target = state.snapTarget(velocity.x)
        val anim = Animatable(state.scrollX)
        anim.animateTo(target, spring(stiffness = 600f), initialVelocity = -velocity.x) { state.setScroll(value, 0f) }
        return
    }
    // E-ink mode: the page stops where the finger lifts (a fling's glide would redraw the panel)
    if (velocity.getDistance() < 50f || io.github.artcraftandroid.pdfcraft.ui.AppMotion.eInk) return
    val anim: Animatable<Offset, AnimationVector2D> = Animatable(Offset.Zero, Offset.VectorConverter)
    var last = Offset.Zero
    anim.animateDecay(velocity, splineBasedDecay(androidx.compose.ui.unit.Density(density))) {
        val d = value - last
        last = value
        val left = state.scrollBy(d.x, d.y)
        // stop at the ends instead of decaying against them
        if (abs(left.x) > 0.5f && abs(left.y) > 0.5f) throw CancellationException("at the edge")
    }
}

private fun DrawScope.drawPages(state: ViewerState, images: PageImages, gen: Long, look: CanvasLook, maxScale: Float) {
    val level = state.detailLevel()
    for (i in state.visiblePages()) {
        val r = state.pageRectOnScreen(i)
        // a thin shadow line around the paper, as a printed page on a grey desk
        drawRect(look.pageShadow, topLeft = Offset(r.left - 1f, r.top - 1f), size = Size(r.width + 2f, r.height + 2f))
        val base = images.get(state.baseKey(i, gen, state.baseLevel(), maxScale)) ?: images.get(state.baseKey(i, gen, 0, maxScale)) ?: images.latestBase(i)
        val veil = look.veil
        val boxes = veil?.boxes?.get(i)
        val wantsDark = veil != null && veil.dark(i, base?.nativeDark == true)
        // a dark page waits for its pictures' boxes, so its photos never flash inverted
        if (wantsDark && boxes == null) {
            drawRect(Veil.Paper, topLeft = r.topLeft, size = r.size)
            continue
        }
        val dark = wantsDark
        // the pictures a dark page keeps in colour, on screen
        val kept = if (veil != null && dark) {
            val k = r.width / state.pages[i].width
            boxes.orEmpty().map { b -> Rect(r.left + b[0] * k, r.top + b[1] * k, r.left + b[2] * k, r.top + b[3] * k) }
        } else emptyList()
        drawRect(if (dark) Veil.Paper else Color.White, topLeft = r.topLeft, size = r.size)
        if (base != null) drawImageIn(base, baseRect(base, r, state.pixelsPerPoint(i)), dark, kept)
        if (level > 0) {
            val k = state.pixelsPerPoint(i) / state.levelScale(i, level, maxScale)
            // every tile of this page at this level that is ready
            for (key in state.tileKeysOnScreen(i, gen, level, maxScale)) {
                val t = images.get(key) ?: continue
                val dst = Rect(r.left + t.x * k, r.top + t.y * k, r.left + (t.x + t.bitmap.width) * k, r.top + (t.y + t.bitmap.height) * k)
                drawImageIn(t, dst, dark, kept)
            }
        }
    }
}

/**
 * Where whole-page [img] goes on [page] (its rectangle on screen) at [pixelsPerPoint]: sized from
 * its own pixels, so a render at the screen's scale is drawn 1:1 rather than stretched by the
 * pixel the page's size rounds to (a resample that blurs all its text); [page] itself for a
 * stand-in whose page has since changed shape.
 */
internal fun baseRect(img: PageImage, page: Rect, pixelsPerPoint: Float): Rect {
    val k = pixelsPerPoint / img.scale
    val w = img.bitmap.width * k
    val h = img.bitmap.height * k
    val slack = 2f * maxOf(1f, k)
    return if (abs(w - page.width) <= slack && abs(h - page.height) <= slack) Rect(page.left, page.top, page.left + w, page.top + h) else page
}

/** [img] in [dst]: through Veil's filter when [dark], with the [kept] boxes (screen) drawn again in colour over it. */
private fun DrawScope.drawImageIn(img: PageImage, dst: Rect, dark: Boolean, kept: List<Rect> = emptyList()) {
    val l = dst.left.roundToInt()
    val t = dst.top.roundToInt()
    val draw = { filter: androidx.compose.ui.graphics.ColorFilter? ->
        drawImage(
            img.bitmap,
            srcOffset = IntOffset.Zero,
            srcSize = IntSize(img.bitmap.width, img.bitmap.height),
            dstOffset = IntOffset(l, t),
            dstSize = IntSize((dst.right.roundToInt() - l).coerceAtLeast(1), (dst.bottom.roundToInt() - t).coerceAtLeast(1)),
            filterQuality = FilterQuality.Medium,
            colorFilter = filter,
        )
    }
    draw(if (dark) Veil.filter else null)
    for (b in kept) {
        val c = b.intersect(dst)
        if (c.width > 0f && c.height > 0f) clipRect(c.left, c.top, c.right, c.bottom) { draw(null) }
    }
}

private const val DOUBLE_TAP_MS = 250

/**
 * Taps without waiting: [onTap] runs as the finger lifts, where detectTapGestures holds it back
 * for the double-tap timeout (about 300 ms) to rule out a second tap, which made showing the bars
 * lag. A second tap soon after is still a double tap ([onDoubleTap] then undoes what the first
 * tap did to the bars); a long press is [onLongPress]. [onSingleTap] runs once the double-tap
 * timeout has passed with no second tap: what a tap must not do on the way to a double tap
 * (follow a link, open a field or comment, turn the page). A second tap far from the first is
 * a tap of its own. [onPress] runs at every touch down.
 */
internal suspend fun PointerInputScope.detectQuickTaps(
    onDoubleTap: (Offset) -> Unit,
    onTap: (Offset) -> Unit,
    onLongPress: (Offset) -> Unit = {},
    onPress: () -> Unit = {},
    onSingleTap: (Offset) -> Unit = {},
) = awaitEachGesture {
    val down = awaitFirstDown()
    onPress()
    var long = false
    val up = try {
        withTimeout(viewConfiguration.longPressTimeoutMillis) { waitForUpOrCancellation() }
    } catch (e: PointerEventTimeoutCancellationException) {
        long = true
        null
    }
    if (long) {
        onLongPress(down.position)
        // the rest of this touch belongs to the long press
        do {
            val event = awaitPointerEvent()
            event.changes.forEach { it.consume() }
        } while (event.changes.any { it.pressed })
        return@awaitEachGesture
    }
    if (up == null) return@awaitEachGesture
    up.consume()
    var tap: PointerInputChange = up
    while (true) {
        onTap(tap.position)
        val first = tap
        // a second tap soon after, near the first: a double tap
        val second = withTimeoutOrNull(viewConfiguration.doubleTapTimeoutMillis) {
            var d: PointerInputChange
            do {
                d = awaitFirstDown()
            } while (d.uptimeMillis - first.uptimeMillis < viewConfiguration.doubleTapMinTimeMillis)
            d
        }
        if (second == null) {
            onSingleTap(first.position)
            return@awaitEachGesture
        }
        onPress()
        val far = (second.position - first.position).getDistance() > viewConfiguration.touchSlop * 4f
        val secondUp = withTimeoutOrNull(viewConfiguration.longPressTimeoutMillis) { waitForUpOrCancellation() }
        if (far) {
            // the first was a single tap; the second, elsewhere, is a new one
            onSingleTap(first.position)
            tap = secondUp?.also { it.consume() } ?: return@awaitEachGesture
            continue
        }
        if (secondUp == null) return@awaitEachGesture
        secondUp.consume()
        onDoubleTap(secondUp.position)
        return@awaitEachGesture
    }
}
