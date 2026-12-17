package io.github.artcraftandroid.pdfcraft.ui.viewer

import android.app.Activity
import android.content.Context
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.scale
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEvent
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import io.github.artcraftandroid.pdfcraft.R
import io.github.artcraftandroid.pdfcraft.ui.AppViewModel
import io.github.artcraftandroid.pdfcraft.ui.DarkPdfColors
import io.github.artcraftandroid.pdfcraft.ui.LucideIcons
import io.github.artcraftandroid.pdfcraft.ui.OpenDocument
import io.github.artcraftandroid.pdfcraft.ui.PdfColors
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.drop

/*
 * The reader as the Persian-AROPL website's (public/books/read/index.html): its theme tokens, the
 * floating pill bar (Library, previous, page / total, next | zoom out, zoom in | smart dark mode)
 * that hides 3 s after the last touch and comes back with a tap, the pages in one column on the
 * site's near-black, and the orientation rule (landscape while reading is locked again on return,
 * full screen, until the book is closed).
 */

/** The site's `:root` tokens and the bar's own colours (the "veil" bar). */
object SiteReader {
    val bg = Color(0xFF090A0C)
    val surface = Color(0xFF101216)
    val surface2 = Color(0xFF15171B)
    /** rgba(255,255,255,.09) */
    val border = Color(0x17FFFFFF)
    val text = Color(0xFFF2EEE6)
    val muted = Color(0xFFA8A49D)
    val accent = Color(0xFFFDC35E)
    val onAccent = Color(0xFF17120A)
    /** `.page.dark` paper while a page renders. */
    val darkPaper = Color(0xFF0F1214)

    /** `.bar`: rgba(3,3,3,.94), its 1 px rgba(255,255,255,.08) edge and inset top highlight rgba(255,255,255,.06). */
    val barBg = Color(0xF0030303)
    val barEdge = Color(0x14FFFFFF)
    val barHighlight = Color(0x0FFFFFFF)
    /** `#pv, #nx, .pg`: #9b9b9b. */
    val grey = Color(0xFF9B9B9B)
    /** `.bar .sep`: rgba(255,255,255,.12). */
    val sep = Color(0x1FFFFFFF)
    /** `.ib:hover`: the text colour at 12 %. */
    val iconPressed = Color(0x1FF2EEE6)
    /** `.bar .brand:hover`: rgba(255,255,255,.06). */
    val brandPressed = Color(0x0FFFFFFF)
    /** `.textLayer ::selection`: rgba(253,195,94,.42). */
    val selection = Color(0x6BFDC35E)

    /** The page column: 16 px between pages, 12 px at the sides, at most 900 px wide, 20 px above and 60 px below. */
    val pageGap = 16.dp
    val sideMargin = 12.dp
    val maxPageWidth = 900.dp
    val padTop = 20.dp
    val padBottom = 60.dp

    /** The bar hides this long after the last touch. */
    const val HIDE_MS = 3000L

    /** `.bar` transition: .35s ease. */
    val ease = CubicBezierEasing(0.25f, 0.1f, 0.25f, 1f)
    const val BAR_MS = 350

    /** Zoom buttons and +/− keys step by 1.2, as the site's `zoom(1.2)`. */
    const val ZOOM_STEP = 1.2f
}

/** Vazirmatn (OFL, assets/fonts), the site's `--font`. */
val Vazirmatn = FontFamily(
    Font(R.font.vazirmatn_regular, FontWeight.Normal),
    Font(R.font.vazirmatn_medium, FontWeight.Medium),
    Font(R.font.vazirmatn_bold, FontWeight.Bold),
)

/** The app's colours inside the reader: the site's dark tokens, so sheets and menus over it match. */
val SiteReaderPdfColors: PdfColors = DarkPdfColors.copy(
    surface = SiteReader.surface,
    surfaceRaised = SiteReader.surface2,
    pressed = Color(0xFF1E2126),
    desk = SiteReader.bg,
    pageEdge = Color(0x00000000),
    text = SiteReader.text,
    textSecondary = SiteReader.muted,
    textTertiary = SiteReader.muted,
    icon = SiteReader.text,
    divider = Color(0xFF24262B),
    accent = SiteReader.accent,
    onAccent = SiteReader.onAccent,
    toast = SiteReader.surface2,
    onToast = SiteReader.text,
    label = SiteReader.text,
    toolAccent = SiteReader.accent,
    navBand = SiteReader.bg,
    menu = SiteReader.surface2,
    pageCard = SiteReader.surface2,
    switchOn = SiteReader.accent,
)

private fun strokeIcon(name: String, vararg paths: String): ImageVector =
    ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply {
        for (d in paths) addPath(
            pathData = addPathNodes(d),
            fill = null,
            stroke = SolidColor(Color.White),
            strokeLineWidth = 2f,
            strokeLineCap = StrokeCap.Round,
            strokeLineJoin = StrokeJoin.Round,
        )
    }.build()

/** The site bar's own SVGs (stroke 2, round caps and joins). */
object SiteIcons {
    val Previous by lazy { strokeIcon("previous", "M15 5l-7 7 7 7") }
    val Next by lazy { strokeIcon("next", "M9 5l7 7-7 7") }
    val Minus by lazy { strokeIcon("minus", "M5 12h14") }
    val Plus by lazy { strokeIcon("plus", "M12 5v14M5 12h14") }
    val Moon by lazy { strokeIcon("moon", "M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z") }
}

/** The ◐ button on a page (`.page .mode`): 30 px, 8 px in from the page's top inline-end corner. */
object PageModeButton {
    val size = 30.dp
    val inset = 8.dp

    /**
     * Its centre on screen for a page drawn in [page]. The site's document is right-to-left, so
     * its inline end, where the button sits, is the page's left.
     */
    fun center(page: androidx.compose.ui.geometry.Rect, density: Float): Offset {
        val half = size.value * density / 2f
        val inset = inset.value * density
        return Offset(page.left + inset + half, page.top + inset + half)
    }

    fun hit(page: androidx.compose.ui.geometry.Rect, p: Offset, density: Float): Boolean {
        val r = size.value * density / 2f + 4f * density
        return (p - center(page, density)).getDistance() <= r
    }
}

/** Draws every visible page's ◐ button (opacity .7, as on touch screens). */
fun DrawScope.drawPageModeButtons(doc: OpenDocument) {
    val v = doc.viewer
    val d = density
    val r = PageModeButton.size.value * d / 2f
    for (i in v.visiblePages()) {
        val page = v.pageRectOnScreen(i)
        if (page.width < 3 * r || page.height < 3 * r) continue
        val c = PageModeButton.center(page, d)
        // rgba(30,35,39,.8) in a 1 px rgba(128,128,128,.5) ring, all at .7
        drawCircle(Color(0xFF1E2327).copy(alpha = 0.8f * 0.7f), r, c)
        drawCircle(Color(0x80808080).copy(alpha = 0.5f * 0.7f), r - 0.5f * d, c, style = Stroke(1f * d))
        // ◐: a white ring, its left half filled
        val g = 6.5f * d
        drawArc(Color.White.copy(alpha = 0.7f), 90f, 180f, true, Offset(c.x - g, c.y - g), Size(2 * g, 2 * g))
        drawCircle(Color.White.copy(alpha = 0.7f), g, c, style = Stroke(1.3f * d))
    }
}

/** The page column's side margin: 12 dp, more on a wide screen so pages are at most 900 dp wide. */
fun siteSideMargin(viewWidthDp: Float): Dp = maxOf(SiteReader.sideMargin, ((viewWidthDp - SiteReader.maxPageWidth.value) / 2f).dp)

/**
 * The floating bar. [visible] slides it up and out (translateY(-100% - 24px), fading); [onHold]
 * reports while the page field is being typed in (the bar then stays). [compact] is the site's
 * `max-width: 420px` rules.
 */
@Composable
fun SiteReaderBar(
    visible: Boolean,
    page: Int,
    pageCount: Int,
    darkOn: Boolean,
    top: Dp,
    onLibrary: () -> Unit,
    onPrevious: () -> Unit,
    onNext: () -> Unit,
    onGoTo: (Int) -> Unit,
    onZoomOut: () -> Unit,
    onZoomIn: () -> Unit,
    onDark: () -> Unit,
    onMore: () -> Unit,
    onTouch: () -> Unit,
    onHold: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val compact = LocalConfiguration.current.screenWidthDp <= 420
    val shown by animateFloatAsState(if (visible) 1f else 0f, tween(SiteReader.BAR_MS, easing = SiteReader.ease), label = "bar")
    val pill = RoundedCornerShape(percent = 50)
    val screenW = LocalConfiguration.current.screenWidthDp.dp
    // the bar is laid out left to right whatever the language, as the site's (direction: ltr)
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr) {
        Row(
            modifier
                .padding(top = top + 12.dp)
                .widthIn(max = screenW - if (compact) 16.dp else 24.dp)
                .graphicsLayer {
                    translationY = -(size.height + 24.dp.toPx() + (top + 12.dp).toPx()) * (1f - shown)
                    alpha = shown
                }
                .shadow(18.dp, pill, clip = false, ambientColor = Color(0x73000000), spotColor = Color(0x73000000))
                .clip(pill)
                .drawBehind {
                    val cr = CornerRadius(size.height / 2f)
                    drawRoundRect(SiteReader.barHighlight, cornerRadius = cr)
                    drawRoundRect(SiteReader.barBg, topLeft = Offset(0f, 1.dp.toPx()), size = Size(size.width, size.height - 1.dp.toPx()), cornerRadius = cr)
                }
                .border(1.dp, SiteReader.barEdge, pill)
                // any touch on the bar keeps it up a while longer
                .pointerInput(Unit) {
                    awaitPointerEventScope {
                        while (true) {
                            awaitPointerEvent(PointerEventPass.Initial)
                            onTouch()
                        }
                    }
                }
                .padding(horizontal = if (compact) 6.dp else 8.dp, vertical = if (compact) 5.dp else 6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Brand(stringResource(R.string.reader_library), compact, onLibrary)
            BarButton(SiteIcons.Previous, stringResource(R.string.reader_previous_page), SiteReader.grey, compact, onPrevious)
            PageField(page, pageCount, compact, onGoTo, onHold)
            BarButton(SiteIcons.Next, stringResource(R.string.reader_next_page), SiteReader.grey, compact, onNext)
            Sep(compact)
            BarButton(SiteIcons.Minus, stringResource(R.string.reader_zoom_out), SiteReader.accent, compact, onZoomOut)
            BarButton(SiteIcons.Plus, stringResource(R.string.reader_zoom_in), SiteReader.accent, compact, onZoomIn)
            Sep(compact)
            // #dm.on keeps a transparent background: on and off look alike, as on the site
            BarButton(SiteIcons.Moon, stringResource(R.string.reader_smart_dark), SiteReader.accent, compact, onDark, checked = darkOn)
            // not on the site: the app's tools, sheets and editing live behind this
            BarButton(LucideIcons.Ellipsis, stringResource(R.string.common_more_options), SiteReader.grey, compact, onMore)
        }
    }
}

@Composable
private fun Brand(label: String, compact: Boolean, onClick: () -> Unit) {
    val source = remember { MutableInteractionSource() }
    val pressed by source.collectIsPressedAsState()
    Box(
        Modifier.height(36.dp).clip(CircleShape)
            .background(if (pressed) SiteReader.brandPressed else Color.Transparent)
            .clickable(source, indication = null, role = Role.Button, onClick = onClick)
            .padding(start = if (compact) 6.dp else 12.dp, end = if (compact) 8.dp else 14.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(label, color = SiteReader.accent, fontFamily = Vazirmatn, fontWeight = FontWeight.Bold, fontSize = if (compact) 14.7.sp else 16.sp, maxLines = 1)
    }
}

@Composable
private fun BarButton(icon: ImageVector, description: String, tint: Color, compact: Boolean, onClick: () -> Unit, checked: Boolean? = null) {
    val source = remember { MutableInteractionSource() }
    val pressed by source.collectIsPressedAsState()
    Box(
        Modifier.defaultMinSize(minWidth = if (compact) 30.dp else 36.dp).height(if (compact) 34.dp else 36.dp)
            .scale(if (pressed) 0.9f else 1f)
            .clip(CircleShape)
            .background(if (pressed) SiteReader.iconPressed else Color.Transparent)
            .clickable(source, indication = null, role = Role.Button, onClick = onClick)
            .semantics {
                contentDescription = description
                if (checked != null) selected = checked
            },
        contentAlignment = Alignment.Center,
    ) {
        Icon(icon, null, tint = if (pressed && tint == SiteReader.grey) SiteReader.text else tint, modifier = Modifier.size(18.dp))
    }
}

@Composable
private fun Sep(compact: Boolean) {
    Spacer(Modifier.padding(horizontal = if (compact) 3.dp else 8.dp).width(1.dp).height(22.dp).background(SiteReader.sep))
}

/** `.pg`: the page number (typed to jump) and "/ total", in grey. */
@Composable
private fun PageField(page: Int, pageCount: Int, compact: Boolean, onGoTo: (Int) -> Unit, onHold: (Boolean) -> Unit) {
    val focus = LocalFocusManager.current
    var focused by remember { mutableStateOf(false) }
    var value by remember { mutableStateOf(TextFieldValue(page.toString())) }
    // follows the reading while not being typed in
    LaunchedEffect(page, focused) { if (!focused) value = TextFieldValue(page.toString()) }
    val size = if (compact) 14.4.sp else 15.2.sp
    val style = TextStyle(color = SiteReader.grey, fontFamily = Vazirmatn, fontWeight = FontWeight.Normal, fontSize = size, textAlign = TextAlign.End)
    val description = stringResource(R.string.reader_page_number)
    fun commit() {
        value.text.trim().toIntOrNull()?.let { onGoTo(it) }
        focus.clearFocus()
    }
    Row(Modifier.padding(horizontal = if (compact) 3.dp else 8.dp), verticalAlignment = Alignment.CenterVertically) {
        BasicTextField(
            value = value,
            onValueChange = { v -> value = v.copy(text = v.text.filter { it.isDigit() }.take(6)) },
            singleLine = true,
            textStyle = style,
            cursorBrush = SolidColor(SiteReader.accent),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Go),
            keyboardActions = KeyboardActions(onGo = { commit() }, onDone = { commit() }),
            modifier = Modifier.width(if (compact) 28.dp else 34.dp)
                .semantics { contentDescription = description }
                .onFocusChanged {
                    if (it.isFocused && !focused) value = value.copy(selection = TextRange(0, value.text.length))
                    focused = it.isFocused
                    onHold(it.isFocused)
                }
                .then(if (focused) Modifier.border(1.dp, SiteReader.accent, RoundedCornerShape(6.dp)) else Modifier)
                .padding(vertical = 2.dp),
        )
        Spacer(Modifier.width(3.dp))
        Text("/ $pageCount", style = style.copy(textAlign = TextAlign.Start), maxLines = 1)
    }
}

/**
 * The site's bar timing: up when the book opens, hidden [SiteReader.HIDE_MS] after the last touch
 * unless [held] (page number being typed, a sheet or tool up), back with a tap on the page.
 */
@Composable
fun SiteReaderAutoHide(ctl: ViewerController, touches: Int, held: Boolean) {
    LaunchedEffect(ctl.barsVisible, touches, held, ctl.barsLocked) {
        if (!ctl.barsVisible || held || ctl.barsLocked) return@LaunchedEffect
        delay(SiteReader.HIDE_MS)
        if (!ctl.barsLocked) ctl.barsVisible = false
    }
}

private const val ORIENT_PREFS = "site_reader"
private const val ORIENT_KEY = "reader-orient"

/**
 * The site's orientation rule (commits 4247294 … b23a763): the orientation is noted while
 * reading (scrolling and touching, never on leaving: some phones turn to portrait before the app
 * is hidden); if it was landscape, coming back locks landscape again until the book is closed.
 * Returns the "note it now" call for touches.
 */
@Composable
fun rememberSiteReaderOrientation(vm: AppViewModel, doc: OpenDocument): () -> Unit {
    val context = LocalContext.current
    val activity = context as? Activity
    val prefs = remember { context.getSharedPreferences(ORIENT_PREFS, Context.MODE_PRIVATE) }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val note: () -> Unit = remember(activity, lifecycle) {
        {
            if (activity != null && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                val o = if (activity.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE) "landscape" else "portrait"
                if (prefs.getString(ORIENT_KEY, "") != o) prefs.edit().putString(ORIENT_KEY, o).apply()
            }
        }
    }
    val keep: () -> Unit = remember(activity) {
        {
            if (activity != null && prefs.getString(ORIENT_KEY, "") == "landscape") {
                activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
            }
        }
    }
    LaunchedEffect(doc) {
        keep()
        snapshotFlow { doc.viewer.scrollX to doc.viewer.scrollY }.drop(1).collect { note() }
    }
    DisposableEffect(lifecycle) {
        val o = LifecycleEventObserver { _, e -> if (e == Lifecycle.Event.ON_START) keep() }
        lifecycle.addObserver(o)
        onDispose { lifecycle.removeObserver(o) }
    }
    val current by rememberUpdatedState(vm)
    DisposableEffect(doc) {
        onDispose {
            // the book was closed (not the app sent away): forget it and let the phone turn freely
            if (current.document !== doc) {
                prefs.edit().remove(ORIENT_KEY).apply()
                activity?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
            }
        }
    }
    return note
}

/** The site's keys: Esc closes, ←/PageDown next, →/PageUp previous (the site reads right to left), D dark, +/− zoom. */
fun siteReaderKey(
    e: KeyEvent,
    onClose: () -> Unit,
    onPrevious: () -> Unit,
    onNext: () -> Unit,
    onDark: () -> Unit,
    onZoom: (Float) -> Unit,
): Boolean {
    if (e.type != KeyEventType.KeyDown) return false
    when (e.key) {
        Key.Escape -> onClose()
        Key.DirectionRight, Key.PageUp -> onPrevious()
        Key.DirectionLeft, Key.PageDown -> onNext()
        Key.D -> onDark()
        Key.Plus, Key.Equals, Key.NumPadAdd -> onZoom(SiteReader.ZOOM_STEP)
        Key.Minus, Key.NumPadSubtract -> onZoom(1f / SiteReader.ZOOM_STEP)
        else -> return false
    }
    return true
}

/** A counter bumped by touches on the bar, to restart its hide timer. */
@Composable
fun rememberTouchCounter() = remember { mutableIntStateOf(0) }
