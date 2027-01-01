package vn.nhom22.cplir.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import vn.nhom22.cplir.R

/** Bên trái vạch là ảnh trước, bên phải là ảnh sau khôi phục. */
@Composable
fun CompareSlider(before: Bitmap, after: Bitmap, modifier: Modifier = Modifier) {
    var split by rememberSaveable { mutableFloatStateOf(0.5f) }
    Box(
        modifier
            .fillMaxWidth()
            .aspectRatio(before.width.toFloat() / before.height)
            .clip(RoundedCornerShape(12.dp))
            .pointerInput(Unit) {
                detectTapGestures { split = (it.x / size.width).coerceIn(0f, 1f) }
            }
            .pointerInput(Unit) {
                detectHorizontalDragGestures { change, _ ->
                    change.consume()
                    split = (change.position.x / size.width).coerceIn(0f, 1f)
                }
            },
    ) {
        Image(after.asImageBitmap(), stringResource(R.string.after), Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
        Image(
            before.asImageBitmap(),
            stringResource(R.string.before),
            Modifier
                .fillMaxSize()
                .drawWithContent {
                    val x = size.width * split
                    clipRect(right = x) { this@drawWithContent.drawContent() }
                    drawLine(Color.White, Offset(x, 0f), Offset(x, size.height), strokeWidth = 3.dp.toPx())
                },
            contentScale = ContentScale.FillBounds,
        )
        ImageTag(stringResource(R.string.before), Modifier.align(Alignment.BottomStart))
        ImageTag(stringResource(R.string.after), Modifier.align(Alignment.BottomEnd))
    }
}

@Composable
private fun ImageTag(text: String, modifier: Modifier) {
    Surface(modifier.padding(8.dp), RoundedCornerShape(6.dp), Color.Black.copy(alpha = 0.6f), Color.White) {
        Text(text, Modifier.padding(horizontal = 8.dp, vertical = 4.dp), style = MaterialTheme.typography.labelMedium)
    }
}
