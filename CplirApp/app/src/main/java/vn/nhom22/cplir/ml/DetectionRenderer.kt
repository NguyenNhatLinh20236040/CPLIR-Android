package vn.nhom22.cplir.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Vẽ box, nhãn và mask lên bản sao của ảnh, đổi toạ độ letterbox về toạ độ ảnh. */
object DetectionRenderer {
    class Rendered(val bitmap: Bitmap, val maskCoverage: Float?)

    fun render(
        source: Bitmap,
        detections: List<Detection>,
        masks: List<BooleanArray>?,
        letterbox: Letterbox,
        inputSize: Int,
    ): Rendered {
        val result = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)
        val coverage = masks?.let { drawMasks(canvas, result, detections, it, letterbox, inputSize) }
        drawBoxes(canvas, detections, letterbox)
        return Rendered(result, coverage)
    }

    private fun drawMasks(
        canvas: Canvas,
        target: Bitmap,
        detections: List<Detection>,
        masks: List<BooleanArray>,
        letterbox: Letterbox,
        inputSize: Int,
    ): Float {
        if (masks.isEmpty()) return 0f
        val size = sqrt(masks[0].size.toDouble()).roundToInt()
        val ratio = size.toFloat() / inputSize
        val content = Rect(
            (letterbox.padX * ratio).roundToInt(),
            (letterbox.padY * ratio).roundToInt(),
            ((inputSize - letterbox.padX) * ratio).roundToInt(),
            ((inputSize - letterbox.padY) * ratio).roundToInt(),
        )
        val pixels = IntArray(size * size)
        // Vẽ từ điểm thấp đến cao để vật thể tin cậy nhất nằm trên cùng.
        for (i in masks.indices.reversed()) {
            val color = colorOf(detections[i].classId) and 0x00FFFFFF or (MASK_ALPHA shl 24)
            masks[i].forEachIndexed { pixel, inside -> if (inside) pixels[pixel] = color }
        }
        var covered = 0
        for (y in content.top until content.bottom) for (x in content.left until content.right) {
            if (pixels[y * size + x] != 0) covered++
        }
        val overlay = Bitmap.createBitmap(pixels, size, size, Bitmap.Config.ARGB_8888)
        canvas.drawBitmap(
            overlay, content, Rect(0, 0, target.width, target.height), Paint(Paint.FILTER_BITMAP_FLAG),
        )
        return covered.toFloat() / max(1, content.width() * content.height())
    }

    private fun drawBoxes(canvas: Canvas, detections: List<Detection>, letterbox: Letterbox) {
        val unit = max(canvas.width, canvas.height) / 320f
        val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = unit
        }
        val fill = Paint()
        val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = unit * 9f
        }
        for (d in detections.asReversed()) {
            val box = RectF(
                (d.x1 - letterbox.padX) / letterbox.scale,
                (d.y1 - letterbox.padY) / letterbox.scale,
                (d.x2 - letterbox.padX) / letterbox.scale,
                (d.y2 - letterbox.padY) / letterbox.scale,
            )
            stroke.color = colorOf(d.classId)
            fill.color = stroke.color
            canvas.drawRect(box, stroke)

            val label = "${d.label} ${(d.score * 100).roundToInt()}%"
            val height = text.textSize * 1.3f
            val width = text.measureText(label) + unit * 4
            val top = if (box.top >= height) box.top - height else box.top
            // Box sát mép phải: đẩy nhãn sang trái để không bị cắt mất phần trăm.
            val left = box.left.coerceIn(0f, max(0f, canvas.width - width))
            canvas.drawRect(left, top, left + width, top + height, fill)
            canvas.drawText(label, left + unit * 2, top + text.textSize, text)
        }
    }

    private fun colorOf(classId: Int): Int =
        Color.HSVToColor(floatArrayOf(classId * 47f % 360f, 0.85f, 0.7f))

    private const val MASK_ALPHA = 120
}
