package vn.nhom22.cplir.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min
import kotlin.math.roundToInt

/** Phép letterbox: ảnh gốc × [scale] rồi dịch ([padX], [padY]) thành ảnh vuông của mô hình. */
class Letterbox(val scale: Float, val padX: Float, val padY: Float)

object ImageOps {
    private const val LETTERBOX_GRAY = 114

    fun newFloatBuffer(floats: Int): ByteBuffer =
        ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())

    /** Ghi ảnh vào buffer Float32 NHWC, thứ tự RGB, chuẩn hoá [0, 255] → [0, 1]. */
    fun writeRgb(bitmap: Bitmap, target: ByteBuffer) {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val values = FloatArray(pixels.size * 3)
        var i = 0
        for (p in pixels) {
            values[i++] = Color.red(p) / 255f
            values[i++] = Color.green(p) / 255f
            values[i++] = Color.blue(p) / 255f
        }
        target.rewind()
        target.asFloatBuffer().put(values)
        target.rewind()
    }

    /** Dựng Bitmap từ tensor RGB NHWC, clamp về [0, 1]. */
    fun rgbToBitmap(values: FloatArray, size: Int): Bitmap {
        fun channel(v: Float) = (v.coerceIn(0f, 1f) * 255f).roundToInt()
        val pixels = IntArray(size * size) {
            Color.rgb(channel(values[it * 3]), channel(values[it * 3 + 1]), channel(values[it * 3 + 2]))
        }
        return Bitmap.createBitmap(pixels, size, size, Bitmap.Config.ARGB_8888)
    }

    fun letterbox(source: Bitmap, size: Int): Pair<Bitmap, Letterbox> {
        val scale = min(size.toFloat() / source.width, size.toFloat() / source.height)
        val width = source.width * scale
        val height = source.height * scale
        val padX = (size - width) / 2f
        val padY = (size - height) / 2f
        val result = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(result).apply {
            drawColor(Color.rgb(LETTERBOX_GRAY, LETTERBOX_GRAY, LETTERBOX_GRAY))
            drawBitmap(source, null, RectF(padX, padY, padX + width, padY + height), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        return result to Letterbox(scale, padX, padY)
    }
}
