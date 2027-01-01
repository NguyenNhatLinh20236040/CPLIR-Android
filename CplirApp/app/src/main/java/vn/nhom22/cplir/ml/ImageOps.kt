package vn.nhom22.cplir.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min

/** Phép letterbox: ảnh gốc × [scale] rồi dịch ([padX], [padY]) thành ảnh vuông của mô hình. */
class Letterbox(val scale: Float, val padX: Float, val padY: Float) {
    /** Đổi toạ độ box từ ảnh vuông của mô hình về ảnh gốc. */
    fun toSource(d: Detection) = Detection(
        d.classId, d.score,
        (d.x1 - padX) / scale, (d.y1 - padY) / scale, (d.x2 - padX) / scale, (d.y2 - padY) / scale,
    )
}

object ImageOps {
    private const val LETTERBOX_GRAY = 114

    fun newFloatBuffer(floats: Int): ByteBuffer =
        ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())

    /** Ghi ảnh vào buffer Float32 NHWC, thứ tự RGB, chuẩn hoá [0, 255] → [0, 1]. */
    fun writeRgb(pixels: IntArray, target: ByteBuffer) {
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

    /** Cắt mảnh [size]×[size] bắt đầu từ ([left], [top]); phần vượt ra ngoài ảnh lặp lại pixel ở mép. */
    fun tilePixels(pixels: IntArray, width: Int, height: Int, left: Int, top: Int, size: Int) =
        IntArray(size * size) {
            val x = min(left + it % size, width - 1)
            val y = min(top + it / size, height - 1)
            pixels[y * width + x]
        }

    fun pixelsOf(bitmap: Bitmap) = IntArray(bitmap.width * bitmap.height).also {
        bitmap.getPixels(it, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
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
