package vn.nhom22.cplir.ml

import kotlin.math.min

/**
 * Chia ảnh [width]×[height] thành các mảnh vuông cạnh [tile] phủ kín ảnh. Mảnh cuối được lùi vào trong để không
 * vượt mép, nên các mảnh có thể chồng nhau; [minOverlap] > 0 buộc mọi cặp mảnh kề nhau chồng ít nhất chừng đó pixel.
 * Chiều nào của ảnh nhỏ hơn [tile] thì có đúng một mảnh và phần thiếu được lặp lại từ mép ảnh.
 */
class TilePlan(val width: Int, val height: Int, val tile: Int, minOverlap: Int = 0) {
    val xs: IntArray = starts(width, tile, minOverlap)
    val ys: IntArray = starts(height, tile, minOverlap)
    val count: Int get() = xs.size * ys.size

    init {
        require(width > 0 && height > 0) { "Ảnh rỗng" }
    }

    private companion object {
        fun starts(length: Int, tile: Int, overlap: Int): IntArray {
            if (length <= tile) return intArrayOf(0)
            val step = tile - overlap
            val n = (length - overlap + step - 1) / step
            return IntArray(n) { ((length - tile).toLong() * it / (n - 1)).toInt() }
        }
    }
}

/** Ghép các mảnh đã khôi phục về đúng kích cỡ ảnh gốc; vùng chồng nhau được trộn dần để không lộ đường nối. */
class TileBlender(private val plan: TilePlan) {
    private val sum = FloatArray(plan.width * plan.height * 3)
    private val weight = FloatArray(plan.width * plan.height)

    /** @param values mảnh RGB NHWC cạnh [TilePlan.tile], giá trị khoảng 0..1. */
    fun add(column: Int, row: Int, values: FloatArray) {
        val tile = plan.tile
        val x0 = plan.xs[column]
        val y0 = plan.ys[row]
        val wx = ramp(plan.xs, column)
        val wy = ramp(plan.ys, row)
        for (y in 0 until min(tile, plan.height - y0)) for (x in 0 until min(tile, plan.width - x0)) {
            val w = wx[x] * wy[y]
            val target = (y0 + y) * plan.width + x0 + x
            val source = (y * tile + x) * 3
            weight[target] += w
            for (c in 0..2) sum[target * 3 + c] += values[source + c].coerceIn(0f, 1f) * w
        }
    }

    /** Ảnh ARGB hoàn chỉnh; chỉ gọi sau khi đã [add] đủ mọi mảnh. */
    fun toPixels() = IntArray(weight.size) { i ->
        fun channel(c: Int) = (sum[i * 3 + c] / weight[i] * 255f + 0.5f).toInt()
        (0xFF shl 24) or (channel(0) shl 16) or (channel(1) shl 8) or channel(2)
    }

    /** Trọng số theo một chiều: 1 ở giữa, giảm tuyến tính về gần 0 trong vùng chồng với mảnh kề bên. */
    private fun ramp(starts: IntArray, index: Int): FloatArray {
        val tile = plan.tile
        val before = if (index > 0) starts[index - 1] + tile - starts[index] else 0
        val after = if (index < starts.lastIndex) starts[index] + tile - starts[index + 1] else 0
        return FloatArray(tile) { i ->
            val left = if (i < before) (i + 0.5f) / before else 1f
            val right = if (tile - 1 - i < after) (tile - i - 0.5f) / after else 1f
            min(left, right)
        }
    }
}
