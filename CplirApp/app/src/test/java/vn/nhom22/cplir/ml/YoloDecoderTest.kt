package vn.nhom22.cplir.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class YoloDecoderTest {
    private val anchors = 200

    /** Tạo đầu ra channels-first [1, channels, anchors] từ vài anchor có giá trị. */
    private fun output(channels: Int, vararg cells: Triple<Int, Int, Float>) =
        FloatArray(channels * anchors).also { data ->
            for ((channel, anchor, value) in cells) data[channel * anchors + anchor] = value
        }

    private fun box(anchor: Int, cx: Float, cy: Float, w: Float, h: Float, classId: Int, score: Float) = arrayOf(
        Triple(0, anchor, cx), Triple(1, anchor, cy), Triple(2, anchor, w), Triple(3, anchor, h),
        Triple(4 + classId, anchor, score),
    )

    private fun assertBox(d: Detection, x1: Float, y1: Float, x2: Float, y2: Float) =
        assertArrayEquals(floatArrayOf(x1, y1, x2, y2), floatArrayOf(d.x1, d.y1, d.x2, d.y2), 1e-2f)

    @Test
    fun decodesPixelBoxAndDropsLowScores() {
        val data = output(84, *box(3, 320f, 200f, 100f, 50f, 2, 0.9f), *box(7, 100f, 100f, 20f, 20f, 0, 0.1f))
        val result = YoloDecoder.decode(data, intArrayOf(1, 84, anchors), 640)
        assertEquals(1, result.size)
        assertEquals("car", result[0].label)
        assertBox(result[0], 270f, 175f, 370f, 225f)
    }

    @Test
    fun normalizedBoxesAreScaledToInputSize() {
        val data = output(84, *box(3, 0.5f, 0.5f, 0.25f, 0.5f, 5, 0.8f))
        val result = YoloDecoder.decode(data, intArrayOf(1, 84, anchors), 640).single()
        assertBox(result, 240f, 160f, 400f, 480f)
    }

    @Test
    fun channelsLastLayoutGivesSameResult() {
        val first = output(84, *box(3, 320f, 200f, 100f, 50f, 2, 0.9f))
        val last = FloatArray(first.size) { first[(it % 84) * anchors + it / 84] }
        val result = YoloDecoder.decode(last, intArrayOf(1, anchors, 84), 640).single()
        assertEquals(2, result.classId)
        assertBox(result, 270f, 175f, 370f, 225f)
    }

    @Test
    fun nmsRemovesOverlapOnlyWithinSameClass() {
        val data = output(
            84,
            *box(0, 100f, 100f, 80f, 80f, 2, 0.9f),
            *box(1, 104f, 100f, 80f, 80f, 2, 0.7f),
            *box(2, 104f, 100f, 80f, 80f, 7, 0.6f),
            *box(3, 400f, 400f, 80f, 80f, 2, 0.5f),
        )
        val result = YoloDecoder.decode(data, intArrayOf(1, 84, anchors), 640)
        assertEquals(listOf(0.9f, 0.6f, 0.5f), result.map { it.score })
    }

    @Test
    fun iouOfHalfOverlap() {
        val a = Detection(0, 1f, 0f, 0f, 10f, 10f)
        val b = Detection(0, 1f, 5f, 0f, 15f, 10f)
        assertEquals(1f / 3f, YoloDecoder.iou(a, b), 1e-5f)
        assertEquals(0f, YoloDecoder.iou(a, Detection(0, 1f, 10f, 0f, 20f, 10f)), 0f)
    }

    @Test
    fun maskIsLimitedToBoxInBothPrototypeLayouts() {
        val size = 40
        val detection = Detection(0, 1f, 0f, 0f, 320f, 320f, FloatArray(32).also { it[1] = 1f })
        // Prototype 1 dương ở nửa trái (x < 10), âm ở phần còn lại.
        fun value(m: Int, x: Int) = if (m != 1) 0f else if (x < 10) 5f else -5f
        val last = FloatArray(size * size * 32) { value(it % 32, it / 32 % size) }
        val first = FloatArray(size * size * 32) { value(it / (size * size), it % size) }

        val mask = YoloDecoder.decodeMask(detection, last, intArrayOf(1, size, size, 32), 640)
        assertEquals(10 * 20, mask.count { it })
        assertTrue(mask[0])
        assertTrue(mask.contentEquals(YoloDecoder.decodeMask(detection, first, intArrayOf(1, 32, size, size), 640)))
    }

    @Test
    fun rejectsUnexpectedShape() {
        assertThrows(IllegalArgumentException::class.java) {
            YoloDecoder.decode(FloatArray(10 * anchors), intArrayOf(1, 10, anchors), 640)
        }
    }

    @Test
    fun hasEightyLabels() = assertEquals(80, CocoLabels.NAMES.distinct().size)
}
