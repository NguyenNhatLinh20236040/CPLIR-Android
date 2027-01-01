package vn.nhom22.cplir.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class TilingTest {
    private fun color(x: Int, y: Int, c: Int) = ((x * 7 + y * 13 + c * 50) % 256) / 255f

    /** "Khôi phục" bằng phép đồng nhất: cắt, lặp mép như app rồi ghép lại phải ra đúng ảnh ban đầu. */
    private fun assertRoundTrip(width: Int, height: Int, tile: Int, overlap: Int) {
        val plan = TilePlan(width, height, tile, overlap)
        val blender = TileBlender(plan)
        for (row in plan.ys.indices) for (column in plan.xs.indices) {
            blender.add(column, row, FloatArray(tile * tile * 3) { i ->
                val x = (plan.xs[column] + i / 3 % tile).coerceAtMost(width - 1)
                val y = (plan.ys[row] + i / 3 / tile).coerceAtMost(height - 1)
                color(x, y, i % 3)
            })
        }
        val pixels = blender.toPixels()
        assertEquals(width * height, pixels.size)
        for (y in 0 until height) for (x in 0 until width) for (c in 0..2) {
            val actual = pixels[y * width + x] shr (16 - 8 * c) and 0xFF
            val expected = color(x, y, c) * 255
            assertTrue("($x,$y,$c): $actual khác $expected", abs(actual - expected) <= 1f)
        }
    }

    @Test
    fun exactMultipleUsesDisjointTiles() {
        val plan = TilePlan(512, 512, 256)
        assertArrayEquals(intArrayOf(0, 256), plan.xs)
        assertEquals(4, plan.count)
    }

    @Test
    fun lastTileStaysInsideTheImage() {
        assertArrayEquals(intArrayOf(0, 44), TilePlan(300, 200, 256).xs)
        assertArrayEquals(intArrayOf(0), TilePlan(300, 200, 256).ys)
    }

    @Test
    fun overlapIsAtLeastTheRequestedAmount() {
        for (length in 257..1300) {
            val xs = TilePlan(length, 10, 256, 32).xs
            assertEquals(length - 256, xs.last())
            for (i in 1 until xs.size) assertTrue("$length", xs[i - 1] + 256 - xs[i] >= 32)
        }
    }

    @Test
    fun everyPixelIsCoveredWithoutOverlapRequest() {
        for (length in 1..1300) {
            val xs = TilePlan(length, 10, 256).xs
            assertTrue("$length", xs.last() + 256 >= length)
            for (i in 1 until xs.size) assertTrue("$length", xs[i] - xs[i - 1] in 1..256)
        }
    }

    @Test
    fun splitAndMergeKeepsSizeAndContent() {
        assertRoundTrip(32, 32, 16, 0)
        assertRoundTrip(37, 21, 16, 0)
        assertRoundTrip(37, 21, 16, 4)
        assertRoundTrip(9, 40, 16, 0)
    }
}
