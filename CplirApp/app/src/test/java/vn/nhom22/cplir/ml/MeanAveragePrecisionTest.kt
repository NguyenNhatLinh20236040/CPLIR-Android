package vn.nhom22.cplir.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class MeanAveragePrecisionTest {
    private fun box(classId: Int, score: Float, x1: Float, y1: Float, x2: Float, y2: Float) =
        Detection(classId, score, x1, y1, x2, y2)

    private fun square(classId: Int, score: Float, at: Float) = box(classId, score, at, at, at + 10, at + 10)

    @Test
    fun exactBoxesScoreOne() {
        val image = ImageDetections(
            truths = listOf(square(1, 1f, 0f), square(2, 1f, 50f)),
            found = listOf(square(1, 0.3f, 0f), square(2, 0.9f, 50f)),
        )
        val score = MeanAveragePrecision.compute(listOf(image))
        assertEquals(1.0, score.map50, 1e-9)
        assertEquals(1.0, score.map50To95, 1e-9)
    }

    @Test
    fun missingEverythingScoresZero() {
        val image = ImageDetections(listOf(square(1, 1f, 0f)), emptyList())
        assertEquals(0.0, MeanAveragePrecision.compute(listOf(image)).map50, 0.0)
    }

    /** Đúng, sai, đúng trên 2 nhãn: độ chính xác 1 tới recall 0,5 (51 mức) rồi 2/3 (50 mức). */
    @Test
    fun falsePositiveLowersPrecisionAfterIt() {
        val images = listOf(
            ImageDetections(listOf(square(1, 1f, 0f)), listOf(square(1, 0.9f, 0f), square(1, 0.8f, 100f))),
            ImageDetections(listOf(square(1, 1f, 0f)), listOf(square(1, 0.7f, 0f))),
        )
        assertEquals((51 + 50 * 2.0 / 3) / 101, MeanAveragePrecision.averagePrecision(images, 1, 0.5f), 1e-9)
    }

    @Test
    fun duplicateOfSameTruthIsFalsePositive() {
        val image = ImageDetections(
            listOf(square(1, 1f, 0f), square(1, 1f, 50f)),
            listOf(square(1, 0.9f, 0f), square(1, 0.8f, 0f)),
        )
        assertEquals(51.0 / 101, MeanAveragePrecision.averagePrecision(listOf(image), 1, 0.5f), 1e-9)
    }

    /** IoU 0,8 đạt ở 7 trên 10 ngưỡng (0,50 đến 0,80). */
    @Test
    fun looseBoxCountsOnlyAtLowerThresholds() {
        val image = ImageDetections(listOf(box(1, 1f, 0f, 0f, 10f, 10f)), listOf(box(1, 0.9f, 0f, 0f, 10f, 8.1f)))
        val score = MeanAveragePrecision.compute(listOf(image))
        assertEquals(1.0, score.map50, 1e-9)
        assertEquals(0.7, score.map50To95, 1e-9)
    }

    /** Lớp không có nhãn không kéo mAP xuống, đúng như COCO. */
    @Test
    fun classesWithoutTruthAreIgnored() {
        val image = ImageDetections(listOf(square(1, 1f, 0f)), listOf(square(1, 0.5f, 0f), square(7, 0.9f, 0f)))
        assertEquals(1.0, MeanAveragePrecision.compute(listOf(image)).map50, 1e-9)
    }
}
