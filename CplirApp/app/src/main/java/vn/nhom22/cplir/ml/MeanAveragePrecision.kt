package vn.nhom22.cplir.ml

/** mAP của một tập ảnh, giá trị 0..1. */
class MapScore(val map50: Double, val map50To95: Double)

/** Vật thể có nhãn ([truths], điểm số bị bỏ qua) và vật thể mô hình tìm được ([found]) trên cùng một ảnh. */
class ImageDetections(val truths: List<Detection>, val found: List<Detection>)

/**
 * mAP theo cách của COCO: nội suy độ chính xác tại 101 mức recall rồi lấy trung bình trên các lớp có nhãn.
 * Không phụ thuộc Android nên kiểm thử được bằng JUnit thường.
 */
object MeanAveragePrecision {
    private const val RECALL_STEPS = 100
    private val IOU_THRESHOLDS = List(10) { 0.5f + 0.05f * it }

    fun compute(images: List<ImageDetections>): MapScore {
        val classes = images.flatMap { image -> image.truths.map { it.classId } }.distinct()
        require(classes.isNotEmpty()) { "Tập ảnh không có nhãn nào" }
        val perThreshold = IOU_THRESHOLDS.map { iou -> classes.map { averagePrecision(images, it, iou) }.average() }
        return MapScore(perThreshold.first(), perThreshold.average())
    }

    fun averagePrecision(images: List<ImageDetections>, classId: Int, iouThreshold: Float): Double {
        val positives = images.sumOf { image -> image.truths.count { it.classId == classId } }
        require(positives > 0) { "Lớp $classId không có nhãn" }

        // Trong mỗi ảnh, box điểm cao được chọn nhãn trước và mỗi nhãn chỉ khớp với một box.
        val hits = images.flatMap { image ->
            val free = image.truths.filterTo(ArrayList()) { it.classId == classId }
            image.found.filter { it.classId == classId }.sortedByDescending { it.score }.map { detection ->
                val best = free.maxByOrNull { YoloDecoder.iou(detection, it) }
                val hit = best != null && YoloDecoder.iou(detection, best) >= iouThreshold
                if (hit) free.remove(best)
                detection.score to hit
            }
        }.sortedByDescending { it.first }

        var truePositives = 0
        val recallCount = IntArray(hits.size)
        val precision = DoubleArray(hits.size) { i ->
            if (hits[i].second) truePositives++
            recallCount[i] = truePositives
            truePositives.toDouble() / (i + 1)
        }
        for (i in precision.size - 2 downTo 0) precision[i] = maxOf(precision[i], precision[i + 1])

        var total = 0.0
        var i = 0
        for (step in 0..RECALL_STEPS) {
            // So bằng số nguyên để recall đúng bằng mức cần xét không bị lệch do làm tròn.
            while (i < hits.size && recallCount[i] * RECALL_STEPS < step * positives) i++
            if (i == hits.size) break
            total += precision[i]
        }
        return total / (RECALL_STEPS + 1)
    }
}
