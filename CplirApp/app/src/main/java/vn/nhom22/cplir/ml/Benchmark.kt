package vn.nhom22.cplir.ml

import kotlin.math.sqrt

enum class BenchmarkModel(val asset: String) {
    CPLIR("cplir_256_fp32.tflite"),
    DETECT(YoloTask.DETECT.asset),
    SEGMENT(YoloTask.SEGMENT.asset),
}

/** Thống kê thời gian chạy, đơn vị ms. */
class Timing(samplesMs: List<Double>) {
    val runs = samplesMs.size
    val mean = samplesMs.average()
    val min = samplesMs.min()
    val max = samplesMs.max()
    val deviation = sqrt(samplesMs.sumOf { (it - mean) * (it - mean) } / runs)
}

/** Kết quả đo một mô hình ở một chế độ. [timing] là null khi không chạy được, lý do nằm ở [failure]. */
class BenchmarkResult(
    val model: BenchmarkModel,
    val gpuRequested: Boolean,
    val cpuThreads: Int,
    val accelerator: Accelerator,
    val placement: Placement?,
    val timing: Timing?,
    val failure: String?,
) {
    companion object {
        /** Theo yêu cầu đề bài: chạy khởi động 5 lần, sau đó đo 50 lần rồi lấy trung bình. */
        const val WARM_UP_RUNS = 5
        const val MEASURED_RUNS = 50
    }
}
