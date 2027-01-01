package vn.nhom22.cplir.ml

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/** Một vật thể, toạ độ tính theo pixel của ảnh đầu vào mô hình (640×640, đã letterbox). */
class Detection(
    val classId: Int,
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val maskCoefficients: FloatArray? = null,
) {
    val label: String get() = CocoLabels.NAMES[classId]
}

/** Giải mã đầu ra YOLOv8. Không phụ thuộc Android nên kiểm thử được bằng JUnit thường. */
object YoloDecoder {
    private const val NUM_CLASSES = 80
    private const val BOX_VALUES = 4

    /**
     * @param shape `[1, 84|116, N]` hoặc `[1, N, 84|116]`; 116 = 4 box + 80 lớp + 32 hệ số mask.
     * Toạ độ box có thể là pixel hoặc đã chuẩn hoá về 0..1 tuỳ công cụ export, hàm tự nhận biết.
     */
    fun decode(
        output: FloatArray,
        shape: IntArray,
        inputSize: Int,
        confThreshold: Float = 0.25f,
        iouThreshold: Float = 0.45f,
        maxDetections: Int = 100,
    ): List<Detection> {
        require(shape.size == 3) { "Shape YOLO không hợp lệ: ${shape.contentToString()}" }
        val channelsFirst = shape[1] < shape[2]
        val channels = if (channelsFirst) shape[1] else shape[2]
        val anchors = if (channelsFirst) shape[2] else shape[1]
        val numMasks = channels - BOX_VALUES - NUM_CLASSES
        require(numMasks >= 0) { "Số kênh YOLO không hợp lệ: $channels" }

        fun at(channel: Int, anchor: Int): Float =
            if (channelsFirst) output[channel * anchors + anchor] else output[anchor * channels + channel]

        var maxCoordinate = 0f
        for (c in 0 until BOX_VALUES) for (a in 0 until anchors) maxCoordinate = max(maxCoordinate, at(c, a))
        val boxScale = if (maxCoordinate <= 2f) inputSize.toFloat() else 1f

        val candidates = ArrayList<Detection>()
        for (a in 0 until anchors) {
            var bestClass = 0
            var bestScore = 0f
            for (c in 0 until NUM_CLASSES) {
                val score = at(BOX_VALUES + c, a)
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestScore < confThreshold) continue

            val cx = at(0, a) * boxScale
            val cy = at(1, a) * boxScale
            val halfW = at(2, a) * boxScale / 2f
            val halfH = at(3, a) * boxScale / 2f
            val limit = inputSize.toFloat()
            candidates += Detection(
                classId = bestClass,
                score = bestScore,
                x1 = (cx - halfW).coerceIn(0f, limit),
                y1 = (cy - halfH).coerceIn(0f, limit),
                x2 = (cx + halfW).coerceIn(0f, limit),
                y2 = (cy + halfH).coerceIn(0f, limit),
                maskCoefficients = if (numMasks == 0) null
                else FloatArray(numMasks) { at(BOX_VALUES + NUM_CLASSES + it, a) },
            )
        }
        return nonMaxSuppression(candidates, iouThreshold, maxDetections)
    }

    /** NMS theo từng lớp: hai vật thể khác lớp không loại nhau. */
    fun nonMaxSuppression(
        candidates: List<Detection>,
        iouThreshold: Float,
        maxDetections: Int,
    ): List<Detection> {
        val kept = ArrayList<Detection>()
        for (candidate in candidates.sortedByDescending { it.score }) {
            if (kept.size >= maxDetections) break
            if (kept.none { it.classId == candidate.classId && iou(it, candidate) > iouThreshold }) {
                kept += candidate
            }
        }
        return kept
    }

    fun iou(a: Detection, b: Detection): Float {
        val w = min(a.x2, b.x2) - max(a.x1, b.x1)
        val h = min(a.y2, b.y2) - max(a.y1, b.y1)
        if (w <= 0f || h <= 0f) return 0f
        val intersection = w * h
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    /**
     * Mask nhị phân ở độ phân giải prototype, chỉ giữ phần nằm trong box.
     * @param shape `[1, H, W, 32]` hoặc `[1, 32, H, W]`.
     */
    fun decodeMask(
        detection: Detection,
        prototypes: FloatArray,
        shape: IntArray,
        inputSize: Int,
    ): BooleanArray {
        val coefficients = requireNotNull(detection.maskCoefficients) { "Mô hình không có mask" }
        require(shape.size == 4) { "Shape prototype không hợp lệ: ${shape.contentToString()}" }
        val channelsLast = shape[3] == coefficients.size
        val height = if (channelsLast) shape[1] else shape[2]
        val width = if (channelsLast) shape[2] else shape[3]
        val area = width * height

        val mask = BooleanArray(area)
        val scaleX = width.toFloat() / inputSize
        val scaleY = height.toFloat() / inputSize
        // Giống ultralytics: giữ pixel p khi cạnh đầu <= p < cạnh cuối của box.
        val xStart = ceil(detection.x1 * scaleX).toInt().coerceIn(0, width)
        val xEnd = ceil(detection.x2 * scaleX).toInt().coerceIn(0, width)
        val yStart = ceil(detection.y1 * scaleY).toInt().coerceIn(0, height)
        val yEnd = ceil(detection.y2 * scaleY).toInt().coerceIn(0, height)
        for (y in yStart until yEnd) {
            for (x in xStart until xEnd) {
                val pixel = y * width + x
                var logit = 0f
                for (m in coefficients.indices) {
                    val value = if (channelsLast) prototypes[pixel * coefficients.size + m]
                    else prototypes[m * area + pixel]
                    logit += coefficients[m] * value
                }
                mask[pixel] = logit > 0f // tương đương sigmoid(logit) > 0.5
            }
        }
        return mask
    }
}

object CocoLabels {
    val NAMES = listOf(
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    )
}
