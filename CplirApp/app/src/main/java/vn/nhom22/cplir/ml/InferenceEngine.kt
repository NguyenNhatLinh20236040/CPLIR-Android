package vn.nhom22.cplir.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.core.graphics.scale
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

class RestoreResult(
    /** Ảnh gốc sau khi đi qua 256×256, dùng làm vế "trước" để so sánh công bằng. */
    val before: Bitmap,
    val after: Bitmap,
    val modelSize: Int,
    val inferenceMs: Long,
    val accelerator: Accelerator,
)

class YoloResult(
    val annotated: Bitmap,
    val detections: List<Detection>,
    /** Tỉ lệ diện tích ảnh được mask phủ, null khi chạy Detection. */
    val maskCoverage: Float?,
    val modelSize: Int,
    val inferenceMs: Long,
    val accelerator: Accelerator,
)

enum class YoloTask(val asset: String) {
    DETECT("yolov8n_fp32.tflite"),
    SEGMENT("yolov8n_seg_fp32.tflite"),
}

/**
 * Chạy mọi mô hình trên một luồng riêng và chỉ giữ một mô hình trong RAM tại một thời điểm,
 * vì riêng CPLIR đã cần hàng trăm MB cho tensor trung gian.
 */
class InferenceEngine(context: Context) : Closeable {
    private val appContext = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor { Thread(it, "tflite") }
    private val dispatcher = executor.asCoroutineDispatcher()

    private var loadedAsset: String? = null
    private var loadedConfig: RunConfig? = null
    private var model: TfliteModel? = null

    /** Mô hình đã lỗi trên GPU trong phiên này thì chạy thẳng CPU ở các lần sau. */
    private val gpuRejected = HashSet<String>()

    suspend fun restore(source: Bitmap, config: RunConfig): RestoreResult = withContext(dispatcher) {
        val size = modelFor(CPLIR_ASSET, config).inputSize
        val input = source.scale(size, size)
        val (output, accelerator) = runWithFallback(CPLIR_ASSET, config) { ImageOps.writeRgb(input, it) }
        val restored = ImageOps.rgbToBitmap(output.tensors[0], size)

        val ratio = DISPLAY_SIZE.toFloat() / max(source.width, source.height)
        val width = (source.width * ratio).roundToInt().coerceAtLeast(1)
        val height = (source.height * ratio).roundToInt().coerceAtLeast(1)
        RestoreResult(
            before = input.scale(width, height),
            after = restored.scale(width, height),
            modelSize = size,
            inferenceMs = output.inferenceMs,
            accelerator = accelerator,
        )
    }

    suspend fun analyze(source: Bitmap, task: YoloTask, config: RunConfig): YoloResult = withContext(dispatcher) {
        val size = modelFor(task.asset, config).inputSize
        val (input, letterbox) = ImageOps.letterbox(source, size)
        val (output, accelerator) = runWithFallback(task.asset, config) { ImageOps.writeRgb(input, it) }

        val shapes = checkNotNull(model).outputShapes
        val boxIndex = shapes.indexOfFirst { it.size == 3 }
        val protoIndex = shapes.indexOfFirst { it.size == 4 }
        val detections = YoloDecoder.decode(output.tensors[boxIndex], shapes[boxIndex], size)
        val masks = if (protoIndex < 0) null else detections.map {
            YoloDecoder.decodeMask(it, output.tensors[protoIndex], shapes[protoIndex], size)
        }
        val rendered = DetectionRenderer.render(source, detections, masks, letterbox, size)
        YoloResult(rendered.bitmap, detections, rendered.maskCoverage, size, output.inferenceMs, accelerator)
    }

    private fun modelFor(asset: String, config: RunConfig): TfliteModel {
        val effective = if (asset in gpuRejected) config.copy(useGpu = false) else config
        model?.let { if (loadedAsset == asset && loadedConfig == effective) return it }
        release()
        return TfliteModel.load(appContext, asset, effective).also {
            model = it
            loadedAsset = asset
            loadedConfig = effective
        }
    }

    private fun runWithFallback(
        asset: String,
        config: RunConfig,
        fillInput: (ByteBuffer) -> Unit,
    ): Pair<TfliteModel.Output, Accelerator> {
        val current = modelFor(asset, config)
        if (current.accelerator == Accelerator.GPU) {
            try {
                val output = current.run(fillInput)
                if (output.tensors.all { tensor -> tensor.all(Float::isFinite) }) {
                    logLatency(asset, output, Accelerator.GPU, config)
                    return output to Accelerator.GPU
                }
                Log.w(TAG, "$asset cho kết quả NaN/Inf trên GPU, chạy lại bằng CPU")
            } catch (e: IllegalArgumentException) {
                Log.w(TAG, "$asset lỗi khi chạy GPU, chạy lại bằng CPU", e)
            } catch (e: IllegalStateException) {
                Log.w(TAG, "$asset lỗi khi chạy GPU, chạy lại bằng CPU", e)
            }
            gpuRejected += asset
        }
        val cpu = modelFor(asset, config)
        val output = cpu.run(fillInput)
        logLatency(asset, output, cpu.accelerator, config)
        return output to cpu.accelerator
    }

    /** Lấy số liệu cho báo cáo bằng: adb logcat -s InferenceEngine */
    private fun logLatency(asset: String, output: TfliteModel.Output, accelerator: Accelerator, config: RunConfig) {
        Log.i(TAG, "$asset: ${output.inferenceMs} ms, $accelerator, ${config.cpuThreads} luồng CPU")
    }

    private fun release() {
        model?.close()
        model = null
        loadedAsset = null
        loadedConfig = null
    }

    /** Đóng Interpreter trên đúng luồng của nó, sau khi lần suy luận đang chạy kết thúc. */
    override fun close() {
        executor.execute(::release)
        executor.shutdown()
    }

    private companion object {
        const val TAG = "InferenceEngine"
        const val CPLIR_ASSET = "cplir_256_fp32.tflite"
        const val DISPLAY_SIZE = 960
    }
}
