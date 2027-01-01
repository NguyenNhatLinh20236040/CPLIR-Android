package vn.nhom22.cplir.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.random.Random

class RestoreResult(
    /** Ảnh đã khôi phục, cùng kích cỡ với ảnh đưa vào. */
    val image: Bitmap,
    val tileSize: Int,
    val tileCount: Int,
    /** Tổng thời gian suy luận của mọi mảnh. */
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

    /**
     * Chia ảnh thành các mảnh 256×256, khôi phục từng mảnh rồi ghép lại đúng kích cỡ ban đầu.
     * Huỷ coroutine thì dừng sau mảnh đang chạy.
     * @param overlap số pixel tối thiểu hai mảnh kề nhau chồng lên nhau; 0 là ghép thẳng.
     */
    suspend fun restore(
        source: Bitmap,
        config: RunConfig,
        overlap: Int = 0,
        onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    ): RestoreResult = withContext(dispatcher) {
        val size = modelFor(CPLIR_ASSET, config).inputSize
        val plan = TilePlan(source.width, source.height, size, overlap)
        val blender = TileBlender(plan)
        val pixels = ImageOps.pixelsOf(source)
        var done = 0
        var totalMs = 0L
        var accelerator = Accelerator.CPU
        onProgress(0, plan.count)
        for (row in plan.ys.indices) for (column in plan.xs.indices) {
            ensureActive()
            val tile = ImageOps.tilePixels(pixels, plan.width, plan.height, plan.xs[column], plan.ys[row], size)
            val (output, used) = runWithFallback(CPLIR_ASSET, config) { ImageOps.writeRgb(tile, it) }
            blender.add(column, row, output.tensors[0])
            totalMs += output.inferenceMs
            accelerator = used
            onProgress(++done, plan.count)
        }
        RestoreResult(
            image = Bitmap.createBitmap(blender.toPixels(), plan.width, plan.height, Bitmap.Config.ARGB_8888),
            tileSize = size,
            tileCount = plan.count,
            inferenceMs = totalMs,
            accelerator = accelerator,
        )
    }

    suspend fun analyze(source: Bitmap, task: YoloTask, config: RunConfig): YoloResult = withContext(dispatcher) {
        val size = modelFor(task.asset, config).inputSize
        val (input, letterbox) = ImageOps.letterbox(source, size)
        val pixels = ImageOps.pixelsOf(input)
        val (output, accelerator) = runWithFallback(task.asset, config) { ImageOps.writeRgb(pixels, it) }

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

    /**
     * Mọi vật thể tìm được, kể cả điểm rất thấp, toạ độ theo pixel của [source]; dùng để tính mAP.
     * Ngưỡng điểm và ngưỡng NMS giống lệnh đánh giá của ultralytics.
     */
    suspend fun detect(source: Bitmap, task: YoloTask, config: RunConfig): List<Detection> = withContext(dispatcher) {
        val size = modelFor(task.asset, config).inputSize
        val (input, letterbox) = ImageOps.letterbox(source, size)
        val pixels = ImageOps.pixelsOf(input)
        val (output, _) = runWithFallback(task.asset, config) { ImageOps.writeRgb(pixels, it) }
        val shapes = checkNotNull(model).outputShapes
        val boxIndex = shapes.indexOfFirst { it.size == 3 }
        YoloDecoder.decode(output.tensors[boxIndex], shapes[boxIndex], size, confThreshold = 0.001f, iouThreshold = 0.7f)
            .map(letterbox::toSource)
    }

    /**
     * Đo ở chế độ GPU (toàn phần hoặc một phần, tuỳ GPU nhận được bao nhiêu phép tính) rồi ở chế độ CPU.
     * Mỗi chế độ chạy khởi động trước, chỉ các lần sau đó mới được tính vào kết quả.
     */
    suspend fun benchmark(
        target: BenchmarkModel,
        cpuThreads: Int,
        warmUp: Int = BenchmarkResult.WARM_UP_RUNS,
        runs: Int = BenchmarkResult.MEASURED_RUNS,
        onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    ): List<BenchmarkResult> = withContext(dispatcher) {
        val perMode = warmUp + runs
        listOf(true, false).mapIndexed { index, gpu ->
            val config = RunConfig(gpu, cpuThreads)
            onProgress(index * perMode, 2 * perMode)
            try {
                val current = load(target.asset, config)
                val random = Random(0)
                val image = IntArray(current.inputSize * current.inputSize) { random.nextInt() }
                val samples = ArrayList<Double>(runs)
                repeat(perMode) { i ->
                    ensureActive()
                    val output = current.run { ImageOps.writeRgb(image, it) }
                    if (gpu && i == 0 && !output.isFinite) throw GpuUnavailableException(NOT_FINITE)
                    if (i >= warmUp) samples += output.nanos / 1e6
                    onProgress(index * perMode + i + 1, 2 * perMode)
                }
                BenchmarkResult(
                    target, gpu, cpuThreads, current.accelerator, current.placement, Timing(samples), failure = null,
                )
            } catch (e: GpuUnavailableException) {
                gpuFailed(target.asset, e, target, cpuThreads)
            } catch (e: IllegalArgumentException) {
                if (!gpu) throw e
                gpuFailed(target.asset, e, target, cpuThreads)
            } catch (e: IllegalStateException) {
                if (!gpu || e is CancellationException) throw e
                gpuFailed(target.asset, e, target, cpuThreads)
            }.also(::logBenchmark)
        }
    }

    private fun gpuFailed(asset: String, e: Exception, target: BenchmarkModel, cpuThreads: Int): BenchmarkResult {
        rejectGpu(asset, e)
        return BenchmarkResult(
            target, true, cpuThreads, Accelerator.CPU, null, timing = null,
            failure = e.message?.lineSequence()?.first() ?: e.javaClass.simpleName,
        )
    }

    private fun logBenchmark(result: BenchmarkResult) {
        val timing = result.timing
        val ops = result.placement?.let { ", GPU nhận ${it.gpuOps}/${it.totalOps} phép tính" }.orEmpty()
        val text = if (timing == null) "không chạy được: ${result.failure}"
        else "TB %.1f ms, min %.1f, max %.1f, lệch chuẩn %.1f, %d lần".format(
            Locale.ROOT, timing.mean, timing.min, timing.max, timing.deviation, timing.runs,
        )
        Log.i(TAG, "BENCH ${result.model} gpu=${result.gpuRequested} ${result.accelerator}$ops: $text")
    }

    private fun rejectGpu(asset: String, e: Exception) {
        // Log cả lỗi gốc: nó liệt kê phép tính nào GPU không nhận và GPU hỏng ở bước nào.
        Log.w(TAG, "$asset không dùng được GPU, chuyển về CPU: ${e.message}\n${e.cause?.message.orEmpty()}")
        gpuRejected += asset
    }

    /** Nạp đúng cấu hình yêu cầu, không tự lùi về CPU. */
    private fun load(asset: String, config: RunConfig): TfliteModel {
        model?.let { if (loadedAsset == asset && loadedConfig == config) return it }
        release()
        val loaded = if (config.useGpu) TfliteModel.loadGpu(appContext, asset, config.cpuThreads)
        else TfliteModel.loadCpu(appContext, asset, config.cpuThreads)
        model = loaded
        loadedAsset = asset
        loadedConfig = config
        return loaded
    }

    private fun modelFor(asset: String, config: RunConfig): TfliteModel {
        if (config.useGpu && asset !in gpuRejected) {
            try {
                return load(asset, config)
            } catch (e: GpuUnavailableException) {
                rejectGpu(asset, e)
            }
        }
        return load(asset, config.copy(useGpu = false))
    }

    private fun runWithFallback(
        asset: String,
        config: RunConfig,
        fillInput: (ByteBuffer) -> Unit,
    ): Pair<TfliteModel.Output, Accelerator> {
        val current = modelFor(asset, config)
        if (current.accelerator != Accelerator.CPU) {
            try {
                val output = current.run(fillInput)
                if (output.isFinite) {
                    logLatency(asset, output, current.accelerator, config)
                    return output to current.accelerator
                }
                rejectGpu(asset, GpuUnavailableException(NOT_FINITE))
            } catch (e: IllegalArgumentException) {
                rejectGpu(asset, e)
            } catch (e: IllegalStateException) {
                rejectGpu(asset, e)
            }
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
        val CPLIR_ASSET = BenchmarkModel.CPLIR.asset
        const val NOT_FINITE = "GPU cho kết quả NaN/Inf"
    }
}
