package vn.nhom22.cplir.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.util.Log
import android.util.Size
import androidx.annotation.StringRes
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import vn.nhom22.cplir.R
import vn.nhom22.cplir.ml.BenchmarkModel
import vn.nhom22.cplir.ml.BenchmarkResult
import vn.nhom22.cplir.ml.EvalImage
import vn.nhom22.cplir.ml.EvalReport
import vn.nhom22.cplir.ml.EvalSet
import vn.nhom22.cplir.ml.ImageDetections
import vn.nhom22.cplir.ml.InferenceEngine
import vn.nhom22.cplir.ml.RestoreResult
import vn.nhom22.cplir.ml.RunConfig
import vn.nhom22.cplir.ml.YoloResult
import vn.nhom22.cplir.ml.YoloTask
import java.io.IOException
import kotlin.math.max

/** Quy ước tên file mẫu: `<fog|rain|snow>_<mô tả>.jpg`; mô tả chứa "synthetic" nghĩa là ảnh nhiễu tổng hợp. */
class Sample(val asset: String, val thumbnail: Bitmap) {
    private val name = asset.substringAfterLast('/').substringBeforeLast('.')

    @get:StringRes
    val weather: Int
        get() = when (name.substringBefore('_')) {
            "fog" -> R.string.sample_fog
            "rain" -> R.string.sample_rain
            "snow" -> R.string.sample_snow
            else -> R.string.sample_other
        }
    val isSynthetic: Boolean get() = "synthetic" in name
}

class Progress(val done: Int, val total: Int)

class UiError(@param:StringRes val message: Int, val detail: String? = null)

data class UiState(
    val samples: List<Sample> = emptyList(),
    val original: Bitmap? = null,
    val originalIsSynthetic: Boolean = false,
    /** Kích cỡ trong file khi ảnh quá lớn và đã bị thu nhỏ lúc mở, null nếu giữ nguyên. */
    val shrunkFrom: Size? = null,
    val restored: RestoreResult? = null,
    val task: YoloTask? = null,
    /** Kết quả trên [original]. */
    val yoloBefore: YoloResult? = null,
    val yoloAfter: YoloResult? = null,
    val config: RunConfig = RunConfig(useGpu = false, cpuThreads = 4),
    /** Cho các mảnh chồng lên nhau để không lộ đường nối, đổi lại phải chạy nhiều mảnh hơn. */
    val smoothTiles: Boolean = false,
    val benchmarks: List<BenchmarkResult> = emptyList(),
    val evalSet: List<EvalImage> = emptyList(),
    /** Kết quả mAP mới nhất của mỗi mô hình YOLO. */
    val evaluations: Map<YoloTask, EvalReport> = emptyMap(),
    @param:StringRes val busy: Int? = null,
    val progress: Progress? = null,
    val error: UiError? = null,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val engine = InferenceEngine(application)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var job: Job? = null

    /** Ảnh đã khôi phục của bộ đánh giá, giữ lại để đổi mô hình YOLO hoặc chạy tiếp sau khi dừng mà không làm lại. */
    private val evalRestored = HashMap<String, Bitmap>()
    private var evalOverlap = 0

    init {
        viewModelScope.launch {
            val samples = withContext(Dispatchers.IO) {
                val assets = application.assets
                assets.list(SAMPLE_DIR).orEmpty().filter { it.endsWith(".jpg") }.sorted().map { name ->
                    val path = "$SAMPLE_DIR/$name"
                    Sample(path, decode(ImageDecoder.createSource(assets, path), THUMBNAIL_SIDE).first)
                }
            }
            _state.update { it.copy(samples = samples) }
            val evalSet = withContext(Dispatchers.IO) { EvalSet.load(application.assets) }
            _state.update { it.copy(evalSet = evalSet) }
        }
    }

    fun openUri(uri: Uri) = open(ImageDecoder.createSource(getApplication<Application>().contentResolver, uri))

    fun openSample(sample: Sample) = open(
        ImageDecoder.createSource(getApplication<Application>().assets, sample.asset),
        isSynthetic = sample.isSynthetic,
    )

    private fun open(source: ImageDecoder.Source, isSynthetic: Boolean = false) = launchTask(R.string.running_load) {
        if (loadOriginal(source, isSynthetic)) analyzeCurrent()
    }

    private suspend fun loadOriginal(source: ImageDecoder.Source, isSynthetic: Boolean): Boolean {
        try {
            val (bitmap, fileSize) = withContext(Dispatchers.IO) { decode(source, MAX_SIDE) }
            _state.update {
                it.copy(
                    original = bitmap, originalIsSynthetic = isSynthetic,
                    shrunkFrom = fileSize.takeIf { size -> size.width > bitmap.width },
                    restored = null, yoloBefore = null, yoloAfter = null,
                )
            }
            return true
        } catch (e: IOException) {
            Log.w(TAG, "Không giải mã được ảnh", e)
            _state.update { it.copy(error = UiError(R.string.error_image)) }
        } catch (e: SecurityException) {
            Log.w(TAG, "Mất quyền đọc ảnh", e)
            _state.update { it.copy(error = UiError(R.string.error_image)) }
        }
        return false
    }

    fun restore() {
        val original = _state.value.original ?: return
        launchTask(R.string.running_restore) {
            val overlap = if (_state.value.smoothTiles) SMOOTH_OVERLAP else 0
            val result = engine.restore(original, _state.value.config, overlap, ::showProgress)
            _state.update { it.copy(restored = result, yoloAfter = null) }
            analyzeCurrent()
        }
    }

    fun benchmark(model: BenchmarkModel) = launchTask(R.string.running_benchmark) {
        val results = engine.benchmark(model, _state.value.config.cpuThreads, onProgress = ::showProgress)
        _state.update { it.copy(benchmarks = it.benchmarks.filter { old -> old.model != model } + results) }
    }

    /** Khôi phục cả bộ ảnh có nhãn rồi chạy YOLO trên ảnh trước và sau để so mAP. */
    fun evaluate(task: YoloTask) = launchTask(R.string.running_eval_restore) {
        val current = _state.value
        val images = current.evalSet
        val overlap = if (current.smoothTiles) SMOOTH_OVERLAP else 0
        if (overlap != evalOverlap) evalRestored.clear()
        evalOverlap = overlap
        val assets = getApplication<Application>().assets
        suspend fun read(image: EvalImage) = withContext(Dispatchers.IO) {
            decode(ImageDecoder.createSource(assets, image.asset), MAX_SIDE).first
        }

        images.forEachIndexed { index, image ->
            showProgress(index, images.size)
            if (image.name !in evalRestored) {
                evalRestored[image.name] = engine.restore(read(image), current.config, overlap).image
            }
        }
        _state.update { it.copy(busy = R.string.running_eval_yolo) }
        val before = ArrayList<ImageDetections>()
        val after = ArrayList<ImageDetections>()
        images.forEachIndexed { index, image ->
            showProgress(index, images.size)
            before += ImageDetections(image.truths, engine.detect(read(image), task, current.config))
            after += ImageDetections(image.truths, engine.detect(evalRestored.getValue(image.name), task, current.config))
        }
        val report = withContext(Dispatchers.Default) { EvalReport.of(images, before, after, overlap > 0) }
        Log.i(TAG, "MAP $task overlap=$overlap\n$report")
        _state.update { it.copy(evaluations = it.evaluations + (task to report)) }
    }

    fun selectTask(task: YoloTask?) {
        _state.update { it.copy(task = task, yoloBefore = null, yoloAfter = null) }
        if (task != null && _state.value.original != null) {
            launchTask(R.string.running_yolo) { analyzeCurrent() }
        }
    }

    /** Chạy YOLO trên cả hai ảnh nếu đã khôi phục, nếu chưa thì chỉ trên ảnh gốc. */
    private suspend fun analyzeCurrent() {
        val current = _state.value
        val task = current.task ?: return
        val original = current.original ?: return
        _state.update { it.copy(busy = R.string.running_yolo, progress = null) }
        val before = engine.analyze(original, task, current.config)
        val after = current.restored?.let { engine.analyze(it.image, task, current.config) }
        _state.update { it.copy(yoloBefore = before, yoloAfter = after) }
    }

    fun setUseGpu(enabled: Boolean) = _state.update { it.copy(config = it.config.copy(useGpu = enabled)) }

    fun setThreads(threads: Int) = _state.update { it.copy(config = it.config.copy(cpuThreads = threads)) }

    fun setSmoothTiles(enabled: Boolean) = _state.update { it.copy(smoothTiles = enabled) }

    /** Dừng tác vụ đang chạy; kết quả cũ trên màn hình được giữ nguyên. */
    fun cancel() {
        job?.cancel()
    }

    private fun showProgress(done: Int, total: Int) = _state.update { it.copy(progress = Progress(done, total)) }

    fun reportNoCamera() = _state.update { it.copy(error = UiError(R.string.error_camera)) }

    fun dismissError() = _state.update { it.copy(error = null) }

    /** UI khoá nút khi [UiState.busy] khác null; kiểm tra thêm ở đây để không bao giờ chạy chồng. */
    private fun launchTask(@StringRes label: Int, block: suspend () -> Unit) {
        if (job?.isActive == true) return
        _state.update { it.copy(busy = label, error = null) }
        job = viewModelScope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Tác vụ thất bại", e)
                _state.update { it.copy(error = UiError(R.string.error_model, e.message ?: e.javaClass.simpleName)) }
            } finally {
                _state.update { it.copy(busy = null, progress = null) }
            }
        }
    }

    override fun onCleared() = engine.close()

    /** Thu nhỏ ngay khi giải mã để ảnh camera 12–50 MP không bao giờ nằm trọn trong RAM. */
    private fun decode(source: ImageDecoder.Source, maxSide: Int): Pair<Bitmap, Size> {
        var fileSize = Size(0, 0)
        val bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            fileSize = info.size
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val longest = max(info.size.width, info.size.height)
            if (longest > maxSide) {
                val ratio = maxSide.toFloat() / longest
                decoder.setTargetSize(
                    (info.size.width * ratio).toInt().coerceAtLeast(1),
                    (info.size.height * ratio).toInt().coerceAtLeast(1),
                )
            }
        }
        return bitmap to fileSize
    }

    private companion object {
        const val TAG = "MainViewModel"
        const val SAMPLE_DIR = "samples"
        const val MAX_SIDE = 1280
        const val THUMBNAIL_SIDE = 240
        const val SMOOTH_OVERLAP = 32
    }
}
