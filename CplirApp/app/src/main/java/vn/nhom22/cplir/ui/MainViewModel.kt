package vn.nhom22.cplir.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.util.Log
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

class UiError(@param:StringRes val message: Int, val detail: String? = null)

data class UiState(
    val samples: List<Sample> = emptyList(),
    val original: Bitmap? = null,
    val originalIsSynthetic: Boolean = false,
    val restored: RestoreResult? = null,
    val task: YoloTask? = null,
    /** Kết quả trên [original] khi chưa khôi phục, hoặc trên vế "trước" của [restored]. */
    val yoloBefore: YoloResult? = null,
    val yoloAfter: YoloResult? = null,
    val config: RunConfig = RunConfig(useGpu = false, cpuThreads = 4),
    @param:StringRes val busy: Int? = null,
    val error: UiError? = null,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val engine = InferenceEngine(application)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var job: Job? = null

    init {
        viewModelScope.launch {
            val samples = withContext(Dispatchers.IO) {
                val assets = application.assets
                assets.list(SAMPLE_DIR).orEmpty().filter { it.endsWith(".jpg") }.sorted().map { name ->
                    val path = "$SAMPLE_DIR/$name"
                    Sample(path, decode(ImageDecoder.createSource(assets, path), THUMBNAIL_SIDE))
                }
            }
            _state.update { it.copy(samples = samples) }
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
            val bitmap = withContext(Dispatchers.IO) { decode(source, MAX_SIDE) }
            _state.update {
                it.copy(
                    original = bitmap, originalIsSynthetic = isSynthetic,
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
            val result = engine.restore(original, _state.value.config)
            _state.update { it.copy(restored = result, yoloBefore = null, yoloAfter = null) }
            analyzeCurrent()
        }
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
        val first = current.restored?.before ?: current.original ?: return
        _state.update { it.copy(busy = R.string.running_yolo) }
        val before = engine.analyze(first, task, current.config)
        val after = current.restored?.let { engine.analyze(it.after, task, current.config) }
        _state.update { it.copy(yoloBefore = before, yoloAfter = after) }
    }

    fun setUseGpu(enabled: Boolean) = _state.update { it.copy(config = it.config.copy(useGpu = enabled)) }

    fun setThreads(threads: Int) = _state.update { it.copy(config = it.config.copy(cpuThreads = threads)) }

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
                _state.update { it.copy(busy = null) }
            }
        }
    }

    override fun onCleared() = engine.close()

    /** Thu nhỏ ngay khi giải mã để ảnh camera 12–50 MP không bao giờ nằm trọn trong RAM. */
    private fun decode(source: ImageDecoder.Source, maxSide: Int): Bitmap =
        ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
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

    private companion object {
        const val TAG = "MainViewModel"
        const val SAMPLE_DIR = "samples"
        const val MAX_SIDE = 1280
        const val THUMBNAIL_SIDE = 240
    }
}
