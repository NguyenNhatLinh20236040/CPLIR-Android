package vn.nhom22.cplir.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.net.Uri
import androidx.annotation.StringRes
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import vn.nhom22.cplir.R
import vn.nhom22.cplir.ml.Accelerator
import vn.nhom22.cplir.ml.YoloResult
import vn.nhom22.cplir.ml.YoloTask
import java.io.File
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(viewModel: MainViewModel = viewModel()) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    val idle = state.busy == null

    val errorText = state.error?.let { error ->
        error.detail?.let { stringResource(error.message, it) } ?: stringResource(error.message)
    }
    LaunchedEffect(state.error) {
        if (errorText != null) {
            snackbar.showSnackbar(errorText)
            viewModel.dismissError()
        }
    }

    // Đo tốc độ hoặc khôi phục ảnh lớn có thể mất nhiều phút; màn hình tắt sẽ làm CPU/GPU chạy chậm lại.
    val view = LocalView.current
    DisposableEffect(idle) {
        view.keepScreenOn = !idle
        onDispose { view.keepScreenOn = false }
    }
    var tab by rememberSaveable { mutableStateOf(Screen.RESTORE) }

    Scaffold(
        topBar = {
            Column {
                TopAppBar(title = { Text(stringResource(R.string.app_name)) })
                PrimaryTabRow(tab.ordinal) {
                    for (entry in Screen.entries) {
                        Tab(tab == entry, { tab = entry }, text = { Text(stringResource(entry.title)) })
                    }
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(
            Modifier
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            state.busy?.let {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    BusyIndicator(stringResource(it), state.progress, viewModel::cancel)
                }
            }
            when (tab) {
                Screen.RESTORE -> RestoreTab(state, idle, viewModel)
                Screen.BENCHMARK -> BenchmarkTab(state, viewModel)
                Screen.EVALUATION -> EvaluationTab(state, viewModel)
            }
        }
    }
}

private enum class Screen(@param:StringRes val title: Int) {
    RESTORE(R.string.tab_restore),
    BENCHMARK(R.string.tab_benchmark),
    EVALUATION(R.string.tab_evaluation),
}

@Composable
private fun RestoreTab(state: UiState, idle: Boolean, viewModel: MainViewModel) {
    SourceButtons(idle, viewModel)
    SampleRow(state.samples, idle, viewModel::openSample)
    ImageArea(state)
    state.shrunkFrom?.let { from ->
        val original = checkNotNull(state.original)
        Text(
            stringResource(R.string.shrunk_note, from.width, from.height, original.width, original.height),
            style = MaterialTheme.typography.bodySmall,
        )
    }
    if (state.originalIsSynthetic) {
        Text(stringResource(R.string.synthetic_note), style = MaterialTheme.typography.bodySmall)
    }
    Button(
        onClick = viewModel::restore,
        enabled = idle && state.original != null,
        modifier = Modifier.fillMaxWidth(),
    ) { Text(stringResource(R.string.restore)) }

    TaskSelector(state.task, idle, viewModel::selectTask)
    Metrics(state)
    DeviceOptions(state, idle, viewModel)
}

@Composable
private fun SourceButtons(enabled: Boolean, viewModel: MainViewModel) {
    val context = LocalContext.current
    // Giữ URI qua lần Activity bị huỷ khi ứng dụng camera chiếm RAM.
    var cameraUri by rememberSaveable { mutableStateOf<Uri?>(null) }
    val gallery = rememberLauncherForActivityResult(PickVisualMedia()) { uri -> uri?.let(viewModel::openUri) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
        if (saved) cameraUri?.let(viewModel::openUri)
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(
            onClick = { gallery.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) },
            enabled = enabled,
            modifier = Modifier.weight(1f),
        ) { Text(stringResource(R.string.pick_gallery)) }
        OutlinedButton(
            onClick = {
                val uri = newCameraUri(context)
                cameraUri = uri
                try {
                    camera.launch(uri)
                } catch (_: ActivityNotFoundException) {
                    viewModel.reportNoCamera()
                }
            },
            enabled = enabled,
            modifier = Modifier.weight(1f),
        ) { Text(stringResource(R.string.take_photo)) }
    }
}

private fun newCameraUri(context: Context): Uri {
    val directory = File(context.cacheDir, "camera").apply { mkdirs() }
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", File(directory, "capture.jpg"))
}

@Composable
private fun SampleRow(samples: List<Sample>, enabled: Boolean, onSelect: (Sample) -> Unit) {
    if (samples.isEmpty()) return
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(stringResource(R.string.samples), style = MaterialTheme.typography.titleSmall)
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(samples, key = { it.asset }) { sample ->
                Column(
                    Modifier
                        .width(88.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled) { onSelect(sample) },
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Image(
                        sample.thumbnail.asImageBitmap(),
                        contentDescription = null, // nhãn ngay bên dưới đã mô tả ảnh
                        modifier = Modifier
                            .size(88.dp)
                            .clip(RoundedCornerShape(8.dp)),
                        contentScale = ContentScale.Crop,
                    )
                    Text(stringResource(sample.weather), style = MaterialTheme.typography.labelMedium)
                    if (sample.isSynthetic) {
                        Text(stringResource(R.string.sample_synthetic), style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
        }
    }
}

@Composable
private fun ImageArea(state: UiState) {
    val restored = state.restored
    val original = state.original
    when {
        restored != null -> Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            CompareSlider(
                before = state.yoloBefore?.annotated ?: checkNotNull(original),
                after = state.yoloAfter?.annotated ?: restored.image,
            )
            Text(stringResource(R.string.drag_hint), style = MaterialTheme.typography.bodySmall)
        }
        original != null -> Image(
            (state.yoloBefore?.annotated ?: original).asImageBitmap(),
            contentDescription = stringResource(R.string.original),
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp)),
            contentScale = ContentScale.FillWidth,
        )
        else -> Text(stringResource(R.string.empty_hint), style = MaterialTheme.typography.bodyLarge)
    }
}

@Composable
private fun TaskSelector(selected: YoloTask?, enabled: Boolean, onSelect: (YoloTask?) -> Unit) {
    Column {
        Text(stringResource(R.string.task_title), style = MaterialTheme.typography.titleSmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (task in listOf(null, YoloTask.DETECT, YoloTask.SEGMENT)) {
                FilterChip(
                    selected = selected == task,
                    onClick = { onSelect(task) },
                    enabled = enabled,
                    label = { Text(taskName(task)) },
                )
            }
        }
    }
}

@Composable
internal fun taskName(task: YoloTask?) = stringResource(
    when (task) {
        null -> R.string.task_none
        YoloTask.DETECT -> R.string.task_detect
        YoloTask.SEGMENT -> R.string.task_segment
    },
)

@Composable
private fun Metrics(state: UiState) {
    val restored = state.restored
    if (restored == null && state.yoloBefore == null) return
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.metrics), style = MaterialTheme.typography.titleMedium)
            if (restored != null) {
                Text(
                    stringResource(
                        R.string.metric_restore,
                        restored.tileSize, restored.tileCount, restored.inferenceMs, acceleratorName(restored.accelerator),
                    ),
                )
                Text(
                    stringResource(R.string.metric_size, restored.image.width, restored.image.height),
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
            val firstTitle = stringResource(if (restored == null) R.string.original else R.string.before)
            state.yoloBefore?.let { YoloMetrics(firstTitle, state.task, it) }
            state.yoloAfter?.let { YoloMetrics(stringResource(R.string.after), state.task, it) }
        }
    }
}

@Composable
private fun YoloMetrics(title: String, task: YoloTask?, result: YoloResult) {
    Column {
        Text(
            stringResource(
                R.string.metric_yolo,
                title, taskName(task), result.modelSize, result.inferenceMs, acceleratorName(result.accelerator),
            ),
        )
        val summary = if (result.detections.isEmpty()) stringResource(R.string.metric_no_objects) else {
            val meanScore = result.detections.map { it.score }.average()
            stringResource(R.string.metric_objects, result.detections.size, (meanScore * 100).roundToInt())
        }
        Text(summary, style = MaterialTheme.typography.bodyMedium)
        result.maskCoverage?.let {
            Text(stringResource(R.string.mask_area, it * 100f), style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
private fun BusyIndicator(label: String, progress: Progress?, onCancel: () -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        val text = if (progress == null) label
        else stringResource(R.string.progress, label, progress.done, progress.total)
        Text(text, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
        TextButton(onCancel) { Text(stringResource(R.string.cancel)) }
    }
    if (progress == null) LinearProgressIndicator(Modifier.fillMaxWidth())
    else LinearProgressIndicator({ progress.done.toFloat() / progress.total }, Modifier.fillMaxWidth())
}

@Composable
private fun DeviceOptions(state: UiState, enabled: Boolean, viewModel: MainViewModel) {
    Column {
        SmoothTilesSwitch(state.smoothTiles, enabled, viewModel::setSmoothTiles)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(stringResource(R.string.use_gpu), Modifier.weight(1f))
            Switch(state.config.useGpu, viewModel::setUseGpu, enabled = enabled)
        }
        ThreadSelector(state.config.cpuThreads, enabled, viewModel::setThreads)
    }
}

@Composable
internal fun SmoothTilesSwitch(checked: Boolean, enabled: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(stringResource(R.string.smooth_tiles), Modifier.weight(1f))
        Switch(checked, onChange, enabled = enabled)
    }
}

@Composable
internal fun ThreadSelector(selected: Int, enabled: Boolean, onSelect: (Int) -> Unit) {
    Column {
        Text(stringResource(R.string.cpu_threads), style = MaterialTheme.typography.titleSmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (threads in listOf(1, 2, 4, 8)) {
                FilterChip(
                    selected = selected == threads,
                    onClick = { onSelect(threads) },
                    enabled = enabled,
                    label = { Text("$threads") },
                )
            }
        }
    }
}

@Composable
internal fun acceleratorName(accelerator: Accelerator) = stringResource(
    when (accelerator) {
        Accelerator.GPU_FULL -> R.string.accelerator_gpu_full
        Accelerator.GPU_PARTIAL -> R.string.accelerator_gpu_partial
        Accelerator.CPU -> R.string.accelerator_cpu
    },
)
