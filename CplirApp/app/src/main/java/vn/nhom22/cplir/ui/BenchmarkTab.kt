package vn.nhom22.cplir.ui

import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import vn.nhom22.cplir.R
import vn.nhom22.cplir.ml.BenchmarkModel
import vn.nhom22.cplir.ml.BenchmarkResult

/** Đo mỗi mô hình lần lượt ở chế độ GPU rồi CPU. */
@Composable
fun BenchmarkTab(state: UiState, viewModel: MainViewModel) {
    val idle = state.busy == null
    var model by rememberSaveable { mutableStateOf(BenchmarkModel.CPLIR) }

    Text(
        stringResource(R.string.benchmark_intro, BenchmarkResult.WARM_UP_RUNS, BenchmarkResult.MEASURED_RUNS),
        style = MaterialTheme.typography.bodyMedium,
    )
    Text(
        stringResource(R.string.benchmark_device, Build.MANUFACTURER, Build.MODEL, Build.VERSION.RELEASE),
        style = MaterialTheme.typography.bodyMedium,
    )
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for (choice in BenchmarkModel.entries) {
            FilterChip(model == choice, { model = choice }, { Text(modelName(choice)) }, enabled = idle)
        }
    }
    ThreadSelector(state.config.cpuThreads, idle, viewModel::setThreads)
    Button({ viewModel.benchmark(model) }, Modifier.fillMaxWidth(), enabled = idle) {
        Text(stringResource(R.string.benchmark_start))
    }
    for (choice in BenchmarkModel.entries) {
        val results = state.benchmarks.filter { it.model == choice }
        if (results.isNotEmpty()) BenchmarkCard(modelName(choice), results)
    }
}

@Composable
private fun BenchmarkCard(title: String, results: List<BenchmarkResult>) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            for (result in results) Column {
                val timing = result.timing
                if (timing == null) {
                    Text(stringResource(R.string.benchmark_gpu_failed, result.failure.orEmpty()))
                } else {
                    val mode = acceleratorName(result.accelerator)
                    Text(stringResource(R.string.benchmark_mean, mode, timing.mean))
                    Text(
                        stringResource(R.string.benchmark_spread, timing.runs, timing.min, timing.max, timing.deviation),
                        style = MaterialTheme.typography.bodySmall,
                    )
                    val detail = result.placement?.let {
                        stringResource(R.string.benchmark_ops, it.gpuOps, it.totalOps)
                    } ?: stringResource(R.string.benchmark_threads, result.cpuThreads)
                    Text(detail, style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}

@Composable
private fun modelName(model: BenchmarkModel) = stringResource(
    when (model) {
        BenchmarkModel.CPLIR -> R.string.model_cplir
        BenchmarkModel.DETECT -> R.string.task_detect
        BenchmarkModel.SEGMENT -> R.string.task_segment
    },
)
