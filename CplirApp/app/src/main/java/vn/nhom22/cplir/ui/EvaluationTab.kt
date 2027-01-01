package vn.nhom22.cplir.ui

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
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import vn.nhom22.cplir.R
import vn.nhom22.cplir.ml.EvalReport
import vn.nhom22.cplir.ml.MapScore
import vn.nhom22.cplir.ml.Weather
import vn.nhom22.cplir.ml.YoloTask

/** Chấm mAP trước và sau khôi phục trên bộ ảnh test có nhãn đi kèm app. */
@Composable
fun EvaluationTab(state: UiState, viewModel: MainViewModel) {
    val idle = state.busy == null
    var task by rememberSaveable { mutableStateOf(YoloTask.DETECT) }

    if (state.evalSet.isEmpty()) {
        Text(stringResource(R.string.eval_missing))
        return
    }
    Text(
        stringResource(R.string.eval_intro, state.evalSet.size, state.evalSet.sumOf { it.truths.size }),
        style = MaterialTheme.typography.bodyMedium,
    )
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for (choice in YoloTask.entries) {
            FilterChip(task == choice, { task = choice }, { Text(taskName(choice)) }, enabled = idle)
        }
    }
    SmoothTilesSwitch(state.smoothTiles, idle, viewModel::setSmoothTiles)
    Button({ viewModel.evaluate(task) }, Modifier.fillMaxWidth(), enabled = idle) {
        Text(stringResource(R.string.eval_start))
    }
    for (choice in YoloTask.entries) {
        state.evaluations[choice]?.let { ReportCard(taskName(choice), it) }
    }
}

@Composable
private fun ReportCard(title: String, report: EvalReport) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Text(
                stringResource(if (report.smoothTiles) R.string.eval_smooth else R.string.eval_plain),
                style = MaterialTheme.typography.bodySmall,
            )
            ScoreTable("mAP@0.5", report) { it.map50 }
            ScoreTable("mAP@0.5:0.95", report) { it.map50To95 }
        }
    }
}

@Composable
private fun ScoreTable(metric: String, report: EvalReport, value: (MapScore) -> Double) {
    Column(Modifier.padding(top = 4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(metric, style = MaterialTheme.typography.titleSmall)
        TableRow(
            stringResource(R.string.eval_group), stringResource(R.string.before), stringResource(R.string.after),
            MaterialTheme.typography.labelMedium,
        )
        for (row in report.rows) TableRow(
            stringResource(R.string.eval_group_count, weatherName(row.weather), row.images),
            stringResource(R.string.eval_percent, value(row.before) * 100),
            stringResource(R.string.eval_percent, value(row.after) * 100),
            MaterialTheme.typography.bodyMedium,
        )
    }
}

@Composable
private fun TableRow(name: String, before: String, after: String, style: TextStyle) {
    Row {
        Text(name, Modifier.weight(2f), style = style)
        Text(before, Modifier.weight(1f), style = style, textAlign = TextAlign.End)
        Text(after, Modifier.weight(1f), style = style, textAlign = TextAlign.End)
    }
}

@Composable
private fun weatherName(weather: Weather?) = stringResource(
    when (weather) {
        Weather.HAZE -> R.string.sample_fog
        Weather.RAIN -> R.string.sample_rain
        Weather.SNOW -> R.string.sample_snow
        null -> R.string.eval_all
    },
)
