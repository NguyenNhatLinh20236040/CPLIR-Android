package vn.nhom22.cplir.ml

import android.content.res.AssetManager
import org.json.JSONObject
import java.util.Locale

enum class Weather { HAZE, RAIN, SNOW }

/** Một ảnh test có nhãn; toạ độ nhãn theo pixel của ảnh. */
class EvalImage(val name: String, val asset: String, val weather: Weather, val truths: List<Detection>)

/** Đọc `eval/labels.json`. Ảnh không có giấy phép nên không nằm trên git; ảnh nào thiếu thì bỏ qua. */
object EvalSet {
    private const val DIR = "eval"

    fun load(assets: AssetManager): List<EvalImage> {
        val available = assets.list(DIR).orEmpty().toSet()
        if ("labels.json" !in available) return emptyList()
        val text = assets.open("$DIR/labels.json").bufferedReader().use { it.readText() }
        val images = JSONObject(text).getJSONArray("images")
        return List(images.length()) { images.getJSONObject(it) }
            .filter { "${it.getString("name")}.jpg" in available }
            .map { image ->
                val objects = image.getJSONArray("objects")
                EvalImage(
                    name = image.getString("name"),
                    asset = "$DIR/${image.getString("name")}.jpg",
                    weather = Weather.valueOf(image.getString("weather").uppercase(Locale.ROOT)),
                    truths = List(objects.length()) { truth(objects.getJSONObject(it)) },
                )
            }
    }

    private fun truth(json: JSONObject): Detection {
        val label = json.getString("label")
        val classId = CocoLabels.NAMES.indexOf(label)
        require(classId >= 0) { "Nhãn lạ trong labels.json: $label" }
        val box = json.getJSONArray("box")
        fun at(i: Int) = box.getDouble(i).toFloat()
        return Detection(classId, 1f, at(0), at(1), at(2), at(3))
    }
}

/** So mAP trước và sau khôi phục. Hàng có [Row.weather] null là toàn bộ ảnh. */
class EvalReport(val rows: List<Row>, val smoothTiles: Boolean) {
    class Row(val weather: Weather?, val images: Int, val before: MapScore, val after: MapScore)

    override fun toString() = rows.joinToString("\n") {
        "%s %d %.4f/%.4f -> %.4f/%.4f".format(
            Locale.ROOT, it.weather ?: "ALL", it.images,
            it.before.map50, it.before.map50To95, it.after.map50, it.after.map50To95,
        )
    }

    companion object {
        fun of(
            images: List<EvalImage>,
            before: List<ImageDetections>,
            after: List<ImageDetections>,
            smoothTiles: Boolean,
        ): EvalReport {
            val groups = Weather.entries.filter { w -> images.any { it.weather == w } } + null
            return EvalReport(
                groups.map { weather ->
                    val part = images.indices.filter { weather == null || images[it].weather == weather }
                    Row(
                        weather, part.size,
                        MeanAveragePrecision.compute(part.map(before::get)),
                        MeanAveragePrecision.compute(part.map(after::get)),
                    )
                },
                smoothTiles,
            )
        }
    }
}
