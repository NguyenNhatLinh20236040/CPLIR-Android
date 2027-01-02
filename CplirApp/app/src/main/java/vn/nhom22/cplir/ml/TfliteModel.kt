package vn.nhom22.cplir.ml

import android.content.Context
import org.tensorflow.lite.ExecutionPlan
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/** Nơi mô hình thực sự chạy: GPU nhận hết phép tính, GPU nhận một phần (còn lại ở CPU), hoặc chỉ CPU. */
enum class Accelerator { GPU_FULL, GPU_PARTIAL, CPU }

class Placement(val gpuOps: Int, val totalOps: Int) {
    val accelerator = when (gpuOps) {
        0 -> Accelerator.CPU
        totalOps -> Accelerator.GPU_FULL
        else -> Accelerator.GPU_PARTIAL
    }

    companion object {
        /**
         * GPU delegate của LiteRT mặc định nhận tối đa một cụm phép tính và cụm đó thành một nút, nên số nút còn lại
         * trừ đi 1 là số phép tính ở CPU. Số nút không giảm nghĩa là GPU không nhận phép tính nào.
         */
        fun of(totalOps: Int, planLengthWithGpu: Int) =
            Placement(if (planLengthWithGpu >= totalOps) 0 else totalOps - (planLengthWithGpu - 1), totalOps)
    }
}

data class RunConfig(val useGpu: Boolean, val cpuThreads: Int)

/** GPU không dùng được cho mô hình này trên máy này; [message] là lý do để hiện cho người dùng. */
class GpuUnavailableException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * Bọc một Interpreter. GPU delegate gắn với luồng tạo ra nó, nên mọi lời gọi
 * (load / run / close) phải nằm trên cùng một luồng; [InferenceEngine] đảm bảo điều đó.
 */
class TfliteModel private constructor(
    private val interpreter: Interpreter,
    private val gpuDelegate: GpuDelegate?,
    /** null khi chạy hoàn toàn bằng CPU theo cấu hình. */
    val placement: Placement?,
    /** Còn tồn tại nghĩa là lần thử GPU này chưa xong, xem [loadGpu]. */
    private var gpuTrial: File? = null,
) : Closeable {
    val accelerator = placement?.accelerator ?: Accelerator.CPU
    val inputSize: Int = interpreter.getInputTensor(0).shape()[1]

    private val input: ByteBuffer = ImageOps.newFloatBuffer(interpreter.getInputTensor(0).numElements())
    val outputShapes: List<IntArray> =
        List(interpreter.outputTensorCount) { interpreter.getOutputTensor(it).shape() }
    private val outputs: List<ByteBuffer> =
        outputShapes.map { shape -> ImageOps.newFloatBuffer(shape.fold(1, Int::times)) }

    init {
        val shape = interpreter.getInputTensor(0).shape()
        require(shape.size == 4 && shape[1] == shape[2] && shape[3] == 3) {
            "Cần đầu vào NHWC vuông, nhận được ${shape.contentToString()}"
        }
    }

    class Output(val tensors: List<FloatArray>, val nanos: Long) {
        val inferenceMs: Long get() = nanos / 1_000_000
        val isFinite: Boolean get() = tensors.all { tensor -> tensor.all(Float::isFinite) }
    }

    fun run(fillInput: (ByteBuffer) -> Unit): Output {
        fillInput(input)
        outputs.forEach { it.rewind() }
        val start = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(
            arrayOf<Any>(input),
            outputs.withIndex().associate { (index, buffer) -> index to (buffer as Any) },
        )
        val nanos = System.nanoTime() - start
        endGpuTrial()
        val tensors = outputs.map { buffer ->
            buffer.rewind()
            FloatArray(buffer.capacity() / 4).also { buffer.asFloatBuffer().get(it) }
        }
        return Output(tensors, nanos)
    }

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
        endGpuTrial()
    }

    private fun endGpuTrial() {
        gpuTrial?.delete()
        gpuTrial = null
    }

    companion object {
        /** Cách chia phép tính chỉ phụ thuộc mô hình và máy, nên mỗi mô hình chỉ cần đếm một lần. */
        private val placements = HashMap<String, Placement>()

        fun loadCpu(context: Context, asset: String, threads: Int): TfliteModel {
            val options = Interpreter.Options().setNumThreads(threads).setUseXNNPACK(true)
            return TfliteModel(Interpreter(mapAsset(context, asset), options), null, null)
        }

        /**
         * Thử trực tiếp trên GPU thay vì hỏi CompatibilityList, vì danh sách đó thiếu nhiều máy mới. Đổi lại, driver lỗi
         * có thể làm cả app bị đóng; file đánh dấu còn sót lại cho biết chuyện đó để lần sau bỏ qua GPU một lần.
         * @throws GpuUnavailableException nếu GPU của máy không chạy được mô hình.
         */
        fun loadGpu(context: Context, asset: String, threads: Int): TfliteModel {
            val trial = File(context.filesDir, "$asset.gpu_trial")
            if (trial.delete()) throw GpuUnavailableException("lần thử GPU trước bị ngắt giữa chừng, hãy mở lại app để thử lại")
            try {
                trial.createNewFile()
                val model = mapAsset(context, asset)
                val known = placements[asset]
                // GPU nhận hết thì không cần XNNPACK; XNNPACK còn làm sai số đếm nên lần đầu phải tắt.
                val (interpreter, delegate) = createGpu(model, threads, xnnpack = known?.accelerator == Accelerator.GPU_PARTIAL)
                val placement = known ?: Placement.of(operationCount(model), ExecutionPlan.length(interpreter))
                placements[asset] = placement
                if (known == null && placement.accelerator != Accelerator.GPU_FULL) {
                    interpreter.close()
                    delegate.close()
                    if (placement.gpuOps == 0) throw GpuUnavailableException("GPU không nhận phép tính nào của mô hình")
                    val (partial, partialDelegate) = createGpu(model, threads, xnnpack = true)
                    return TfliteModel(partial, partialDelegate, placement, trial)
                }
                return TfliteModel(interpreter, delegate, placement, trial)
            } catch (e: GpuUnavailableException) {
                trial.delete()
                throw e
            } catch (e: Exception) {
                trial.delete()
                throw GpuUnavailableException(gpuError(e), e)
            } catch (e: UnsatisfiedLinkError) {
                trial.delete()
                throw GpuUnavailableException("thiếu thư viện GPU", e)
            }
        }

        /** LiteRT gộp nhiều dòng vào một thông báo; dòng "Init" mới nói vì sao GPU không khởi tạo được. */
        private fun gpuError(e: Exception): String {
            val lines = e.message?.lines().orEmpty()
            return lines.firstOrNull { "Delegate Init: " in it }?.substringAfter("Delegate Init: ")
                ?: lines.firstOrNull() ?: e.javaClass.simpleName
        }

        private fun operationCount(model: ByteBuffer): Int =
            Interpreter(model, Interpreter.Options().setUseXNNPACK(false)).use(ExecutionPlan::length)

        private fun createGpu(model: ByteBuffer, threads: Int, xnnpack: Boolean): Pair<Interpreter, GpuDelegate> {
            // CPLIR chuẩn hoá trên 65.536 phần tử nên dễ tràn số ở FP16: buộc GPU tính FP32.
            val delegate = GpuDelegate(GpuDelegateFactory.Options().setPrecisionLossAllowed(false))
            try {
                val options = Interpreter.Options().setNumThreads(threads).setUseXNNPACK(xnnpack).addDelegate(delegate)
                return Interpreter(model, options) to delegate
            } catch (e: Exception) {
                delegate.close()
                throw e
            }
        }

        private fun mapAsset(context: Context, asset: String): ByteBuffer =
            context.assets.openFd(asset).use { fd ->
                FileInputStream(fd.fileDescriptor).use { stream ->
                    stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
    }
}
