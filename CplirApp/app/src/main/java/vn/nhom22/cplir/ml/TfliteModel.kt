package vn.nhom22.cplir.ml

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

enum class Accelerator { CPU, GPU }

data class RunConfig(val useGpu: Boolean, val cpuThreads: Int)

/**
 * Bọc một Interpreter. GPU delegate gắn với luồng tạo ra nó, nên mọi lời gọi
 * (load / run / close) phải nằm trên cùng một luồng; [InferenceEngine] đảm bảo điều đó.
 */
class TfliteModel private constructor(
    private val interpreter: Interpreter,
    private val gpuDelegate: GpuDelegate?,
) : Closeable {
    val accelerator = if (gpuDelegate != null) Accelerator.GPU else Accelerator.CPU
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

    class Output(val tensors: List<FloatArray>, val inferenceMs: Long)

    fun run(fillInput: (ByteBuffer) -> Unit): Output {
        fillInput(input)
        outputs.forEach { it.rewind() }
        val start = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(
            arrayOf<Any>(input),
            outputs.withIndex().associate { (index, buffer) -> index to (buffer as Any) },
        )
        val elapsedMs = (System.nanoTime() - start) / 1_000_000
        val tensors = outputs.map { buffer ->
            buffer.rewind()
            FloatArray(buffer.capacity() / 4).also { buffer.asFloatBuffer().get(it) }
        }
        return Output(tensors, elapsedMs)
    }

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
    }

    companion object {
        private const val TAG = "TfliteModel"

        fun load(context: Context, asset: String, config: RunConfig): TfliteModel {
            val model = mapAsset(context, asset)
            if (config.useGpu) {
                try {
                    return createGpu(model, config)
                } catch (e: Exception) {
                    Log.w(TAG, "GPU delegate không nhận $asset, chuyển về CPU", e)
                } catch (e: UnsatisfiedLinkError) {
                    Log.w(TAG, "Thiếu thư viện GPU, chuyển về CPU", e)
                }
            }
            val options = Interpreter.Options().setNumThreads(config.cpuThreads).setUseXNNPACK(true)
            return TfliteModel(Interpreter(model, options), null)
        }

        private fun createGpu(model: ByteBuffer, config: RunConfig): TfliteModel {
            CompatibilityList().use { check(it.isDelegateSupportedOnThisDevice) { "GPU không được hỗ trợ" } }
            // CPLIR chuẩn hoá trên 65.536 phần tử nên dễ tràn số ở FP16: buộc GPU tính FP32.
            val delegate = GpuDelegate(GpuDelegateFactory.Options().setPrecisionLossAllowed(false))
            try {
                val options = Interpreter.Options().setNumThreads(config.cpuThreads).addDelegate(delegate)
                return TfliteModel(Interpreter(model, options), delegate)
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
