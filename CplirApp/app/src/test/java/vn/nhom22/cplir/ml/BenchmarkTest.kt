package vn.nhom22.cplir.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class BenchmarkTest {
    @Test
    fun placementDistinguishesFullPartialAndNone() {
        assertEquals(Accelerator.GPU_FULL, Placement.of(300, 1).accelerator)
        val partial = Placement.of(300, 41) // 1 cụm GPU + 40 phép tính ở CPU
        assertEquals(Accelerator.GPU_PARTIAL, partial.accelerator)
        assertEquals(260, partial.gpuOps)
        assertEquals(Accelerator.CPU, Placement.of(300, 300).accelerator)
    }

    @Test
    fun timingStatistics() {
        val timing = Timing(listOf(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0))
        assertEquals(5.0, timing.mean, 1e-9)
        assertEquals(2.0, timing.deviation, 1e-9)
        assertEquals(2.0, timing.min, 0.0)
        assertEquals(9.0, timing.max, 0.0)
        assertEquals(8, timing.runs)
    }
}
