package org.tensorflow.lite;

/**
 * Nằm trong package của LiteRT vì getExecutionPlanLength() chỉ mở cho cùng package. Đây là cách duy nhất từ Java để biết
 * sau khi gắn delegate còn bao nhiêu phép tính phải chạy trên CPU. Khi nâng cấp LiteRT cần kiểm tra lại hàm này.
 */
public final class ExecutionPlan {
    private ExecutionPlan() {}

    /** Số nút sẽ được thực thi; cả cụm phép tính đã giao cho một delegate chỉ tính là một nút. */
    public static int length(Interpreter interpreter) {
        return interpreter.getExecutionPlanLength();
    }
}
