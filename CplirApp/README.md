# CplirApp – Nhóm 22

Ứng dụng Android (Kotlin + Jetpack Compose) chạy hoàn toàn trên máy:

1. **CPLIR** khôi phục ảnh mưa / sương mù / tuyết (TFLite FP32, 1×256×256×3).
2. **YOLOv8n** Detection hoặc Segmentation (640×640) trên cả ảnh trước và sau khôi phục để đối chiếu.

## Chạy

Cần 3 file trong `app/src/main/assets/`: `cplir_256_fp32.tflite`, `yolov8n_fp32.tflite`,
`yolov8n_seg_fp32.tflite`. Tạo lại bằng các script trong `../model_conversion/`.

Mở thư mục này bằng Android Studio, cắm điện thoại arm64 (Android 9 trở lên) đã bật USB debugging, rồi Run.

Lấy số liệu thời gian suy luận cho báo cáo:

```
adb logcat -s InferenceEngine
```

## Cấu trúc

| File | Vai trò |
|---|---|
| `ml/TfliteModel.kt` | Bọc `Interpreter`; thử GPU delegate (FP32), lỗi thì dùng CPU XNNPACK |
| `ml/InferenceEngine.kt` | Chạy trên một luồng nền, chỉ giữ một mô hình trong RAM, đổi GPU → CPU khi lỗi hoặc ra NaN |
| `ml/YoloDecoder.kt` | Giải mã box, NMS theo lớp, giải mã mask (Kotlin thuần, có unit test) |
| `ml/ImageOps.kt`, `ml/DetectionRenderer.kt` | Tiền xử lý, letterbox, vẽ box và mask |
| `ui/` | ViewModel, màn hình chính, thanh kéo so sánh trước/sau |

## Thay ảnh mẫu

Đặt file `.jpg` vào `app/src/main/assets/samples/`, tên dạng `<fog|rain|snow>_<mô tả>.jpg`, ví dụ `rain_street1.jpg`.
Tên chứa `synthetic` thì app ghi rõ đó là ảnh nhiễu tổng hợp.

Các ảnh `fog_car`, `fog_bike`, `rain_sign`, `rain_plant`, `snow_bike` lấy từ tập test WeatherBench (không ghi giấy phép), nên
**không phát hành công khai APK có chứa chúng**. `snow_dog` là ảnh CC0. Nguồn đầy đủ: `../BAO_CAO_SO_LIEU.md`.

## Lưu ý khi trình bày

- Chọn Detection/Segmentation trước khi khôi phục thì YOLO chạy trên ảnh gốc đủ nét. Sau khi khôi phục, vế "trước"
  được tính lại ở 256×256, nên số vật thể có thể khác lần đầu.
- CPLIR xử lý ở 256×256 rồi phóng lại đúng tỉ lệ. Ảnh "trước" cũng đi qua 256×256, nên chênh lệch
  kết quả YOLO chỉ đến từ CPLIR chứ không phải từ việc giảm độ phân giải.
- "GPU" nghĩa là delegate đã nhận mô hình. Op nào GPU không hỗ trợ vẫn chạy trên CPU.
