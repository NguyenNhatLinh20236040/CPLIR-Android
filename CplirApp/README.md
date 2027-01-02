# CplirApp – Nhóm 22

Ứng dụng Android (Kotlin + Jetpack Compose) chạy hoàn toàn trên máy:

1. **CPLIR** khôi phục ảnh mưa / sương mù / tuyết (TFLite FP32, 1×256×256×3). Ảnh được chia thành các mảnh 256×256,
   khôi phục từng mảnh rồi ghép lại đúng kích cỡ gốc. Ảnh có cạnh dài trên 1280 px được thu về 1280 px khi mở.
2. **YOLOv8n** Detection hoặc Segmentation (640×640) trên cả ảnh trước và sau khôi phục để đối chiếu.
3. **Đo tốc độ**: mỗi mô hình chạy khởi động 5 lần, đo 50 lần, hiện trung bình ở chế độ GPU rồi CPU.
4. **mAP**: chấm YOLOv8n trước và sau khôi phục trên 30 ảnh test có nhãn vẽ tay.

## Cách dùng

- Tab **Khôi phục**: chọn ảnh mẫu, ảnh trong thư viện hoặc chụp ảnh, bấm "Khôi phục ảnh", kéo trên ảnh để so sánh.
  Bật "Ghép mượt" để các mảnh chồng lên nhau 32 px và không lộ đường nối; ảnh 512×512 khi đó cần 9 mảnh thay vì 4.
- Tab **Đo tốc độ**: chọn mô hình và số luồng CPU rồi bấm "Bắt đầu đo". Kết quả ghi rõ GPU toàn phần, GPU một phần
  (kèm số phép tính GPU nhận) hay CPU. Máy không dùng được GPU thì app ghi lý do.
- Tab **mAP**: chọn Detection hoặc Segmentation rồi bấm "Bắt đầu chấm". Phải khôi phục 30 ảnh (120 mảnh) nên mất nhiều phút.
  Bấm "Dừng" rồi chấm lại thì app dùng tiếp các ảnh đã khôi phục.

## Chạy

Cần 3 file trong `app/src/main/assets/`: `cplir_256_fp32.tflite`, `yolov8n_fp32.tflite`,
`yolov8n_seg_fp32.tflite`. Tạo lại bằng các script trong `../model_conversion/`.

Mở thư mục này bằng Android Studio, cắm điện thoại arm64 (Android 10 trở lên; app cài được từ Android 9) đã bật USB debugging, rồi Run.

Lấy số liệu thời gian suy luận cho báo cáo:

```
adb logcat -s InferenceEngine
```

## Cấu trúc

| File | Vai trò |
|---|---|
| `ml/TfliteModel.kt` | Bọc `Interpreter`, GPU delegate (FP32) hoặc CPU XNNPACK, đếm số phép tính GPU nhận |
| `ml/Tiling.kt` | Chia ảnh thành mảnh và ghép lại, có trộn ở vùng chồng nhau |
| `ml/Benchmark.kt` | Thống kê thời gian 5 + 50 lần |
| `ml/MeanAveragePrecision.kt`, `ml/EvalSet.kt` | Tính mAP kiểu COCO, đọc ảnh và nhãn trong `assets/eval/` |
| `ml/InferenceEngine.kt` | Chạy trên một luồng nền, chỉ giữ một mô hình trong RAM, đổi GPU → CPU khi lỗi hoặc ra NaN |
| `ml/YoloDecoder.kt` | Giải mã box, NMS theo lớp, giải mã mask (Kotlin thuần, có unit test) |
| `ml/ImageOps.kt`, `ml/DetectionRenderer.kt` | Tiền xử lý, letterbox, vẽ box và mask |
| `ui/` | ViewModel, ba tab, thanh kéo so sánh trước/sau |

## Thay ảnh mẫu

Đặt file `.jpg` vào `app/src/main/assets/samples/`, tên dạng `<fog|rain|snow>_<mô tả>.jpg`, ví dụ `rain_street1.jpg`.
Tên chứa `synthetic` thì app ghi rõ đó là ảnh nhiễu tổng hợp.

Các ảnh `fog_car`, `fog_bike`, `rain_sign`, `rain_plant`, `snow_bike` lấy từ tập test WeatherBench (không ghi giấy phép), nên
**không phát hành công khai APK có chứa chúng**. `snow_dog` là ảnh CC0. Nguồn đầy đủ: `../BAO_CAO_SO_LIEU.md`.

## Lưu ý khi trình bày

- YOLO chạy trên ảnh trước và sau khôi phục ở cùng kích cỡ, nên chênh lệch kết quả chỉ đến từ CPLIR.
- App thử GPU trực tiếp, không hỏi danh sách thiết bị của LiteRT. Nếu driver làm app bị đóng giữa chừng thì lần mở sau app
  bỏ qua GPU một lần.
- CPLIR cần GPU có OpenCL; máy chỉ có OpenGL thì CPLIR chạy bằng CPU, YOLO vẫn chạy được trên GPU.
- "GPU một phần" nghĩa là GPU chỉ nhận một cụm phép tính, phần còn lại chạy trên CPU.
- Ghép thẳng có thể lộ đường nối mờ giữa các mảnh; muốn ảnh đẹp thì bật "Ghép mượt".
