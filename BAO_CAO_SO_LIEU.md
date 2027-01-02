# Số liệu cho báo cáo – Nhóm 22 (CPLIR)

Đo ngày 23/12/2026 trên PC Windows 11, Intel Core i5-1240P, 4 luồng CPU. **Chưa có số liệu trên điện thoại.**

## 1. Mô hình standalone so với mã gốc

`verify_against_original.py` nạp cùng checkpoint vào `cplir_arch.py` (gốc) và `cplir_standalone.py`:
sai số lớn nhất = **0** trên 3 đầu vào thử (128×128). Checkpoint khớp hoàn toàn: 0 key thiếu, 0 key thừa.

## 2. PyTorch → TFLite FP32

| File | Kích thước | Sai số lớn nhất so với PyTorch |
|---|---|---|
| `cplir_256_fp32.tflite` | 150,58 MB | 2×10⁻⁶ (thang 0–1); PSNR ≥ 120 dB (mức trần của phép đo) |
| `yolov8n_fp32.tflite` | 12,72 MB | box 0,0023 px; điểm lớp 1,2×10⁻⁶ |
| `yolov8n_seg_fp32.tflite` | 13,74 MB | box 0,0054 px; điểm lớp 6,3×10⁻⁶; mask 1,8×10⁻⁵ |

Runtime tối thiểu mô hình yêu cầu là 2.9.0; thư viện LiteRT 1.4.2 trong app là bản 2.22.0.

**Vì sao không dùng litert-torch / onnx2tf trên Windows.** `litert-converter` không có bản Windows.
`onnx2tf` dùng tới khoảng 30 GB bộ nhớ khi chuyển CPLIR và báo lỗi ở phần giải mã box của YOLOv8.
Vì vậy phần suy luận được dựng lại bằng TensorFlow NHWC (`cplir_tf.py`, `export_yolo_tflite.py`) với trọng số gốc.

**Chỉnh sửa có lợi cho mobile**

- Viết thẳng NHWC, bỏ các phép chuyển trục NCHW ↔ NHWC quanh từng lớp conv.
- Gộp conv 3×3 + PixelUnshuffle thành một conv 4×4 stride 2, bỏ `SPACE_TO_DEPTH` và `GATHER`.
- Thay top-1 (`TOP_K_V2`) bằng `REDUCE_MAX` + `EQUAL`.
- Để chạy trọn trên GPU (03/01/2027): thay `SPLIT` bằng cắt lát, và giữ mọi tensor ở batch = 1 vì GPU delegate từ chối batch khác 1.
  Ở CPLIR, các head của attention không còn tách thành batch: tính một ma trận chung rồi che các cặp kênh khác head.
  Kết quả lệch bản cũ tối đa 5×10⁻⁷ trên 5 ảnh, tốc độ CPU không đổi (3,62 s so với 3,64 s mỗi mảnh trên PC).
- CPLIR phải chạy ở FP32: trên GPU của PC, FP16 cho ảnh sai hoàn toàn (lệch trung bình 0,48 trên thang 0–1).

## 3. Chất lượng khôi phục trên ảnh nhiễu tổng hợp

Một ảnh nền duy nhất (`bus.jpg` của ultralytics), 256×256. YOLOv8n Detection, ngưỡng 0,25.

| Nhiễu | PSNR trước | PSNR sau | Điểm "bus" trước → sau | CPLIR (PC, 4 luồng) |
|---|---|---|---|---|
| Mưa | 21,94 dB | 24,74 dB | 0,30 → 0,66 | 3,8 s |
| Tuyết | 19,61 dB | 21,34 dB | 0,76 → 0,74 | 4,0 s |
| Sương mù | 10,62 dB | 12,01 dB | 0,71 → 0,36 | 3,5 s |

Ảnh sạch cùng kích thước cho điểm "bus" 0,88. Ảnh ghép: `model_conversion/samples/comparison_degraded_restored_clean.png`
(mỗi hàng: nhiễu, đã khôi phục, ảnh sạch).

**Cách đọc cho đúng**

- PSNR tăng ở cả ba loại, nhưng nhận diện chỉ tốt lên rõ ở ảnh mưa. Ảnh sương mù còn kém đi, ảnh tuyết gần như không đổi.
- Sau khôi phục có phát hiện sai mới: lớp dog ở ảnh mưa (0,43) và sương mù (0,28).
- Một ảnh tổng hợp không đủ để kết luận về mô hình. Kết quả trên ảnh thật ở mục 3b.

## 3b. Chất lượng khôi phục trên ảnh thời tiết thật (01/01/2027)

Cùng file `cplir_256_fp32.tflite` và `yolov8n_fp32.tflite` như trong app, ảnh **thu về 256×256**, chạy trên PC.
App hiện chia ảnh thành mảnh 256×256 thay vì thu nhỏ; số liệu theo cách mới ở mục 3c.

**Tập test WeatherBench: 600 cặp ảnh thật, mỗi loại 200** (`evaluate_real.py`, kết quả ở `model_conversion/real_results/weatherbench.json`)

| Loại | PSNR trước | PSNR sau | Tăng | Số ảnh tốt lên |
|---|---|---|---|---|
| Sương mù | 12,02 dB | 20,74 dB | +8,72 dB | 191/200 |
| Mưa | 26,86 dB | 34,84 dB | +7,98 dB | 199/200 |
| Tuyết | 21,80 dB | 26,57 dB | +4,77 dB | 196/200 |
| Cả ba | 20,23 dB | 27,38 dB | +7,15 dB | 586/600 |

Số này đo ở 256×256 nên **không so trực tiếp được với PSNR trong bài báo**.

**Nhận diện bằng YOLOv8n: 40 ảnh có vật thể đã kiểm bằng mắt** (`evaluate_real_subset.py`, `real_results/verified_subset.json`)

| Loại | Số ảnh | Nhận ra trước khôi phục | Nhận ra sau khôi phục |
|---|---|---|---|
| Sương mù (xe đạp, ô tô) | 15 | 1 | 5 |
| Mưa (chậu cây, cùng một cảnh) | 4 | 3 | 2 |
| Tuyết (ghế băng, xe đạp, ô tô) | 21 | 15 | 16 |

"Nhận ra" nghĩa là đúng nhóm vật thể và trùng vị trí (IoU ≥ 0,5) với kết quả trên ảnh sạch.

- Sương mù: khôi phục giúp nhận diện tốt hơn, nhưng vẫn bỏ sót 10/15 ảnh.
- Tuyết: số ảnh nhận ra gần như không đổi. Trong 14 ảnh nhận ra cả trước lẫn sau, điểm tin cậy giảm ở 10 ảnh, tăng ở 3.
- Mưa: chỉ 4 ảnh của một cảnh, không đủ để kết luận.
- Chỉ dùng 40 ảnh vì cảnh trong WeatherBench chủ yếu là tường, cửa kính, biển hiệu. Trên ảnh sạch, YOLO vẫn hay nhận sai
  (cửa kính thành refrigerator, phù điêu thành zebra). Vì vậy **không dùng** các số `found_*`, `extra_*` trong
  `weatherbench.json` để kết luận về nhận diện. Trong 40 ảnh có nhiều ảnh chụp cùng một cảnh.

**6 ảnh đường phố từ Wikimedia Commons** (không có ảnh sạch để tính PSNR; ảnh ghép trước/sau ở `model_conversion/real_results/`)

| Ảnh | Nhìn bằng mắt | YOLOv8n trước → sau |
|---|---|---|
| Đường trong sương | Gần như không đổi | car 0,78 → 0,81; truck 0,77 → 0,77 |
| Xe buýt Sintra, sương | Sương còn nguyên, mặt đường bị mịn đi | bus 0,92 → 0,82; car 0,66 → 0,56 |
| Mưa Hà Nội | Gần như không đổi | 16 → 16 vật thể, điểm tương đương hoặc thấp hơn |
| Mưa Nathan Road | Mất chi tiết nhỏ | 8 → 3 vật thể |
| Xe buýt Brno, tuyết | Gần như không đổi | bus 0,93 → 0,93 |
| Chó trong tuyết | Bông tuyết giảm rõ | dog 0,90 → 0,93 |

## 3c. Chia mảnh 256×256 và mAP (02/01/2027)

Ảnh 512×512 được chia thành 4 mảnh 256×256, khôi phục từng mảnh rồi ghép lại 512×512.

**PSNR khi chia mảnh** (`evaluate_map.py --psnr 20`, 20 ảnh cách đều nhau mỗi loại, `real_results/psnr_tiled.json`)

| Loại | PSNR trước | PSNR sau | Tăng | Số ảnh tốt lên |
|---|---|---|---|---|
| Sương mù | 12,14 dB | 24,19 dB | +12,05 dB | 20/20 |
| Mưa | 26,15 dB | 36,60 dB | +10,45 dB | 20/20 |
| Tuyết | 20,78 dB | 27,80 dB | +7,02 dB | 20/20 |
| Cả ba | 19,69 dB | 29,53 dB | +9,84 dB | 60/60 |

Đo trên ảnh 512×512 nên không so trực tiếp được với bảng 256×256 ở mục 3b.

**mAP trên 30 ảnh test, 37 vật thể** (10 ảnh mỗi loại). Số trong bảng là số app hiện trên máy ảo, viết theo dạng trước → sau.

| Loại | Detection mAP@0.5 | Detection mAP@0.5:0.95 | Seg mAP@0.5 | Seg mAP@0.5:0.95 |
|---|---|---|---|---|
| Sương mù | 10,7% → 25,5% | 10,3% → 19,2% | 14,8% → 37,2% | 8,8% → 27,9% |
| Mưa | 0,0% → 26,8% | 0,0% → 14,8% | 0,0% → 32,1% | 0,0% → 16,2% |
| Tuyết | 83,9% → 86,9% | 67,7% → 71,3% | 61,6% → 72,2% | 47,5% → 60,4% |
| Cả ba | 26,4% → 34,2% | 23,2% → 28,8% | 16,0% → 32,8% | 13,0% → 26,3% |

- Mô hình Segmentation cũng được chấm theo box, vì bộ nhãn không có mask.
- Cách tính: kiểu COCO (101 điểm recall, tối đa 100 box mỗi ảnh), lấy box có điểm từ 0,001, NMS IoU 0,7.
- Đối chiếu với PC (`evaluate_map.py`, `real_results/map.json`): mAP@0.5 cả ba loại của Detection là 26,4% → 33,8%, của Seg là
  16,0% → 31,6%. Lệch lớn nhất ở ảnh mưa sau khôi phục (Seg 19,3% trên PC, 32,1% trên máy ảo), vì các box ở đây có điểm
  rất thấp nên thay đổi nhỏ của ảnh cũng làm đổi thứ tự.
- Trên ảnh sạch YOLOv8n cũng chỉ đạt mAP@0.5 35,4% (Detection) và 50,1% (Seg): ảnh WeatherBench chụp quá gần, vật thể bị cắt.

Số vật thể nhận đúng ở ngưỡng 0,25 như khi dùng app (đo trên PC):

| Loại | Số nhãn | Detection trước → sau (ảnh sạch) | Seg trước → sau (ảnh sạch) |
|---|---|---|---|
| Sương mù | 13 | 1 → 1 (3) | 0 → 3 (4) |
| Mưa | 11 | 0 → 0 (0) | 0 → 0 (0) |
| Tuyết | 13 | 7 → 8 (8) | 5 → 8 (8) |

**Cách đọc cho đúng**

- mAP tăng sau khôi phục ở cả ba loại và cả hai mô hình, nhưng bộ ảnh chỉ có 30 ảnh nên chỉ nói được xu hướng.
- Ở ảnh mưa, mAP tăng từ 0% chỉ nhờ các box điểm dưới 0,25. Ở ngưỡng của app, YOLO **không nhận đúng vật thể nào** trong 10 ảnh
  này, kể cả trên ảnh sạch. Không nên viết là nhận diện trong mưa đã tốt lên.
- Nhãn (`assets/eval/labels.json`) được vẽ trên ảnh sạch với sự hỗ trợ của AI (Claude), không dựa vào kết quả YOLO. Nhóm đã duyệt cả 37 nhãn ngày 03/01/2027.
- Ảnh được chọn vì có vật thể thuộc 80 lớp COCO, không phải chọn ngẫu nhiên.

**Kết luận có thể viết trong báo cáo**

- CPLIR khôi phục tốt trên loại ảnh nó được huấn luyện (WeatherBench), nhưng cải thiện ít trên ảnh đường phố.
- Chia mảnh giữ được chi tiết mà cách thu nhỏ về 256×256 làm mất.
- Khôi phục giúp mAP tăng, nhưng ở ngưỡng dùng thật số vật thể nhận thêm được còn ít.
- Ảnh mẫu trong app được **chọn để minh họa**, không đại diện cho kết quả trung bình.

## 4. App Android

- Build debug, 21 unit test và lint đều qua (03/01/2027). APK khoảng 223 MB (riêng CPLIR 151 MB).
- Bộ giải mã Kotlin được đối chiếu với ultralytics trên output thật của YOLOv8n-Seg: 6/6 vật thể khớp lớp, điểm, box
  và số pixel mask.
- CPLIR cần thêm khoảng 550 MB RAM khi chạy (đo trên PC).
- Chưa chạy trên điện thoại thật. Đã chạy thử trên máy ảo ngày 28/12/2026 và 01/01/2027, xem bên dưới.

**Kiểm thử chức năng trên máy ảo (28/12/2026)**

Android Emulator, Medium Phone, Android 14 (API 34) x86_64, 4 nhân CPU, RAM 4 GB. Ảnh dùng: ảnh mẫu mưa (nhiễu tổng hợp).
Ảnh chụp màn hình: `ket_qua_may_ao.png`. Log: `cplir_logcat.txt`.

| Chức năng | Kết quả |
|---|---|
| Cài đặt, mở app, xoay ngang/dọc | Đạt |
| Khôi phục ảnh bằng CPLIR | Đạt, giao diện không bị treo khi chạy |
| Thanh kéo so sánh trước/sau | Đạt |
| YOLOv8n Detection | Đạt. Trước: 2 vật thể, độ tin cậy trung bình 81%. Sau: 5 vật thể, 60% |
| YOLOv8n-Seg | Đạt. Trước: 2 vật thể, 78%, mask phủ 10,1%. Sau: 2 vật thể, 77%, mask phủ 10,2% |
| Bật GPU | Máy ảo không hỗ trợ GPU delegate, app tự chuyển về CPU. Chưa kiểm được GPU thật |
| Ảnh mẫu sương mù, tuyết; thư viện ảnh; camera | Đạt, thử ngày 01/01/2027, xem bảng dưới |

- Không gặp crash trong các bước đã thử.
- Số vật thể tăng nhưng độ tin cậy trung bình giảm, nên không kết luận được là nhận diện tốt hơn.
- **Không dùng thời gian đo trên máy ảo làm số liệu tốc độ.** Cùng cấu hình CPU 4 luồng, CPLIR mất 10,8 s ở lần đầu
  và 51,4 s ở lần sau.

**Kiểm thử bổ sung trên máy ảo (01/01/2027)**

Máy ảo `cplir34`, Android 14 (API 34) x86_64, 4 nhân CPU, RAM 3 GB. Ảnh chụp màn hình: `ket_qua_may_ao_2.png`.

| Chức năng | Kết quả |
|---|---|
| Ảnh mẫu sương mù: khôi phục, Detection, Segmentation | Đạt |
| Ảnh mẫu tuyết: khôi phục, Detection, Segmentation | Đạt |
| Thư viện: ảnh 4000×3000 có EXIF xoay 90° | Đạt, ảnh hiện đúng chiều và khôi phục được |
| Thư viện: file ảnh hỏng | Đạt, app báo "Không mở được ảnh này", không crash |
| Thư viện và camera: bấm hủy | Đạt, quay lại app bình thường |
| Camera: chụp rồi khôi phục | Đạt (camera ảo) |
| Camera: app bị hệ thống tắt khi camera đang mở | Đạt, mở lại vẫn nhận được ảnh vừa chụp |
| Xoay máy khi đang khôi phục hoặc đang chụp | Đạt, tác vụ không bị mất |

Kết quả YOLO trên ảnh 256×256, trước → sau khôi phục:

| Ảnh mẫu | Detection: số vật thể | Độ tin cậy TB | Seg: số vật thể | Độ tin cậy TB | Mask phủ |
|---|---|---|---|---|---|
| Sương mù | 5 → 5 | 63% → 58% | 4 → 5 | 64% → 56% | 42,5% → 43,9% |
| Tuyết | 5 → 5 | 65% → 63% | 4 → 4 | 60% → 64% | 42,3% → 42,1% |

- Lỗi đã sửa: nhãn vật thể sát mép phải bị cắt mất phần trăm (`DetectionRenderer.kt`). Trong ảnh chụp, 4 hình đầu là trước khi sửa, hình ảnh mưa là sau khi sửa.
- Nhìn bằng mắt, sương mù và tuyết tổng hợp còn khá rõ sau khôi phục. Hai ảnh này không minh họa được lợi ích của CPLIR.
- CPLIR mất từ 7,7 s đến 39,5 s trên cùng máy ảo, cùng 4 luồng. Không dùng làm số liệu tốc độ.

**Ảnh mẫu thật trong app (01/01/2027, bản cũ còn thu ảnh về 256×256)**

Thêm 6 ảnh thật, giữ 3 ảnh tổng hợp cũ. Build, unit test và lint đều qua; chạy cả 6 ảnh trên máy ảo, không crash.
Ảnh chụp màn hình: `ket_qua_may_ao_3.png`.

| File trong `assets/samples/` | Nguồn | Detection trong app, trước → sau |
|---|---|---|
| `fog_car.jpg` | WeatherBench haze/096 | không có → 1 vật thể (car), 52% |
| `fog_bike.jpg` | WeatherBench haze/081 | không có → 1 vật thể (motorcycle), 60% |
| `rain_sign.jpg` | WeatherBench rain/331 | 1 phát hiện sai, 26% → không có |
| `rain_plant.jpg` | WeatherBench rain/269 | không có → 2 vật thể (potted plant), 39% |
| `snow_bike.jpg` | WeatherBench snow/426 | 2 vật thể, 43% → 1 vật thể, 59% |
| `snow_dog.jpg` | Wikimedia, CC0 | dog 89% → 92% |

- YOLO gọi xe đạp chụp cận là "motorcycle", cả trên ảnh sạch của `fog_bike`.
- Ba ảnh `rain_plant` chụp liền kề (270–272) không tốt lên như vậy.
- Bảng trên đo bằng bản cũ. Với bản chia mảnh, `fog_car` không còn phát hiện được ô tô sau khôi phục, dù ảnh nét hơn.
  Ảnh nên dùng để demo là `snow_dog`: dog 87% → 90%, bông tuyết mất rõ.

## 4b. Chia mảnh, đo tốc độ và mAP trong app (02/01/2027)

Máy ảo `cplir34`. Ảnh chụp màn hình: `ket_qua_may_ao_4.png`.

| Chức năng | Kết quả |
|---|---|
| Ảnh 512×512, ghép thẳng / ghép mượt | Đạt: 4 mảnh / 9 mảnh, ảnh ra đúng 512×512 |
| Ảnh nhỏ 180×120 và ảnh 333×271 | Đạt: 1 mảnh và 4 mảnh, đúng kích cỡ gốc |
| `snow_dog` 768×512 | Đạt: 6 mảnh |
| Đo tốc độ 5 + 50 lần cho cả ba mô hình | Đạt, trung bình hiện ngay trong app |
| Chấm mAP 30 ảnh, Detection và Segmentation | Đạt |
| Nút "Dừng" khi khôi phục và khi chấm mAP | Đạt, dừng sau mảnh đang chạy |

Thời gian đo trên máy ảo (CPU 4 luồng, trung bình 50 lần): CPLIR 6518 ms mỗi mảnh, Detection 104 ms, Segmentation 142 ms.
Đây chỉ là bằng chứng chức năng đo hoạt động, **không phải số liệu tốc độ trên điện thoại**: có lúc CPLIR mất hơn 20 s mỗi mảnh.

**Chạy trên GPU (03/01/2027)**

Số phép tính GPU delegate nhận, trước và sau khi sửa mô hình:

| Mô hình | Bản cũ | Bản mới |
|---|---|---|
| CPLIR | 35/2430, lỗi khi khởi tạo | 2490/2490 |
| YOLOv8n Detection | 44/258 | 269/269 |
| YOLOv8n-Seg | 56/294 | 305/305 |

Máy ảo được bật OpenGL ES 3.2 chạy trên GPU Intel Iris Xe của PC (`-gpu host -feature GuestAngle,Vulkan,GLESDynamicVersion`).
Kết quả app đo, trung bình 50 lần, ảnh chụp `ket_qua_may_ao_5.png`:

| Mô hình | GPU | CPU 4 luồng |
|---|---|---|
| YOLOv8n Detection | GPU toàn phần, 88,3 ms | 121,2 ms |
| YOLOv8n-Seg | GPU toàn phần, 114,7 ms | 139,9 ms |
| CPLIR | Không chạy được qua OpenGL (không hỗ trợ trung bình theo kênh), app tự chuyển về CPU | |

CPLIR trên điện thoại cần GPU có OpenCL. Chưa thử được bằng GPU delegate của Android, nhưng trên GPU của PC (`verify_gpu.py`, LiteRT
WebGPU, FP32) CPLIR chạy trọn trên GPU, lệch CPU tối đa 2×10⁻⁵. Máy chỉ có OpenGL thì CPLIR sẽ chạy bằng CPU.
**Các số này đo trên GPU của PC, không phải của điện thoại.**

## 5. Cần điền sau khi chạy trên điện thoại

Lấy số ở tab "Đo tốc độ" (khởi động 5 lần, trung bình 50 lần). CPLIR tính cho một mảnh 256×256.

| Thiết bị | Cấu hình | CPLIR (ms) | YOLOv8n (ms) | YOLOv8n-Seg (ms) |
|---|---|---|---|---|
| | CPU 2 luồng | | | |
| | CPU 4 luồng | | | |
| | CPU 8 luồng | | | |
| | GPU (ghi rõ toàn phần hay một phần, số phép tính) | | | |

## Tạo lại mô hình (trong `model_conversion/`)

```
python verify_against_original.py
python export_cplir_tflite.py --backend tf --checkpoint checkpoints/CPLIR_Weatherbench.pth --tflite output/cplir_256_fp32.tflite
python export_yolo_tflite.py
python evaluate_samples.py
python evaluate_real.py          # khoảng 75 phút cho 600 cặp ảnh
python evaluate_real_subset.py
python evaluate_map.py            # mAP trên 30 ảnh có nhãn
python evaluate_map.py --psnr 20  # PSNR khi chia mảnh
python verify_gpu.py --dxc-dir <thư mục có dxcompiler.dll>  # chạy trên GPU của PC
```

Môi trường Python đã cài sẵn trên máy này: `D:\venvs\cplir\Scripts\python.exe`.

## Nguồn ảnh thật

**WeatherBench** – *WeatherBench: A Real-World Benchmark Dataset for All-in-One Adverse Weather Image Restoration*, ACM MM 2025,
arXiv:2509.11642, https://github.com/guanqiyuan/WeatherBench. Trang dữ liệu không ghi giấy phép: chỉ dùng trong phạm vi môn học và
trích dẫn bài báo. **Không đăng công khai** bộ ảnh hoặc APK có chứa ảnh này.

**Wikimedia Commons**

| Ảnh | Tác giả | Giấy phép |
|---|---|---|
| [Downpour passes by Vũ Phạm Hàm Street 26-02-2026 E20.jpg](https://commons.wikimedia.org/wiki/File:Downpour_passes_by_V%C5%A9_Ph%E1%BA%A1m_H%C3%A0m_Street_26-02-2026_E20.jpg) | Bohdan Phúc Đan | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| [Cars crossing intersection on Nathan Road during heavy rain.jpg](https://commons.wikimedia.org/wiki/File:Cars_crossing_intersection_on_Nathan_Road_during_heavy_rain.jpg) | Benlisquare | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| [2020-02-17 Boira a la carretera 06.jpg](https://commons.wikimedia.org/wiki/File:2020-02-17_Boira_a_la_carretera_06.jpg) | Pacopac | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| [No. 87b, Sintra (Portugal), page 254, "1000 Places To See Before You Die." (479949500).jpg](https://commons.wikimedia.org/wiki/File:No._87b,_Sintra_%28Portugal%29,_page_254,_%221000_Places_To_See_Before_You_Die.%22_%28479949500%29.jpg) | Bruce Tuten from Savannah, Georgia, United States | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| [MAN EL 293 Lion´s City LE, Brno, terminál Nemocnice Bohunice.jpg](https://commons.wikimedia.org/wiki/File:MAN_EL_293_Lion%C2%B4s_City_LE,_Brno,_termin%C3%A1l_Nemocnice_Bohunice.jpg) | Michal Gregor | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| [Dog during snowfall (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Dog_during_snowfall_%28Unsplash%29.jpg) | Wil Stewart wilstewart3 | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) |

Ảnh CC BY và CC BY-SA khi đưa vào báo cáo hay slide phải ghi tác giả, giấy phép và việc đã chỉnh sửa (khôi phục bằng CPLIR).
