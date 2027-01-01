# CPLIR trên Android – Nhóm 22

App Android khôi phục ảnh chụp trong mưa, sương mù, tuyết bằng CPLIR, rồi so sánh kết quả nhận diện của YOLOv8n
(Detection và Segmentation) trước và sau khôi phục, có chấm mAP và đo tốc độ trong app. Mọi mô hình chạy ngay trên máy
bằng TFLite (LiteRT).

| Thư mục / file | Nội dung |
|---|---|
| `CplirApp/` | App Android (Kotlin, Jetpack Compose). Cách build: [CplirApp/README.md](CplirApp/README.md) |
| `model_conversion/` | Chuyển CPLIR và YOLOv8n sang TFLite, kiểm tra sai số, đánh giá trên ảnh thật |
| `cplir_arch.py`, `cplir_ref/` | Mã gốc của CPLIR, dùng để đối chiếu |
| [BAO_CAO_SO_LIEU.md](BAO_CAO_SO_LIEU.md) | Số liệu, kết quả kiểm thử và nguồn ảnh |

## Tải về

File mô hình `.tflite` nằm trong Git LFS, cần cài [Git LFS](https://git-lfs.com) trước khi clone:

```
git lfs install
git clone <địa chỉ repo>
```

Nếu file `cplir_256_fp32.tflite` chỉ vài trăm byte thì LFS chưa tải: chạy `git lfs pull`.

## Những gì không có trong repo

- **Ảnh WeatherBench** (dữ liệu không ghi giấy phép). App vẫn chạy bình thường nhưng thiếu 5 ảnh mẫu. Muốn có lại, tải tập test từ
  [WeatherBench](https://github.com/guanqiyuan/WeatherBench) rồi chép vào `CplirApp/app/src/main/assets/samples/`:

  | Ảnh gốc | Đổi tên thành |
  |---|---|
  | `haze/input/096.jpg` | `fog_car.jpg` |
  | `haze/input/081.jpg` | `fog_bike.jpg` |
  | `rain/input/331.jpg` | `rain_sign.jpg` |
  | `rain/input/269.jpg` | `rain_plant.jpg` |
  | `snow/input/426.jpg` | `snow_bike.jpg` |

  Tab mAP cũng cần 30 ảnh WeatherBench (nhãn đã có sẵn trong `labels.json`). Chép `<loại>/input/<số>.jpg` thành
  `CplirApp/app/src/main/assets/eval/<loại>_<số>.jpg`, ví dụ `haze/input/001.jpg` → `haze_001.jpg`; danh sách nằm trong
  `labels.json`. Thiếu ảnh nào thì app bỏ qua ảnh đó.

- **Checkpoint gốc** `CPLIR_Weatherbench.pth` và trọng số YOLOv8n `.pt`: chỉ cần khi muốn chuyển đổi lại mô hình.
  Link tải CPLIR có trong [cplir_readme.md](cplir_readme.md).
