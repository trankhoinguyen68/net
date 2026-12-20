# Đưa mô hình MCU lên thiết bị

Trong Thư viện, chọn **bản đã train** của MCU Pico hoặc Nano → Đóng gói →
**MCU · C/C++**. Bản khởi tạo từ Shop chỉ dùng để thử luồng tích hợp.
API `POST /api/packages` nhận `format: "mcu"` với cùng các trường `model_id`,
`imgsz`, `include_labels`. Với họ MCU, máy chủ luôn dùng kích thước gốc
cho cả gói MCU, ONNX và gói Nét, kể cả khi ứng dụng cũ gửi `imgsz: 640`.
PyTorch vẫn xuất nguyên checkpoint.

| Kiến trúc | RGB | Đầu ra | RAM cho ảnh + vùng làm việc + logits (byte, C lớp) |
| --- | --- | --- | ---: |
| Classify Pico | 96 × 96 | C | 285696 + 4C |
| Classify Nano | 96 × 96 | C | 433152 + 4C |
| Detect Pico | 96 × 96 | C × 12 × 12 | 285696 + 576C |
| Detect Nano | 160 × 160 | C × 20 × 20 | 1203200 + 1600C |

## Chạy thử

Giải nén `.mcu.zip`. Trên máy có trình biên dịch C99:

```sh
cc -std=c99 -O2 example.c -lm -o example
./example
```

`example.c` in logits cho ảnh tổng hợp. Khi tích hợp firmware, include
`net_model.h` trong một đơn vị biên dịch C hoặc C++ và dùng `int`, `float`
32 bit. Không cần Python, PyTorch hoặc cấp phát heap trên thiết bị.

```c
#include "net_model.h"
static uint8_t rgb[NET_INPUT_BYTES];
static float work[NET_WORK_FLOATS], logits[NET_OUTPUT_FLOATS];

void infer_frame(void) {
    /* Điền rgb bằng ảnh camera đã resize trước khi gọi. */
    net_predict(rgb, work, logits);
}
```

Resize thẳng về `NET_SIZE × NET_SIZE`, RGB888 từng điểm ảnh theo hàng,
không thêm viền. Hàm đổi sang CHW và chia 255. ONNX nhận trực tiếp
`float32 [1,3,H,W]` trong [0,1]. Không chuẩn hóa ImageNet.

- Phân loại: lấy chỉ số logit lớn nhất hoặc softmax trên các lớp.
- Phát hiện: với `G = NET_GRID`, lấy sigmoid của
  `logits[(c * G + y) * G + x]` cho từng lớp và ô. Tâm tương đối là
  `((x+0.5)/G, (y+0.5)/G)`, không có kích thước hộp dự đoán.
- Khi bật tên lớp, `net_labels[c]` và `labels.json` dùng cùng thứ tự UTF-8.
  Khi tắt, lưu ánh xạ chỉ số ở ứng dụng.

## Giới hạn

`card.json` ước tính RAM của ba bộ đệm và flash của các hằng số (con trỏ
32 bit). Chưa tính mã máy, căn chỉnh, stack, camera hay RTOS. Đặt bộ đệm
ngoài stack; có thể cần PSRAM. Kiểm tra linker map, độ trễ và độ chính xác
trên thiết bị thật. Kích thước ZIP không phải dung lượng firmware.

Trọng số Conv/Linear được lượng tử hóa INT8 đối xứng theo từng kênh đầu ra.
Tích lũy, activation, bias và GroupNorm dùng FP32. GroupNorm tính lại thống kê
theo từng ảnh nên không thể gộp như BatchNorm cố định. Đây là mã C tham chiếu,
không phải suy luận thuần số nguyên hay tệp TFLite Micro; chưa kiểm thử trên bo mạch.

`python -m unittest discover -s tests -p test_mcu_export.py -v` đối chiếu ONNX
với PyTorch. Nếu có `cc`, `gcc`, `clang` hoặc `zig` trên PATH, bài kiểm thử
còn biên dịch và chạy ví dụ trên máy tính cho cả bốn kiến trúc, đối chiếu
logits với PyTorch trước và sau khi lượng tử hóa trọng số. Hãy kiểm tra lại
với ảnh đại diện của bài toán thực tế.
