# Nét Studio

Nét Studio chạy giao diện React và engine thị giác trên cùng máy. Bạn có thể gắn nhãn, huấn luyện, so sánh dự đoán, chạy hàng loạt và đóng gói mô hình mà không gửi ảnh lên dịch vụ bên ngoài.

## Chạy lần đầu

Cài Python 3.12 64-bit và Node.js 24 LTS (kèm npm). Từ thư mục chứa `studio.py`, chạy:

```sh
python studio.py
```

Lần đầu cần mạng để tạo `.venv`, cài thư viện và biên dịch giao diện. Trình duyệt mở [Studio trên máy này](http://127.0.0.1:8787/) khi engine sẵn sàng. Lần sau dùng lại lệnh trên, kể cả khi ngoại tuyến. Các mô hình học sẵn cần tải khi có mạng. Trọng số, dataset và lịch sử nằm trong `data/` (đổi qua `NET_DATA`).

Xem [hướng dẫn cài đặt](docs/install.md) để chọn CPU, CUDA, ROCm hoặc MPS, đổi cổng và cập nhật. Sau khi đổi mã nguồn, chạy `python studio.py --refresh` để cài lại phụ thuộc và build giao diện.

## Thử một vòng với MCU

1. Trong **Shop → MCU**, chọn **Classify Pico → Khởi tạo**. Mẫu khởi tạo trên máy có trọng số ngẫu nhiên, chưa học nhận diện.
2. Chọn **Train mô hình**, chọn dataset mẫu phân loại (`sample-classify`) và preset **Nhanh**. Kiểm tra ảnh 96 × 96, batch và số bước trong phần xem trước rồi bấm **Bắt đầu train**.
3. Khi hoàn tất, chọn **Thử với ảnh**, dùng ảnh mẫu và chạy suy luận. Mẫu nhỏ để kiểm tra quy trình, không đại diện cho độ chính xác trên ảnh thật.
4. Trong **Thư viện**, chọn **Đóng gói** ở bản vừa train. Tải gói MCU chứa `net_model.h`, `example.c`, thông số bộ nhớ và nhãn nếu bật. Có thể chọn ONNX, PyTorch hoặc gói Nét.

Classify Pico, Classify Nano và Detect Pico dùng 96 × 96; Detect Nano dùng 160 × 160. Detect dự đoán **tâm** theo ô, không học chiều rộng và chiều cao hộp. Mã C dùng trọng số INT8 và tính toán FP32, không phải TFLite Micro hay mô hình thuần INT8. Đọc [hướng dẫn TinyML](docs/tinyml.md) để tính RAM, biên dịch và kiểm tra trên bo mạch.

## Dùng dữ liệu riêng

- **Dữ liệu**: tạo từ ảnh hoặc nhập ZIP (thư mục lớp hoặc YOLO), mở lại, chỉnh nhãn và xuất ZIP. Dataset mẫu chỉ đọc; xuất rồi nhập lại nếu cần chỉnh sửa.
- **Shop và Thư viện**: chỉ mô hình có hỗ trợ huấn luyện mới xuất hiện trong Train. Thử, So sánh và Hàng loạt dùng trọng số đã cài hoặc đã train.
- **Train**: xem loss theo bước, accuracy của batch phân loại hoặc mAP kiểm định khi runner cung cấp. MCU và phân loại torchvision hỗ trợ tạm dừng sau batch. Chờ trạng thái **Tạm dừng** trước khi đóng Studio, sau đó tiếp tục từ lịch sử. YOLO và RT-DETR chưa hỗ trợ tạm dừng. Dừng đột ngột không bảo đảm có checkpoint.
- **API**: mặc định chỉ nghe tại `127.0.0.1:8787`. Trang API có nút sao chép token và ví dụ gọi `/v1/models`, `/v1/infer`. Chỉ đặt `NET_HOST=0.0.0.0` để chia sẻ API trong mạng tin cậy; không mở cổng trực tiếp ra Internet.

## Phát triển và kiểm thử

Chạy `python studio.py --build-only`, kích hoạt `.venv` rồi chạy:

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m net.benchmark --tiny --device cpu
python -m net
```

Xem [cách đọc benchmark](docs/benchmark.md). Cần `cc`, `gcc`, `clang` hoặc `zig` để chạy bài kiểm thử biên dịch C. Để phát triển riêng giao diện, chạy `npm ci` rồi `npm run dev` trong `web/`. Chế độ xem trước khi thiếu engine chỉ dành cho máy chủ phát triển; bản build chính thức báo mất kết nối.
