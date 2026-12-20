# Đo độ trễ suy luận cục bộ

Chạy từ thư mục dự án trong môi trường Python đã cài các gói của Nét:

```sh
python -m net.benchmark --tiny --device cpu --runs 50
python -m net.benchmark --model yolov8n --image sample.jpg --runs 100
```

`--tiny` chạy cả `mcu-cls-pico` và `mcu-det-pico` với checkpoint khởi tạo
tạm thời, không tải weight hay sửa thư viện. Đây là phép đo tốc độ trên máy
chạy Python, không đánh giá độ chính xác hay tốc độ trên vi điều khiển.

`--model` nhận ID mô hình đã cài hoặc đã huấn luyện. Dùng cùng `NET_DATA`
với ứng dụng (mặc định `./data`). Nếu bỏ `--device`, Nét tự chọn CUDA/ROCm,
MPS hoặc CPU. Nếu bỏ `--image`, đầu vào là ảnh RGB đơn sắc 640×480;
nên dùng ảnh thực tế khi so sánh các bộ phát hiện vật thể.

Kết quả JSON có một bản ghi cho mỗi mô hình:

- `cold_ms`: lần dự đoán đầu tiên, gồm nạp checkpoint và khởi động mô hình.
- `warm_median_ms`, `warm_mean_ms`, `warm_p95_ms`: trung vị, trung bình và
  phân vị 95 (làm tròn thứ hạng lên) của `--runs` lần tiếp theo, mặc định 30.

Mỗi lần đo gồm tiền xử lý, suy luận và hậu xử lý cho một ảnh, có đồng bộ
GPU. Không tính khởi động Python, đọc ảnh, tra cứu thư viện hoặc HTTP.
Chạy lại lệnh trong tiến trình mới để đo lại lần đầu; bộ nhớ đệm của hệ
điều hành vẫn có thể giữ file. Khi so sánh, dùng cùng ảnh, thiết bị và số
lần chạy, không chạy huấn luyện song song.
