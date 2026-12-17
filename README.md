# Nét Studio

**Nét Studio** là studio thị giác chạy trên máy của bạn. Bạn dùng nó để huấn luyện, thử và phục vụ mô hình YOLO cùng mô hình phân loại. Một tiến trình Python mở giao diện React và API trong mạng LAN. Wordmark ngắn vẫn là **Nét**, với **Studio** đứng cạnh.

Studio chạy trên Windows, macOS và Linux. Khi chọn thiết bị, Nét Studio lấy **CUDA** trước, rồi **Apple MPS**, rồi **CPU**. Máy không có GPU vẫn train và suy luận trên CPU.

Ứng dụng đang được ghép. `main` hiện là trang này. Giao diện, engine và hai màn suy luận mới nằm ở các pull request đang mở bên dưới. Ảnh chụp giao diện thật; nhiều tấm còn huy hiệu **Xem trước** vì lúc chụp engine chưa chạy. Catalog trên những tấm đó là dữ liệu bố cục, còn file weight nằm trên máy sau khi engine tải — kho mã không ship sẵn mọi weight trong Shop.

## Shop, Train, Thử, Dữ liệu, Đóng gói, API LAN

**Shop.** Xem và chọn mô hình phát hiện hoặc phân loại. Engine đang chạy thì danh sách lấy từ API. Engine tắt thì Shop giữ bố cục bằng bản xem trước (huy hiệu **Xem trước**). Dấu “Đã cài” trên bản đó chỉ để xem lưới, không có nghĩa weight đã có trong repo. Engine đang viết train và phục vụ YOLO cùng MobileNet; các họ khác trên Shop xem trước (Faster R-CNN, SSD, ViT, …) là catalog giao diện, chưa phải weight đã giao.

**Train.** Chọn mô hình nền, dataset trên máy, preset Nhanh hoặc Chuẩn, rồi huấn luyện. Có chế độ tham số nâng cao (epoch, batch, kích thước ảnh, learning rate).

**Thử.** Thả một ảnh và chạy mô hình đang có trong thư viện. Kết quả là hộp phát hiện hoặc thanh lớp phân loại.

**Dữ liệu.** Gắn nhãn bằng tay. Ảnh phân loại gán một lớp. Ảnh phát hiện vẽ hộp. Dataset mẫu đi cùng engine để thử preset; dữ liệu của bạn ở trên máy.

**Đóng gói.** Xuất mô hình đã train ra ONNX, file PyTorch (`.pt`), hoặc gói Nét (zip: weight, tên lớp, card). Kích thước ảnh và việc kèm tên lớp chọn trên màn này.

**API LAN.** Lệnh `python -m net` mở cổng **8787** (đổi bằng `NET_PORT`), mặc định nghe trên `0.0.0.0` (`NET_HOST`). Máy khác trong mạng gọi `/v1/models` và `/v1/infer` bằng token sinh trên máy chạy studio. Giao diện dùng `/api/...` trên cùng tiến trình: sức khỏe, catalog, thư viện, dataset, train, suy luận, đóng gói.

Thư viện giữ mô hình tải từ Shop hoặc vừa train xong. Dự án gom dataset và việc liên quan. **So sánh** (hai mô hình, một ảnh) và **Hàng loạt** (một mô hình, nhiều ảnh) nằm ở pull request giao diện thứ ba.

## Ảnh

Năm ảnh dưới là giao diện thật. Cả năm đều hiện **Engine chưa chạy** và huy hiệu **Xem trước**: engine không trả catalog lúc chụp, nên Shop, Thư viện, Train, Dữ liệu và Đóng gói đang hiện dữ liệu xem trước.

### Shop

![Shop lọc họ SSD, huy hiệu Xem trước vì engine chưa chạy](docs/shop.png)

Họ SSD trong bản xem trước. Dòng trạng thái góc trên ghi engine chưa chạy.

### Thư viện

![Thư viện detect ở chế độ xem trước, engine chưa chạy](docs/library.png)

Lưới mô hình detect (YOLO, RT-DETR, Faster R-CNN, SSD, …) lúc engine tắt. Đây là xem trước, không phải bộ weight đã commit.

### Train

![Màn Train với YOLOv8n, chế độ xem trước, engine chưa chạy](docs/train.png)

Cấu hình train YOLOv8n trên dataset mẫu. Cột phải ghi chưa sẵn sàng vì engine chưa chạy.

### Dữ liệu

![Màn gắn nhãn tay, huy hiệu Xem trước vì engine chưa chạy](docs/dataset.png)

Gắn nhãn bằng tay trên dataset demo. Huy hiệu vẫn là Xem trước.

### Đóng gói

![Đóng gói ONNX, PyTorch hoặc gói Nét; kết quả ghi rõ không có weight thật](docs/package.png)

Ba định dạng: ONNX, PyTorch, gói Nét. Dòng kết quả ghi đây là xem trước và không có file weight thật.

## Pull request đang mở

- [Giao diện web (React + Vite)](https://github.com/trankhoinguyen68/net/pull/1) — Shop, Train, Thử, Dữ liệu, Đóng gói, API, Thư viện, Dự án. Wordmark **Nét Studio**.
- [Engine: train, gắn nhãn và đóng gói](https://github.com/trankhoinguyen68/net/pull/2) — `python -m net`, catalog YOLO và MobileNet, API LAN, xuất ONNX / `.pt` / gói Nét. Preset mẫu đã chạy trên CPU; xuất ONNX của MobileNet và YOLOv8n đã thử trên máy đó.
- [So sánh và Hàng loạt](https://github.com/trankhoinguyen68/net/pull/3) — hai màn suy luận trên cùng shell giao diện.

Gói Python giữ tên `net`. Thư mục mã là `net/`. Phụ thuộc (PyTorch, torchvision, Ultralytics, FastAPI) nằm trong `requirements.txt` của pull request engine. Máy NVIDIA cài wheel CUDA của PyTorch; Apple Silicon dùng wheel mặc định để có MPS.

Weight (`*.pt`, `*.pth`, `*.onnx`), thư mục `data/` và `web/node_modules/` ở máy đang chạy, không đưa vào kho.

## English

Nét Studio is a local vision studio for training, trying, and serving YOLO and classification models. One Python process (`python -m net`, package name `net`) serves the React app and a LAN API on port 8787. It runs on Windows, macOS, and Linux, and selects CUDA, then Apple MPS, then CPU. Shop, Train, Thử, hand labeling (Dữ liệu), packaging (Đóng gói), and the LAN API are in progress on the open pull requests above. The screenshots are real UI captures; they still say “Xem trước” because the engine was down, so those grids are preview data rather than weights shipped in this repository.
