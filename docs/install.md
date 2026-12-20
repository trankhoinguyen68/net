# Cài và chạy Nét Studio

Dùng Python 3.12 bản 64-bit (có `venv` và `pip`) và Node.js 24 LTS
(có `npm`). Trên Debian/Ubuntu, nếu thiếu `venv`, cài gói `python3-venv`.
Cần Internet và vài GB trống cho lần cài đầu. Nếu muốn dùng CUDA hoặc
ROCm, xem phần GPU **trước khi chạy lần đầu**.

Mở terminal ở thư mục chứa `studio.py` trên Windows, macOS hoặc Linux:

```sh
python studio.py
```

Nếu máy dùng lệnh `python3` hoặc `py -3.12`, thay `python` bằng lệnh đó.
Studio tạo hoặc dùng lại `.venv`, cài `requirements.txt`, chạy `npm ci`
và `npm run build` trong `web/`, rồi chạy `python -m net` bằng Python
của `.venv`. Khi `/api/health` báo sẵn sàng, trình duyệt mở
<http://127.0.0.1:8787/>. Nếu không tự mở, dùng địa chỉ in trong terminal.
Dừng bằng **Ctrl+C**.

## Chạy lại và cập nhật

- Chạy lại `python studio.py` kể cả khi ngoại tuyến. Giữ `.venv/` và
  `web/dist/` sau khi cài thành công. Không cần npm, `node_modules` hoặc
  cài lại thư viện. Tải sẵn trọng số cần dùng từ Shop khi còn mạng.
- `python studio.py --no-browser`: chỉ chạy máy chủ.
- `python studio.py --build-only`: chuẩn bị môi trường và luôn biên dịch
  lại giao diện, không mở máy chủ. Dùng sau khi sửa giao diện.
- `python studio.py --refresh`: cập nhật các gói Python theo `requirements.txt`
  (giữ cặp PyTorch đã cài), chạy lại `npm ci` theo lockfile, biên dịch và
  mở Studio. Dùng khi đổi phiên bản mã nguồn hoặc cần sửa môi trường.
  Thêm `--build-only` nếu chỉ muốn cài. Hai chế độ này cần Node.js và mạng.

Studio không tự cập nhật mã nguồn hay triển khai lên máy khác.
Dữ liệu nằm ở `data/` (đổi bằng `NET_DATA`). Trình khởi chạy mặc định chỉ
nghe trên máy này; đổi cổng bằng `NET_PORT`. Ví dụ: `$env:NET_PORT='8790'`
trong PowerShell hoặc `export NET_PORT=8790` trên macOS/Linux trước khi chạy.
Chỉ đặt `NET_HOST=0.0.0.0` nếu muốn phục vụ trong mạng LAN tin cậy.

## CPU và GPU

- **Windows/Linux:** nếu chưa cài PyTorch, Studio đọc phiên bản CUDA mà
  trình điều khiển báo qua `nvidia-smi` và chọn bản phù hợp trong các
  wheel `cu128`, `cu126`, `cu124`, `cu118`. Nếu không phát hiện được hoặc
  trình điều khiển quá cũ, Studio chọn CPU. Để bỏ qua bước dò NVIDIA,
  chạy `python studio.py --cpu` lần đầu. Cờ này không thay wheel đã cài.
- **Apple Silicon:** dùng wheel mặc định của PyTorch, có MPS nếu hệ thống hỗ trợ.
- **Tự chọn CUDA/ROCm:** nếu GPU cần phiên bản khác, dùng cặp `torch` và
  `torchvision` tương thích với nhau,
  trình điều khiển và `requirements.txt` trong `.venv` của dự án. Studio
  không dùng các gói cài toàn hệ thống hoặc ở môi trường khác.

Nếu chưa có `.venv`, tạo bằng `python -m venv .venv`. Kích hoạt bằng
`.\.venv\Scripts\Activate.ps1` trong PowerShell hoặc `source .venv/bin/activate`
trên macOS/Linux. Chọn lệnh pip tại [PyTorch](https://pytorch.org/get-started/locally/)
theo hệ điều hành và GPU. Dùng `python -m pip` thay cho `pip` trong lệnh đó,
rồi chạy `python studio.py`. Nếu đã có wheel CPU, gỡ cặp cũ trong `.venv`
bằng `python -m pip uninstall torch torchvision` trước khi cài cặp mới.
Nếu bộ giải phụ thuộc báo xung đột, chọn lại phiên bản tương thích;
Studio không tự đổi wheel tăng tốc sang CPU.

## Kiểm thử

Sau `python studio.py --build-only`, kích hoạt `.venv` như trên rồi chạy:

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```
