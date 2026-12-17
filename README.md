# Segmentation Lab

So sánh sáu phương pháp phân đoạn ảnh da liễu trên máy cá nhân. Tải ảnh RGB lên, xem vùng dự đoán, đối chiếu từng pixel với nhãn tham chiếu và xuất mặt nạ PNG ở kích thước gốc.

[Chạy thử](#quick-start) · [Kết quả](#kết-quả) · [Dữ liệu và trọng số](docs/reproduction.md) · [Thí nghiệm](docs/experiments-completion.md) · [Kiểm thử](#kiểm-thử)

<p align="center">
  <img src="docs/assets/segmentation-lab.png" width="510" alt="Giao diện Segmentation Lab hiển thị lớp phủ xanh của LAB–Otsu trên ảnh soi da ISIC_0012643">
</p>

*LAB–Otsu trên [ảnh mẫu ISIC_0012643](examples/ISIC_0012643.jpg). Vùng xanh là dự đoán của thuật toán. Bạn có thể chạy lại ví dụ này trên CPU mà không cần tải trọng số.*

## Quick start

Cần **Python 3.11 trở lên**. Mở terminal tại thư mục chứa README. Giao diện dùng HTML, CSS và JavaScript thuần, không cần cài Node.js để chạy ứng dụng.

Nếu bắt đầu từ GitHub, tải mã nguồn hoặc chạy lệnh sau.

```bash
git clone https://github.com/Whats-up-pro/cs406-segmentation-lab.git
cd cs406-segmentation-lab
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

<details>
<summary>Linux và macOS</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

</details>

1. Mở [ứng dụng](http://127.0.0.1:8000), chọn **Tải ảnh lên** và mở `examples/ISIC_0012643.jpg`.
2. Giữ **Baseline · LAB + Otsu**, bấm **Chạy phân đoạn** rồi chuyển giữa **Ảnh gốc**, **Lớp phủ** và **Mask**.
3. Chọn **Tải mask PNG**. Kết quả là ảnh đen trắng **1.024 × 768 pixel**, vùng dự đoán chiếm 21,2% diện tích. Ảnh tải lên không có nhãn nên ô Dice và IoU hiển thị dấu gạch ngang.

Khi đã có môi trường, chạy lại bằng `.\start.ps1` trên Windows. Xem [hướng dẫn cài mô hình và huấn luyện](docs/reproduction.md) để bật thêm phương pháp.

<details>
<summary>Thử API từ cửa sổ PowerShell thứ hai</summary>

```powershell
$uri = 'http://127.0.0.1:8000/api/predict?method=baseline'
$result = Invoke-RestMethod -Method Post -Uri $uri -InFile 'examples/ISIC_0012643.jpg' -ContentType 'image/jpeg'
$result | Select-Object method, width, height, coverage, metrics
```

Gửi trực tiếp nội dung ảnh trong thân yêu cầu. Trường `mask` là PNG mã hóa theo dạng Data URL, `coverage` là phần trăm diện tích dự đoán. Với ảnh có nhãn trong bộ dữ liệu, truyền `split=test&sample_id=IMG_ENC00001_00001&annotation=consensus` thay cho nội dung ảnh. [OpenAPI](http://127.0.0.1:8000/docs) mô tả các lựa chọn khác.

</details>

## Kết quả

**Compact U-Net đạt Dice 61,43% trên 295 ảnh nội bộ**, cao hơn LAB–Otsu 17,07 điểm phần trăm. Trên 100 ảnh soi da ISIC, Compact thấp hơn 1,84 điểm. Khoảng bootstrap 95% trên ISIC từ −5,58 đến +1,88 điểm chứa 0, nên chưa đủ bằng chứng để kết luận phương pháp nào tốt hơn trên nguồn ảnh này.

| Phương pháp | Cách tạo dự đoán | Dice nội bộ | IoU nội bộ | Dice ISIC | IoU ISIC |
| --- | --- | ---: | ---: | ---: | ---: |
| LAB–Otsu | Ngưỡng màu và hình thái học | 44,35% | 33,99% | 69,05% | 57,74% |
| Logistic theo pixel | 10 đặc trưng màu và kết cấu | 34,16% | 24,95% | 40,92% | 28,73% |
| EGE-UNet | Học từ đầu | 55,11% | 42,80% | 52,78% | 40,47% |
| U-Net 2015 | Học từ đầu | 46,09% | 34,91% | 31,51% | 21,43% |
| **Compact U-Net** | **Cấu hình chính, seed 406** | **61,43%** | **49,19%** | **67,22%** | **54,88%** |
| TransUNet R50–ViT-B/16 | Trọng số tham khảo | 74,55% | 64,36% | 77,79% | 66,48% |

Mỗi ảnh có trọng số bằng nhau. Nhóm chấm ở **256 × 256** và tính chênh lệch trước khi làm tròn. Với nhiều bản chú thích, một pixel thuộc vùng đích khi hơn nửa số bản chọn nó. Demo chấm ở độ phân giải gốc. Lịch sử huấn luyện của TransUNet chưa xác minh nên chênh lệch điểm không tách riêng tác động của kiến trúc.

[Điểm của 11 cấu hình đã chạy lại](docs/benchmarks/replay.json) · [Chi phí và F1 biên](docs/benchmarks/architectures.csv) · [So sánh ghép cặp nội bộ](docs/benchmarks/paired-local.csv) · [So sánh trên ISIC](docs/benchmarks/paired-isic.csv)

<details>
<summary>Ảnh chụp thí nghiệm và cách đọc các cấu hình Compact U-Net</summary>

![Bảng kết quả 295 ảnh với bốn tổ hợp hàm mất mát và tăng cường dữ liệu, ba seed của cấu hình chính và các đối chứng](docs/assets/experiments.png)

Nhóm chọn cấu hình chính trước đợt chấm lại. Tại seed 406, thêm soft Dice vào BCE làm Dice tăng 2,12 điểm khi giữ nguyên ảnh và 2,36 điểm khi bật tăng cường. Ba lượt chạy cấu hình đầy đủ ở seed 406, 407 và 408 cho trung bình 62,62%, độ lệch chuẩn mẫu 1,14 điểm. [Cấu hình thí nghiệm](config/experiments/compact_ablation.json) ghi các tổ hợp cần chạy.

</details>

## Tái lập

| Bạn muốn | Bắt đầu từ |
| --- | --- |
| Dùng dữ liệu và mô hình có sẵn | [Cấu trúc thư mục, trọng số và biến môi trường](docs/reproduction.md) |
| Huấn luyện và so sánh các kiến trúc | [Lệnh chạy từng bước](docs/reproduction.md#huấn-luyện-và-đánh-giá) hoặc [hướng dẫn Kaggle](docs/kaggle.md) |
| Hiểu cách chia tập và gộp nhãn | [Đối chiếu DermaVQA](docs/data-provenance-verified.md) và [quy tắc gán nhãn](docs/data-annotation.md) |
| Kiểm tra cách tính điểm | [Dice, IoU và F1 biên](backend/metrics.py), [bootstrap theo nhóm](scripts/analyze_completion.py) |
| Sửa ứng dụng | [API FastAPI](backend/main.py), [giao diện](frontend/), [kiểm thử](tests/) |

Bản mã nguồn có một ảnh mẫu. Bộ dữ liệu đầy đủ, các checkpoint và tài liệu bảo vệ được quản lý riêng. Gói đồ án có đủ tài nguyên cho phép [kiểm tra lại 4.345 dự đoán](scripts/verify_benchmark.py) trên CPU.

[Phạm vi kiểm chứng và giới hạn](docs/completion-status.md) · [Các phần nhóm triển khai](docs/project-contributions.md)

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-ml.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Các kiểm thử thông thường tạo dữ liệu tạm. [Hướng dẫn kiểm thử](docs/reproduction.md#kiểm-thử) có thêm cách chạy với trọng số thật và Chromium. [Phiên bản thư viện đã kiểm tra](requirements-windows-cpu-tested.txt) dành cho Windows x64 và Python 3.13.7.

## Nguồn và phạm vi sử dụng

Đồ án CS406, Xử lý ảnh và Ứng dụng. Nhóm dùng 2.179 ảnh huấn luyện, 157 ảnh xác thực và 295 ảnh kiểm tra nội bộ. Các ảnh kiểm tra này thuộc phần huấn luyện của nguồn DermaVQA và từng được khảo sát trước đợt so sánh. Điểm trong bảng là kết quả hồi cứu. Ứng dụng phục vụ nghiên cứu và học tập, chưa được thẩm định cho chẩn đoán.

Ảnh mẫu lấy từ [ISIC 2018 Task 1, validation](https://challenge.isic-archive.com/data/#2018) theo [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Tham khảo [DermaVQA-DAS](https://arxiv.org/abs/2512.24340), [tài nguyên MEDIQA-MAGIC](https://github.com/wyim/ImageCLEF-MAGIC-2025) và [ghi chú nguồn dữ liệu](docs/data-and-checkpoint.md). Mã tham khảo TransUNet có [thông báo tác quyền](third_party/TransUNet/NOTICE.md) và [giấy phép Apache 2.0](third_party/TransUNet/LICENSE) riêng. Cần đối chiếu điều kiện phân phối của từng bộ nhãn và trọng số trước khi chia sẻ.
