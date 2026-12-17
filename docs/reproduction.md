# Tái lập thí nghiệm

Hướng dẫn chạy sáu phương pháp, huấn luyện lại các mô hình và đối chiếu từng mặt nạ trên 295 ảnh nội bộ và 100 ảnh ISIC.

## Quick start

Các lệnh bên dưới dùng PowerShell tại thư mục gốc. Sau khi [cài ứng dụng](../README.md#quick-start), cài thêm PyTorch bằng `.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt`.

**Nếu đã giải nén gói đầy đủ**, chạy ứng dụng ngay ở thư mục chứa `start.ps1`. Bộ ảnh và trọng số TransUNet nằm trong `data/`. Thư mục `results/` chứa các mô hình đã học cùng kết quả thí nghiệm. Để đối chiếu bản đã lưu, chuyển tới [kiểm tra dự đoán](#kiểm-tra-dự-đoán). Khi muốn huấn luyện lại, dùng một thư mục mã nguồn sạch để các lệnh bên dưới không trùng đầu ra cũ.

<details>
<summary>Cài ngoại tuyến với gói đầy đủ trên Windows x64 và Python 3.13</summary>

Mở PowerShell ở thư mục có `start.ps1`. Dùng Python 3.13 x64 như môi trường đã kiểm thử. Thư mục `offline-wheels` có sẵn 47 gói, gồm cả PyTorch bản CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links offline-wheels -r requirements-windows-cpu-tested.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Lệnh `pip check` cần trả về `No broken requirements found.` Khi hiện dòng `Uvicorn running on http://127.0.0.1:8000`, mở [Segmentation Lab](http://127.0.0.1:8000). Tập Test có 295 ảnh, chọn được cả sáu phương pháp.

Bộ cài này dành cho ứng dụng và kiểm thử Python. Trình duyệt Chromium của Playwright được cài riêng khi cần kiểm thử giao diện.

</details>

## Dữ liệu và trọng số

Nguồn tham khảo gồm [DermaVQA](https://github.com/velvinnn/DermaVQA), [DermaVQA-DAS / MEDIQA-MAGIC 2025](https://www.imageclef.org/2025/medical/mediqa) và [tài nguyên, mã đánh giá năm 2025](https://github.com/wyim/ImageCLEF-MAGIC-2025). Chi tiết về phiên bản dữ liệu và nguồn gốc trọng số nằm trong [ghi chú nguồn](data-and-checkpoint.md). Lấy bản dữ liệu đã chuẩn bị từ người cung cấp tài nguyên đồ án, sau đó đặt vào cấu trúc sau:

```text
data/
  imagesTrain/       labelsTrain/
  imagesValid/       labelsValid/
  imagesTest/        labelsTest/
  TransUNet_R50_ViT_B_16_all_best_model.pth
```

Ảnh train/validation ghép với mask TIFF theo cùng tên gốc. Nhãn test có hậu tố `_mask_annN`; ứng dụng hỗ trợ từng annotation hoặc mặt nạ đồng thuận theo đa số nghiêm ngặt, hòa phiếu là nền. Pixel khác 0 được hiểu là foreground.

Để dùng TransUNet, cài thêm PyTorch:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

Checkpoint tham khảo có kích thước **421.301.094 byte**; thông tin kiểm chứng nằm trong [manifest mô hình](../models/transunet-checkpoint.json). Tải từ [GitHub Releases](https://github.com/Whats-up-pro/cs406-segmentation-lab/releases/tag/checkpoint-v1) bằng GitHub CLI:

```powershell
New-Item -ItemType Directory -Force -Path data | Out-Null
gh release download checkpoint-v1 --repo Whats-up-pro/cs406-segmentation-lab --pattern TransUNet_R50_ViT_B_16_all_best_model.pth --dir data
Get-FileHash -Algorithm SHA256 data/TransUNet_R50_ViT_B_16_all_best_model.pth
```

SHA-256 cần khớp `6df81c63fab9936d8d90e79bfea0264c11516e82d981c70ab62c89758793a508`. Có thể dùng biến môi trường `TRANSUNET_CHECKPOINT` để chỉ định đường dẫn khác. `TRANSUNET_DEVICE` nhận `auto`, `cpu` hoặc `cuda`; `TRANSUNET_CPU_THREADS` mặc định là 4.

Logistic pixel dùng model tại `results/pixel_classifier/model.json`. Tạo model bằng lệnh huấn luyện bên dưới, hoặc lấy model đã học từ người cung cấp tài nguyên. Khi chưa có trọng số, chọn LAB–Otsu trong demo.

Có thể dùng dữ liệu và kết quả ở thư mục khác mà không sao chép vào repo:

```powershell
$env:SEGMENTATION_DATA_DIR = 'D:\duong-dan\Project\data'
$env:SEGMENTATION_RESULTS_DIR = 'D:\duong-dan\Project\results'
$env:SEGMENTATION_DELIVERABLES_DIR = 'D:\duong-dan\Project\deliverables'
$env:PIXEL_MODEL_PATH = 'D:\duong-dan\Project\results\pixel_classifier\model.json'
$env:COMPACT_CHECKPOINT = 'D:\duong-dan\Project\results\completion\compact-final\bce_dice_aug_s406\best.pth'
```

Compact U-Net chỉ xuất hiện như một lựa chọn chạy được khi trọng số khớp SHA-256 trong `frozen-selection.json` nằm cùng thư mục. Ngưỡng mặc định lấy từ validation của lần huấn luyện đó.

Nếu dùng ứng dụng với gói nộp ở vị trí khác, chỉ cần đặt ba biến `SEGMENTATION_*`. Các biến cho từng checkpoint có độ ưu tiên cao hơn. Đây là thiết lập cho máy chủ demo. Các lệnh huấn luyện và chấm bên dưới dùng thư mục của chính lệnh. EGE-UNet và U-Net 2015 lần lượt đọc `results/architecture-comparison/ege_unet/` và `results/architecture-comparison/unet2015/`. Mỗi thư mục phải có `config.json`, `best.pth` và `frozen-selection.json` khớp nhau.

Để thử bộ ảnh nội bộ, chọn tập Test, tìm `IMG_ENC00001_00001`, giữ nhãn Đồng thuận và chọn Compact U-Net. Ở ngưỡng 0,40, giao diện hiển thị Dice 71,8%, IoU 56,0% và xuất mặt nạ 1.944 × 2.541. Chế độ **Sai khác** dùng xanh ngọc cho vùng đúng, đỏ cho vùng thừa và lam cho vùng bỏ sót.

## Huấn luyện và đánh giá

Chạy từ thư mục repo sau khi chuẩn bị dữ liệu:

```powershell
.venv\Scripts\python.exe -m scripts.eda --data-dir data --output results/eda
.venv\Scripts\python.exe -m scripts.train_pixel_model --data-dir data --output results/pixel_classifier --epochs 2 --seed 406
.venv\Scripts\python.exe -m scripts.evaluate --data-dir data --method both --split test --normalization unit --per-annotation --output results/comparison_test
New-Item -ItemType Directory -Force -Path docs | Out-Null
.venv\Scripts\python.exe -m scripts.analyze_results --output results/analysis
```

EDA và đánh giá xuất JSON, CSV và hình vào `results/`; giao diện đọc các kết quả khi chúng có sẵn. Huấn luyện Logistic chỉ dùng train để cập nhật hệ số và validation để chọn ngưỡng trước khi đánh giá test. Chọn thư mục output mới khi chạy lại huấn luyện vì script từ chối ghi đè run cũ.

CLI fine-tuning TransUNet tách riêng khỏi inference:

```powershell
.venv\Scripts\python.exe -m scripts.train --data-dir data --output results/transunet_finetune --epochs 10 --batch-size 2 --normalization unit --device auto --seed 406
```

Lệnh này khởi tạo một thí nghiệm mới từ checkpoint được cung cấp; không mô tả một lần fine-tuning đầy đủ đã hoàn tất. Huấn luyện toàn bộ mạng cần đủ bộ nhớ; xem `--help` cho chế độ `--trainable head` và các giới hạn số batch.

`scripts/audit_data.py` kiểm kê tên file, split và archive gốc; mặc định tìm `xulyanhungdung.zip` tại thư mục repo. Chỉ dùng bước đối chiếu archive khi có tệp này.

## Thí nghiệm Compact U-Net và Kaggle

Mô hình gọn được khởi tạo ngẫu nhiên, tách biệt với checkpoint TransUNet được cung cấp. [Giao thức cố định](../config/experiments/compact_ablation.json) gồm bốn tổ hợp loss × augmentation ở seed 406 và tổ hợp BCE + Dice + augmentation ở seed 407, 408. Mỗi run chạy đủ 20 epoch; train cập nhật trọng số, validation chọn checkpoint và ngưỡng. Chuỗi RGB dùng chung là bilinear về 256 rồi về 128; nhãn dùng nearest neighbor. Test cục bộ đã được xem trước đợt mở rộng này, nên kết quả là benchmark hồi cứu có cấu hình đóng băng.

[Hướng dẫn Kaggle](kaggle.md) cung cấp notebook GPU và cách tạo gói dữ liệu riêng tư. Notebook và mã huấn luyện đã có kiểm thử; lịch sử, trọng số và chỉ số của một run chỉ được coi là kết quả sau khi run thực sự hoàn tất.

```powershell
.venv\Scripts\python.exe -m scripts.audit_leakage --data-dir data --output results/completion/leakage
.venv\Scripts\python.exe -m scripts.run_compact_experiments --data-dir data --cache-dir results/completion/compact-cache --output results/completion/compact-final --device cpu --epochs 20
.venv\Scripts\python.exe -m scripts.evaluate_completion --data-dir data --runs-dir results/completion/compact-final --cache-dir results/completion/compact-cache --pixel-model results/pixel_classifier/model.json --output results/completion/evaluation-local --reference-checkpoint data/TransUNet_R50_ViT_B_16_all_best_model.pth --device cpu
.venv\Scripts\python.exe -m scripts.analyze_completion --evaluation-dir results/completion/evaluation-local --runs-dir results/completion/compact-final --output results/completion/analysis-local
.venv\Scripts\python.exe -m scripts.render_completion_cases --evaluation-dir results/completion/evaluation-local --data-dir data --output results/completion/cases-local
```

Đánh giá kiểm tra manifest, lịch sử và hash trước khi mở tập test. Phân tích xuất macro/micro từ evaluator, khoảng tin cậy bootstrap ghép cặp theo encounter, ablation, biến thiên giữa seed, đường học và các ca lỗi cần xem ảnh. Encounter trong tên file chưa được xác nhận là mã bệnh nhân. [Đối chiếu nguồn đã xác minh](data-provenance-verified.md) giải thích sự khác nhau giữa dữ liệu cục bộ, DermaVQA 2024 và DermaVQA-DAS 2025.

## Đối chiếu trên ISIC và so sánh kiến trúc

Tải hai tệp [ảnh](https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip) và [nhãn](https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip) của [ISIC 2018 Task 1 validation](https://challenge.isic-archive.com/data/#2018) vào `data_external/isic2018_validation/raw/`. Giữ nguyên tên ZIP. Trình chuẩn bị kiểm tra cặp ảnh và nhãn, tạo bản kê cùng thư mục `imagesTest` và `labelsTest`. Không học hay chọn ngưỡng trên ISIC.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.prepare_external
& $py -m scripts.evaluate_completion --data-dir data_external/isic2018_validation --runs-dir results/completion/compact-final --cache-dir results/completion/compact-cache --pixel-model results/pixel_classifier/model.json --reference-checkpoint data/TransUNet_R50_ViT_B_16_all_best_model.pth --output results/completion/evaluation-isic --device cpu
& $py -m scripts.analyze_completion --evaluation-dir results/completion/evaluation-isic --runs-dir results/completion/compact-final --output results/completion/analysis-isic
```

Hai mạng bổ sung dùng cùng bộ nhớ đệm 128 × 128 của Compact. Lệnh U-Net 2015 dưới đây cần PyTorch có CUDA. Chạy trên CPU với `--device cpu` sẽ đổi độ chính xác số và thời gian huấn luyện so với thí nghiệm AMP. Các lệnh đánh giá kiểm tra danh mục ảnh của cả hai nguồn. Với kết quả đã lưu, chương trình kiểm tra lại CSV rồi dùng lại kết quả.

```powershell
& $py -m scripts.train_architecture ege_unet --device cpu --threads 4 --microbatch 16
& $py -m scripts.train_architecture unet2015 --device cuda --microbatch 2
& $py -m scripts.evaluate_architecture ege_unet
& $py -m scripts.evaluate_architecture unet2015
& $py -m scripts.profile_architectures --latency --threads 4
& $py -m scripts.summarize_architectures
```

[So sánh chi phí](benchmarks/architectures.csv) giữ cùng vùng đầu ra 224 × 224 ở các cột `common_*`. Cột `native_*` dùng kích thước của từng mạng khi chấm. Một MAC tính bằng hai FLOPs. Các phép chuẩn hóa, nội suy và xử lý theo phần tử nằm ngoài bộ đếm. Độ trễ đo một lượt truyền thuận FP32 trên CPU Ryzen 7 6800H, bốn luồng, batch 1, lấy trung vị 20 lần sau 5 lần làm nóng. [U-Net](https://arxiv.org/abs/1505.04597) dùng đệm phản chiếu trước các tích chập valid. [EGE-UNet](https://arxiv.org/abs/2307.08473) dùng giám sát phụ. Xem [mã kiến trúc](../backend/comparison_models.py).

## Kiểm tra dự đoán

Chạy từ bản đã giải nén đầy đủ. Lệnh đầu chỉ suy luận một ảnh mỗi tập sau khi xác minh danh mục đầu vào. Lệnh thứ hai chạy 11 cấu hình trên cả 395 ảnh. Dùng tên tệp mới nếu chạy lại.

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_benchmark --limit 1 --output output/check-one.json
.\.venv\Scripts\python.exe -m scripts.verify_benchmark --output output/check-all.json
```

Trường `mismatches` rỗng trên mỗi tập nghĩa là mọi mặt nạ trùng từng pixel với PNG lưu trước đó và sai số tối đa của sáu chỉ số so với CSV không quá 10⁻⁹. [Kết quả đối chiếu](benchmarks/replay.json) gồm sáu lượt Compact, hai mạng bổ sung và ba đối chứng. Kết quả kiểm tra chỉ xác nhận quá trình suy luận và tính điểm. Việc tái huấn luyện có thể cho trọng số khác.

## Kiểm thử

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-ml.txt
.venv\Scripts\python.exe -m pytest -q
```

Các test thông thường tạo dữ liệu giả trong thư mục tạm. Test suy luận bằng checkpoint thật được bật riêng khi đã có dữ liệu và trọng số:

```powershell
$env:RUN_MODEL_SMOKE = "1"
.venv\Scripts\python.exe -m pytest tests/test_inference.py -q
Remove-Item Env:RUN_MODEL_SMOKE
```

Nếu máy có Node.js, kiểm tra cú pháp frontend bằng `node --check frontend/app.js`.

[Danh sách phiên bản đã kiểm tra trên Windows CPU/Python 3.13.7](../requirements-windows-cpu-tested.txt) được lấy từ môi trường mới có `include-system-site-packages=false`. Môi trường này đã chạy đầy đủ bộ kiểm thử và nạp checkpoint TransUNet thật trên ảnh validation. Có thể cài bằng `.venv\Scripts\python.exe -m pip install -r requirements-windows-cpu-tested.txt`; notebook Kaggle dùng môi trường GPU sẵn có của Kaggle.

Khi máy chủ ở cổng 8000 có đủ dữ liệu và sáu phương pháp, dùng một terminal khác để thử giao diện. Bỏ `--presentation` nếu không có slide HTML.

```powershell
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m scripts.check_ui --presentation
```

## Cấu trúc mã

| Thư mục | Nội dung |
| --- | --- |
| [backend](../backend/) | FastAPI, dữ liệu, sáu bộ dự đoán và các độ đo |
| [frontend](../frontend/) | Giao diện HTML/CSS/JavaScript |
| [scripts](../scripts/) | Kiểm kê, EDA, huấn luyện và đánh giá |
| [artifact_tools](../artifact_tools/) | Công cụ dựng bản tài liệu cũ. Tài liệu hiện hành đi cùng gói nộp |
| [tests](../tests/) | Kiểm thử bằng dữ liệu giả và smoke test tùy chọn |
| [third_party/TransUNet](../third_party/TransUNet/) | Mã nguồn tham khảo, phiên bản và giấy phép upstream |

Các route trình chiếu và tải báo cáo chỉ hoạt động khi bộ tài liệu riêng đã được đặt trong `deliverables/`.

## Nguồn và giới hạn

Kiến trúc TransUNet được điều chỉnh từ [Beckschen/TransUNet](https://github.com/Beckschen/TransUNet), revision `02ef0010b36eb8328b5e689eadaf613602edf9b8`. Bản sao nguồn, giấy phép Apache-2.0 và mô tả thay đổi được giữ tại [NOTICE](../third_party/TransUNet/NOTICE.md) và [LICENSE upstream](../third_party/TransUNet/LICENSE). Giấy phép nguồn upstream không xác định quyền phân phối dataset hoặc checkpoint riêng.

Đã xác minh train + test cục bộ chia lại toàn bộ 2.474 ID ảnh train của nguồn; validation giữ nguyên 157 ID. Không có ảnh thuộc 314 ID test chính thức. Cả 2.631 ảnh khớp kích thước và CRC32 của thành viên ZIP nguồn. Quy tắc hợp nhất mask train/valid, điều kiện mask segmentation và lịch sử checkpoint vẫn chưa được xác nhận đầy đủ. Chuẩn hóa TransUNet mặc định là RGB/255, chưa xác nhận là công thức huấn luyện gốc. Đồ án chưa được thẩm định sử dụng trong chẩn đoán y tế.
