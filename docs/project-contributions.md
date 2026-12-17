# Phần triển khai và bằng chứng của đồ án

Bộ đồ án triển khai pipeline RGB → phân đoạn → mask → đánh giá và demo. Bảng dưới liệt kê đầu ra kiểm tra được và lý do thiết kế; không gán lịch sử công việc cho từng cá nhân khi chưa có thông tin thực tế.

| Phần triển khai | Vì sao thực hiện | Bằng chứng |
| --- | --- | --- |
| Kiểm kê và EDA | Xác định số mẫu, chất lượng pixel và bất đồng annotation trước khi diễn giải mô hình | `scripts/audit_data.py`, `scripts/eda.py`, dữ liệu JSON/CSV tại `results` |
| Đối chiếu nguồn và leakage | Phân biệt test nội bộ với test cuộc thi; kiểm tra byte trùng, ENC và ứng viên perceptual | `docs/data-provenance-verified.md`, `scripts/audit_leakage.py`, bản kê trong `results/completion/provenance` |
| Baseline xử lý ảnh | Tạo đối chứng có giả định màu sắc, ngưỡng và morphology rõ ràng | `backend/baseline.py`, `tests/test_baseline.py`, bảng test đã lưu |
| Logistic có giám sát | Kiểm tra biểu diễn màu và thống kê cục bộ khi chỉ train cập nhật hệ số | `backend/pixel_model.py`, `scripts/train_pixel_model.py`, manifest hai epoch train và chọn ngưỡng trên validation |
| Compact U-Net từ đầu | Bổ sung mạng có lịch sử độc lập với checkpoint được cung cấp | `backend/compact_model.py`, `scripts/train_compact.py`; recipe chính đã đóng băng đủ 20 epoch |
| Ablation và nhiều seed | Tách quan sát về loss/augmentation dưới cùng ngân sách; không chọn seed theo test | `config/experiments/compact_ablation.json`, `scripts/run_compact_experiments.py`; [các lượt đã chấm](benchmarks/replay.json) |
| Đánh giá và phân tích | Giữ chung input/consensus, kiểm tra frozen manifest, phân biệt macro/micro và ước lượng bất định ghép cặp | `scripts/evaluate_completion.py`, `scripts/analyze_completion.py`, CSV/hash đầu ra |
| TransUNet tham khảo | Kiểm tra và dùng trọng số được cung cấp, ghi rõ nguồn và giới hạn lịch sử | `backend/transunet.py`, `backend/inference.py`, giấy phép và NOTICE upstream, manifest checkpoint |
| Demo và tái lập | Cho phép chạy predictor thật, đổi annotation, xem sai khác và xuất mask đúng kích thước | `backend/main.py`, `frontend`, `scripts/check_ui.py`, hướng dẫn chạy và kiểm thử |
| Kiến trúc và chi phí | So sánh EGE-UNet, U-Net 2015, Compact và TransUNet trên cùng vùng đầu ra | [Mã mô hình](../backend/comparison_models.py) và [bảng đo](benchmarks/architectures.csv) |
| Đối chiếu dự đoán | Kiểm tra lại từng mặt nạ và sáu chỉ số của 11 cấu hình | [Chương trình](../scripts/verify_benchmark.py) và [kết quả](benchmarks/replay.json) |

Compact U-Net đạt Dice cao nhất trong ba mạng nhóm huấn luyện từ đầu trên cả hai nguồn. Lợi thế của Compact so với LAB–Otsu trên 295 ảnh nội bộ chưa lặp lại trên 100 ảnh ISIC. Xem [kết quả và giới hạn](completion-status.md).
