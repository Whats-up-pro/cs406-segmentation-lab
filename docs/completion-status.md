# Kết quả và phạm vi kiểm chứng

Cập nhật ngày 18/12/2026 cho đồ án CS406.R11. [README](../README.md) hướng dẫn chạy ứng dụng và [tài liệu tái lập](reproduction.md) trình bày cách huấn luyện, chấm điểm và kiểm tra kết quả.

## Từ dữ liệu đến kết quả

| Nội dung | Đã kiểm tra | Bằng chứng |
| --- | --- | --- |
| Dữ liệu | 2.631 ảnh và 3.221 mặt nạ. Tập kiểm tra nội bộ có 295 ảnh thuộc 103 mã lần khám. Có 288 mã băm ảnh khác nhau trong tập này. | [Đối chiếu nguồn](data-provenance-verified.md) |
| Huấn luyện | Sáu lượt Compact U-Net, 20 epoch mỗi lượt. Chọn epoch và ngưỡng trên 157 ảnh xác thực. | [Giao thức](experiments-completion.md) · [Cấu hình](../config/experiments/compact_ablation.json) |
| Kiểm tra nội bộ | Compact đạt Dice 61,43%, cao hơn LAB–Otsu 17,07 điểm phần trăm. Khoảng bootstrap 95% của chênh lệch từ 12,85 đến 21,45 điểm. | [So sánh ghép cặp](benchmarks/paired-local.csv) |
| Kiểm tra trên ISIC | Áp dụng cùng cấu hình trên 100 ảnh. Chênh lệch là −1,84 điểm, khoảng từ −5,58 đến +1,88 điểm. | [So sánh ngoài nguồn](benchmarks/paired-isic.csv) |
| Chi phí | So sánh bốn kiến trúc ở kích thước gốc của từng mạng và cùng vùng đầu ra 224 × 224. | [Tham số, FLOPs và thời gian](benchmarks/architectures.csv) |
| Chạy lại suy luận | 11 cấu hình × 395 ảnh. Cả 4.345 mặt nạ trùng từng pixel. Sai số tuyệt đối của 6 chỉ số trên mỗi ảnh không vượt 10⁻⁹. | [Chương trình](../scripts/verify_benchmark.py) · [Kết quả](benchmarks/replay.json) |

11 cấu hình gồm sáu lần chạy Compact và mỗi phương pháp còn lại một lần. Trong giao diện, Compact mặc định dùng BCE + soft Dice, có tăng cường, seed 406 và ngưỡng 0,40. Ứng dụng chấm từng ảnh ở kích thước gốc. Các bảng thực nghiệm chấm trên lưới 256 × 256.

## Giới hạn

- Nhóm đã khảo sát tập kiểm tra nội bộ trước lần so sánh này. Mã lần khám trong tên ảnh chưa được xác minh là mã bệnh nhân. Sàng lọc trùng ảnh chỉ phát hiện được các dạng trùng đã kiểm tra.
- Nhóm chưa xác nhận lịch sử huấn luyện TransUNet hoặc cách tác giả chuẩn bị nhãn huấn luyện, xác thực. Cần giữ vai trò tham khảo của checkpoint và kiểm tra quyền chia sẻ từng tài nguyên.
- Đối chiếu bằng checkpoint xác nhận đường suy luận và tính điểm. Một lượt huấn luyện mới có thể cho trọng số khác.

## Tài liệu bảo vệ

Bộ tài liệu nằm trong thư mục `deliverables/` của gói đồ án. Báo cáo có 9 chương và 39 trang PDF. Bài trình bày có 20 slide chính, 5 phụ lục, kịch bản 11 phút 45 giây và 36 câu phản biện. Bản Git chỉ chứa mã nguồn, ảnh ví dụ, hướng dẫn và các bảng tổng hợp.

[Ma trận yêu cầu](../config/course-requirements.json) dùng để tra bằng chứng theo 18 mục của đề bài. Việc có tệp không xác nhận mức độ hiểu bài của từng người và không quy đổi thành điểm. Hội đồng đánh giá riêng khả năng giải thích, tính nguyên gốc của mã, nguy cơ rò rỉ dữ liệu và khả năng tái lập.
