# Báo cáo Bài tập Buổi 8: AI hoạt động như thế nào?
- **Ngày hoàn thành:** 17/12/2026
- **Nội dung:** Phân biệt Hệ chuyên gia / Học máy / Học sâu & Thực hành phân loại hoa Iris bằng k-NN và MLP.

## 1. Câu trả lời thảo luận
- **Khi nào dùng hệ chuyên gia thay vì học máy:** Khi tri thức/luật rõ ràng, ổn định, phạm vi hẹp, ít dữ liệu và cần giải thích rõ ràng nguồn gốc kết luận (ví dụ: tư vấn thuế, chẩn đoán lỗi thiết bị).
- **Vì sao học sâu cần nhiều dữ liệu và tính toán lớn:** Mạng nơ-ron nhiều lớp có rất nhiều trọng số nên ít dữ liệu dễ quá khớp; cần nhiều ví dụ đa dạng để tự học đặc trưng từ dữ liệu thô và cần GPU/TPU để tính toán ma trận song song.

## 2. Kết quả thực nghiệm trên tập dữ liệu Iris
Thiết lập: Chia train/test 70/30 (`random_state=42`, `stratify=y`), chuẩn hóa bằng `StandardScaler` fit trên tập train.

| Mô hình | Độ chính xác trên Test | Kết quả 5-fold CV (tham khảo slide) |
| :--- | :--- | :--- |
| Cây quyết định (`max_depth=3`) | 0.933 | 0.960 ± 0.03 |
| k-NN (`k=5`, NumPy/sklearn) | 0.978 | 0.960 ± 0.03 |
| MLP (`hidden_layer_sizes=(16, 8)`) | 0.956 | 0.967 ± 0.03 |

*Ghi chú từ ma trận nhầm lẫn của MLP trên tập kiểm tra (45 mẫu):* Đúng 43/45 mẫu (15/15 setosa, 15/15 versicolor, 13/15 virginica — 2 mẫu virginica bị nhầm sang versicolor).

## 3. Link GitHub
- `https://github.com/<USERNAME>/<TEN_REPO>`
```[cite: 28, 31, 62, 79, 81, 82]