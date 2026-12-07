# Danh Sách Các Nhánh (Branches) & Câu Hỏi Code Ôn Tập Vấn Đáp

Tài liệu này tổng hợp toàn bộ các nhánh trong repository `IntentClassification_KhachHang_Shop`, bao gồm các nhánh chính của dự án và các nhánh tách từ `main` (không comment) tương ứng với từng câu hỏi sửa/viết thêm code có thể gặp khi thi vấn đáp môn **Học máy cơ bản**.

---

## 1. Các nhánh chính của dự án

| Tên nhánh | Mô tả |
| :--- | :--- |
| `main` | Nhánh chính nộp bài (code sạch, không comment, có đầy đủ pipeline, đánh giá và giao diện Streamlit `app.py`). |
| `on-tap` | Nhánh ôn tập có kèm comment giải thích chi tiết lý thuyết trong code. |
| `no-comments` | Nhánh bản sạch không comment (cùng commit gốc với `main` trước khi thêm tài liệu này). |
| `main-backup` | Nhánh sao lưu dự phòng. |

---

## 2. Các nhánh câu hỏi code vấn đáp (tách từ `main`, không comment)

### Nhóm cơ bản

| STT | Tên nhánh | Câu hỏi code có thể phát sinh | File đã sửa | Tóm tắt thay đổi |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `q1-split-ratio-70-30` | Hãy đổi tỉ lệ chia dữ liệu Train/Test từ 80/20 sang **70/30** để kiểm tra xem kết quả mô hình thay đổi ra sao. | `train_model.py`, `compare_models.py` | Sửa `test_size=0.2` thành `test_size=0.3` trong hàm `train_test_split` (vẫn giữ `stratify=y` và `random_state=42`). |
| 2 | `q2-add-abbreviations` | Hãy bổ sung thêm các từ viết tắt phổ biến của khách shop online (`đh`, `dh`, `ntn`, `vs`, `ib`, `rep`, `tl`, `t`) và sửa regex để nhận diện được cả mã đơn có dấu gạch ngang như `DH-12345`, `SP-99881`. | `preprocess.py` | Thêm 8 cặp viết tắt mới vào `ABBREVIATIONS`; đổi regex thành `r'\b[a-z]{2,3}-?\d{4,6}\b'`; thêm câu test mẫu. |
| 3 | `q3-fix-size-m-context` | Nếu khách hỏi *"shop có size s m l không?"*, hàm `clean_text` hiện tại đổi nhầm chữ `m` thành `mình`. Hãy sửa lại logic để xử lý đúng cả trường hợp liệt kê nhiều size và trường hợp `m` đứng đầu câu nghĩa là `mình`. | `preprocess.py` | Đổi điều kiện từ `words[i - 1] != "size"` sang `"size" not in words[:i]` để kiểm tra ngữ cảnh từ `size` xuất hiện trước đó trong câu; thêm 2 câu test mẫu. |
| 4 | `q4-add-logistic-regression` | Hãy thêm thuật toán **Logistic Regression** vào bảng so sánh mô hình để đối chiếu đủ 20 tổ hợp (4 đặc trưng × 5 thuật toán). | `compare_models.py` | Import `LogisticRegression`, thêm `"Logistic_Regression": LogisticRegression(max_iter=1000, random_state=42)` vào dict `classifiers`, cập nhật tiêu đề bảng sang 20 tổ hợp. |
| 5 | `q5-demo-top2-threshold` | Hãy sửa `demo.py` để in ra **Top-2 ý định** có xác suất cao nhất và nâng ngưỡng cảnh báo độ tin cậy thấp từ `0.5` (50%) lên `0.6` (60%). | `demo.py` | Thêm hằng số `CONFIDENCE_THRESHOLD = 0.6`, cập nhật điều kiện cảnh báo và dùng `probs.argsort()[::-1][:2]` để hiển thị Top-2 nhãn dự đoán. |

### Nhóm nâng cao

| STT | Tên nhánh | Câu hỏi code có thể phát sinh | File đã sửa | Tóm tắt thay đổi |
| :-: | :--- | :--- | :--- | :--- |
| 6 | `q6-log-low-confidence` | Khi mô hình dự đoán câu hỏi có độ tin cậy thấp (`< 0.5`), ngoài việc in cảnh báo hãy tự động **ghi log ra file `low_confidence_log.csv`** (gồm 3 cột `cau_hoi`, `du_doan`, `do_tin_cay`) để nhân viên gán nhãn lại và retrain mô hình sau này. | `demo.py` | Thêm hàm `log_low_confidence()` sử dụng `csv` và `os` (mã hóa `utf-8-sig`, tự tạo header nếu file chưa tồn tại) và gọi khi `confidence < 0.5`. |
| 7 | `q7-gridsearch-tfidf-svm` | Hãy mở rộng `GridSearchCV` để tối ưu đồng thời siêu tham số của cả bước **TF-IDF** (`ngram_range`, `sublinear_tf`) và **LinearSVC** (`C`), sử dụng thước đo `f1_macro`. | `compare_models.py` | Mở rộng `param_grid` với `tfidf__ngram_range` (`(1,1)`, `(1,2)`, `(1,3)`), `tfidf__sublinear_tf` (`False`, `True`), `clf__C` (`0.1, 0.5, 1.0, 5.0, 10.0`) và đổi `scoring="f1_macro"`. |

---

## 3. Cách xem nhanh sự thay đổi code của từng nhánh khi ôn thi

- **Chuyển sang một nhánh để xem/chạy thử:**
  ```bash
  git checkout q1-split-ratio-70-30
  ```
- **Xem chính xác những dòng code đã sửa so với `main`:**
  ```bash
  git diff main..q1-split-ratio-70-30
  ```
- **Quay lại nhánh chính `main`:**
  ```bash
  git checkout main
  ```
