# HomeRepair-AI — train model kiểm duyệt đánh giá (sentiment + toxic)

Thay Ollama bằng 2 model PhoBERT tự train. Web Java (`ReviewAiClient`) **không cần sửa code**,
chỉ đổi biến môi trường.

## Cấu trúc

```
common.py          hàm dùng chung (đọc dữ liệu, tách từ, suy luận)  — train/eval/server dùng chung
metrics.py         calibrate, ECE, tìm ngưỡng, in báo cáo
prepare_data.py    tải UIT-VSFC + ViHSD từ Hugging Face -> data/*.csv
gen_synthetic.py   (tuỳ chọn) sinh dữ liệu giả bằng Ollama -> phải đọc/sửa nhãn tay
make_splits.py     chia data/own_reviews.csv -> train/validation/test
baseline.py        TF-IDF + Logistic Regression (mốc so sánh, không cần GPU)
train.py           fine-tune PhoBERT (sentiment | toxic)
evaluate.py        đánh giá + calibrate + tìm ngưỡng tự ẩn -> models/calibration.json
server.py          FastAPI, giả lập API Ollama cho ReviewAiClient.java
data/              CSV (xem own_reviews_template.csv để biết định dạng)
models/            model đã train (không commit)
reports/           danh sách câu đoán sai
```

## Quy trình

1. **Dữ liệu của bạn**: xuất review từ DB, gắn nhãn tay vào `data/own_reviews.csv`
   (cột `text,sentiment,toxic,source`; `source=real` cho review thật, `synthetic` cho dữ liệu sinh).
   Gắn nhãn theo quy ước: *chê lịch sự, dù gay gắt, là toxic=0; chửi/xúc phạm/đe dọa là toxic=1.*
   Cần cả hard negative ("giá mắc kinh khủng"), tiếng Việt không dấu, teencode.
2. `python prepare_data.py` — kiểm tra output: ở ViHSD, `label=1` phải là câu chửi.
3. `python make_splits.py` — khi có >= 50 review thật, giữ 20% làm tập **test thật**,
   phần còn lại được chia train/validation để có thể fine-tune trên review đã gắn nhãn.
   Nếu ít hơn 50 review thật, test lấy từ toàn bộ dữ liệu và kết quả chỉ mang tính tham khảo.
4. `python baseline.py toxic` và `python baseline.py sentiment` — ghi lại số liệu làm mốc.
5. Train (cần GPU — dùng Kaggle/Colab):
   ```
   python train.py sentiment
   python train.py toxic            # thêm --weighted nếu lớp TOXIC quá ít
   ```
6. Đánh giá — **bước quyết định**:
   ```
   python evaluate.py sentiment
   python evaluate.py toxic --target-precision 0.95
   ```
   Đọc kỹ: precision/recall của TOXIC theo ngưỡng, danh sách "review tốt bị ẩn nhầm",
   và `reports/errors_*.csv`. Thêm dữ liệu cho các dạng câu sai rồi train lại.
7. Chạy service (CPU cũng được):
   ```
   uvicorn server:app --port 8000
   ```
   Thử ở http://localhost:8000/docs (`/analyze`).
8. Trỏ web sang service — đặt biến môi trường cho Tomcat:
   ```
   REVIEW_AI_URL=http://localhost:8000
   REVIEW_AI_MODEL=phobert-review-v1
   ```
   (`REVIEW_AI_MODEL` được lưu vào cột `ai_model`; đổi tên mỗi lần train lại, ví dụ `v2`.)

## Chạy trên Kaggle / Colab

Bật GPU (Kaggle: Accelerator = GPU T4, Internet = On), upload thư mục này rồi chạy:

```
!pip install -q -r requirements.txt
!python prepare_data.py
!python make_splits.py          # nếu đã có data/own_reviews.csv
!python train.py sentiment
!python train.py toxic
!python evaluate.py sentiment
!python evaluate.py toxic
!zip -r models.zip models reports
```
Tải `models.zip`, giải nén vào thư mục này trên máy chạy web (phải có cả `models/calibration.json`).

## Ngưỡng của hệ thống Java

`ReviewAiAnalysis.java` hiện dùng:
- toxic && confidence >= **0.65** -> vào hàng chờ duyệt
- toxic && confidence >= **0.85** -> **tự ẩn** (`AUTO_HIDE_TOXICITY_CONFIDENCE`)
- sentiment NEGATIVE && confidence >= 0.65 -> vào hàng chờ duyệt

`REVIEW_AI_AUTO_HIDE_THRESHOLD` có thể override ngưỡng mặc định 0.85 trong cấu hình Tomcat.
Review toxic có confidence từ 0.65 đến dưới ngưỡng tự ẩn sẽ vào hàng chờ duyệt. Chỉ nên tin
độ chính xác của ngưỡng khi **test là review thật**.

## Huấn luyện lại định kỳ

Mỗi review admin duyệt/bỏ ẩn là một nhãn thật. Định kỳ xuất các review mà AI chấm khác quyết định
của admin, thêm vào `own_reviews.csv` (source=real), chạy lại make_splits -> train -> evaluate.

## Lưu ý

- Không đổi `segment()` trong `common.py` sau khi train (train/eval/server phải tách từ giống nhau).
- `server.py` cảnh báo nếu chưa có `models/calibration.json` (confidence chưa calibrate).
- Trường `reason` là câu mẫu cố định vì PhoBERT chỉ phân loại, không giải thích.
