# 📘 Bài 1: Phân tích Bài toán & Chiến lược Data-Centric

> [⬅️ Quay lại README chính](../README.md) | [Tiếp theo: Quy tắc Gán nhãn 11 Lớp ➡️](./02_ANNOTATION_RULES.md)

---

## 1. Bản chất Bài toán & Cơ chế Chấm điểm

### 1.1. Bối cảnh thực tế
Một chiếc Robotaxi muốn vận hành tại **đường phố Việt Nam** phải nhận diện và phân đoạn chính xác từng đối tượng xung quanh trong điều kiện đặc thù:
- Dòng xe máy dày đặc len lỏi sát hông ô tô.
- Người chở hàng cồng kềnh, xe ba gác, xích lô, xe lam, rơ-moóc.
- Người đi bộ băng ngang đường, người ngồi vỉa hè, người dắt xe.
- Biển báo và đèn giao thông nhỏ, bị che khuất một phần.
- Điều kiện thời tiết/ánh sáng khắc nghiệt: nắng gắt (ngược sáng, bóng đổ), mưa (phản chiếu mặt đường), đêm tối (lóa đèn pha).

### 1.2. Ràng buộc kỹ thuật & Hàm mục tiêu
- **Mô hình cố định:** `yolo26n-seg` với kích thước ảnh đầu vào `imgsz = 640`.
- **Seed huấn luyện của đội:** `TEAM_ID = 1`.
- **Công thức tính điểm:**
  $$\text{Điểm} = 100 \times \text{mask mAP@[.5:.95]}$$
  *(Độ chính xác trung bình của **mask** tính trên 10 ngưỡng IoU từ `0.50`, `0.55`, ..., đến `0.95` trên toàn bộ 11 lớp).*

---

## 2. Tại sao nhiều đội sẽ mất điểm? (4 Điểm nghẽn chí mạng)

1. **Bẫy `mask mAP@[.5:.95]` (Độ khít của đa giác):**
   - Khác với `mAP@.50`, chỉ số `mAP@[.5:.95]` phạt cực nặng ở các ngưỡng IoU cao (`0.75` – `0.95`).
   - Nếu gán nhãn bằng đa giác thô 4–6 đỉnh (gần giống hình chữ nhật bao quanh xe) hoặc vẽ lẹm vào nền đường giữa 2 bánh xe, IoU của mask dự đoán chỉ đạt ~`0.60` $\rightarrow$ **Mất trắng điểm ở 6 ngưỡng IoU từ `0.70` đến `0.95`**.
2. **Bẫy Bình đẳng Trọng số giữa 11 Lớp (Class Imbalance):**
   - `mAP` chia đều cho 11 lớp (mỗi lớp chiếm $\approx 9.09\%$ tổng điểm tối đa).
   - Trong ảnh giao thông Việt Nam, `5: Motorcyclist` và `0: Car` chiếm đa số tuyệt đối, trong khi `6: Bicycle`, `7: Cyclist`, `1: Bus`, `3: Other vehicle` xuất hiện rất ít.
   - Tăng `0.22 AP` ở lớp hiếm `6: Bicycle` giúp tăng **`+2.0 điểm`** trên Leaderboard — tương đương công sức sửa hàng nghìn nhãn `Motorcyclist`!
3. **Bẫy Nhập nhằng Ngữ nghĩa (Semantic Confusion):**
   - Nhầm xe khách 9–15 chỗ (Ford Transit) sang `Bus` thay vì `Car`.
   - Không tách đầu kéo (`Truck`) và thùng sơ-mi rơ-moóc (`Other vehicle`).
   - Nhầm người đang dắt xe bộ thành `Motorcyclist`/`Cyclist` thay vì tách riêng `Pedestrian` + `Motorcycle`/`Bicycle`.
4. **Bẫy Độ phân giải `imgsz = 640` với Vật thể nhỏ:**
   - Khi ảnh gốc (ví dụ `1920x1080`) thu về `640x640`, các đối tượng `9: Sign` và `10: Traffic light` chỉ còn vài chục pixel. Nếu thiếu nhãn (Missing annotations) hoặc vẽ lệch vài pixel, model nano sẽ không hội tụ được.

---

## 3. Chiến lược Data-Centric 4 Giai đoạn (Winning Strategy)

```mermaid
flowchart LR
    A["Giai đoạn 1 (15%)\nEDA + Golden Val + Baseline"] --> B["Giai đoạn 2 (35%)\nModel-in-the-loop Label Cleaning"]
    B --> C["Giai đoạn 3 (35%)\nRare Classes + Public Data + SAM Refine"]
    C --> D["Giai đoạn 4 (15%)\nDistribution Tuning & Final Freeze"]
```

### Giai đoạn 1: Chuẩn hóa Quy ước & Dựng Baseline + Golden Val (15% thời gian)
1. **Đóng băng Quy tắc 11 Lớp:** Cả 3 thành viên đọc kỹ [`02_ANNOTATION_RULES.md`](./02_ANNOTATION_RULES.md) và cùng duyệt chung 20 ảnh mẫu đầu tiên.
2. **Chạy EDA & Auto-QC trên dữ liệu gốc:** Dùng `scripts/qc_check.py` để phát hiện lỗi định dạng, thống kê số lượng instance từng lớp.
3. **Tạo tập Golden Validation Set (10–15% dữ liệu):**
   - Chọn phân tầng (Stratified) đảm bảo có đủ cả 11 lớp và đủ các bối cảnh (ngày, đêm, mưa, ngã tư đông đúc).
   - Kiểm duyệt tay 100% nhãn trong tập Golden Val chuẩn xác tuyệt đối để làm thước đo cục bộ đáng tin cậy.
4. **Huấn luyện Baseline v1:** Ghi nhận `mask mAP@[.5:.95]` tổng và AP của từng lớp trên Golden Val.

### Giai đoạn 2: Làm sạch nhãn bằng Model-in-the-Loop (35% thời gian)
1. Dùng model Baseline chạy dự đoán (Out-of-Fold / Cross-prediction) trên chính tập Train.
2. Tự động lọc ra danh sách **Top High-Disagreement Images** (ảnh mà dự đoán của model và nhãn Ground Truth khác nhau nhiều nhất):
   - **False Positives có độ tự tin cao (`conf > 0.5`):** Thực chất 80% là **Missing Labels** (nhãn gốc quên chưa gán biển báo, đèn giao thông, xe máy đỗ trong góc).
   - **Class Mismatch (IoU > 0.7 nhưng khác class):** Nhãn gốc gán sai giữa `Motorcycle` vs `Motorcyclist`, `Car` vs `Bus`/`Truck`.
   - **Box khớp nhưng Mask IoU thấp (< 0.65):** Nhãn gốc vẽ đa giác quá ẩu, cần dùng SAM (Segment Anything) bấm lại viền.

### Giai đoạn 3: Bơm Dữ liệu Lớp hiếm (Public Datasets) & Tinh chỉnh Biên Mask bằng SAM (35% thời gian)
1. **Tận dụng quyền dùng Public Dataset:**
   - Chọn lọc ảnh chứa nhiều lớp hiếm (`1: Bus`, `2: Truck`, `3: Other vehicle`, `6: Bicycle`, `7: Cyclist`, `9: Sign`, `10: Traffic light`) và cảnh ban đêm/mưa từ các nguồn public hợp lệ.
   - **Lưu ý sống còn:** Phải chuyển đổi (remap) và gán lại 100% đối tượng trong ảnh public theo đúng **quy ước 11 lớp của BTC** (không bao giờ trộn ảnh public chỉ được gán một vài lớp còn các lớp khác trong ảnh bỏ trống!).
2. **SAM Mask Refinement:**
   - Sử dụng SAM / Smart Polygon trên CVAT, Roboflow hoặc LabelMe để làm mịn biên đa giác cho các đối tượng trung bình và lớn, nâng điểm ở các ngưỡng IoU `0.75 - 0.95`.

### Giai đoạn 4: Tinh chỉnh Phân phối & Chốt Submission (15% thời gian)
1. Loại bỏ các ảnh bị lỗi nặng (mờ nhòe hoàn toàn, nhãn rác siêu nhỏ ở chân trời không thể phân biệt).
2. Kiểm tra lại toàn bộ dataset bằng `python scripts/qc_check.py`.
3. Huấn luyện kiểm chứng với đúng `TEAM_ID = 1`, đóng gói `du_lieu.zip` và cập nhật danh mục Public Dataset vào báo cáo.
