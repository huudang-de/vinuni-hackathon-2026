# 🛡️ Bài 3: Quy trình Kiểm soát Chất lượng 3 Tầng (3-Tier QC Guideline)

> [⬅️ Quay lại Quy tắc Gán nhãn 11 Lớp](./02_ANNOTATION_RULES.md) | [Tiếp theo: Phân công Nhiệm vụ 3 Người ➡️](./04_TEAM_WORKFLOW_AND_TASKS.md)

Trong cuộc thi Data-Centric cố định model `yolo26n-seg (imgsz=640)` và chấm điểm `mask mAP@[.5:.95]`, **100 ảnh sạch tuyệt đối có giá trị hơn 500 ảnh gán ẩu**. Mọi batch dữ liệu trước khi đưa vào tập Train chính thức phải đi qua **3 tầng QC** dưới đây.

---

## Sơ đồ Luồng QC (QC Pipeline)

```mermaid
flowchart TD
    A["Batch dữ liệu mới / đã sửa"] --> B["Tầng 1: Auto-QC Script\n(scripts/qc_check.py)"]
    B -- "Báo lỗi Format / Overlap / Coarse Box" --> A
    B -- "Pass 100% kiểm tra kỹ thuật" --> C["Tầng 2: Cross-Review Ngữ nghĩa\n(Kiểm tra 7 Edge Cases & Missing Labels)"]
    C -- "Phát hiện sai class / sót nhãn" --> A
    C -- "Pass kiểm duyệt người" --> D["Tầng 3: Model-in-the-Loop QC\n(So khớp OOF Prediction vs Ground Truth)"]
    D --> E["Merge vào Master Dataset"]
```

---

## Tầng 1: Automated Script QC (Kiểm tra Tự động bằng Code)

Chạy script [`scripts/qc_check.py`](../scripts/qc_check.py) sau mỗi lần xuất nhãn. Script tự động bắt 6 nhóm lỗi kỹ thuật:

1. **Lỗi khớp cặp File (File Pairing):**
   - Ảnh trong `images/` không có file `.txt` tương ứng trong `labels/` (hoặc ngược lại).
   - Ảnh hỏng (corrupted image) không đọc được.
2. **Lỗi Cú pháp Định dạng YOLO-seg:**
   - `class_id` không phải số nguyên trong đoạn `[0, 10]`.
   - Số lượng tọa độ trên một dòng là số lẻ (không tạo thành cặp `x y`) hoặc `< 6` số (`< 3` đỉnh đa giác).
   - Tọa độ nằm ngoài miền `[0.0, 1.0]` hoặc chứa `NaN`/`Inf`.
3. **Lỗi Đa giác Thô / Biến dạng (Coarse or Degenerate Polygons):**
   - Đa giác có diện tích bằng `0` hoặc quá nhỏ (`area < 1e-5`, tương đương vài pixel nhiễu).
   - **Cảnh báo Bounding-Box Mask:** Các lớp có hình dáng phức tạp (`0: Car`, `4: Motorcycle`, `5: Motorcyclist`, `6: Bicycle`, `7: Cyclist`, `8: Pedestrian`) có diện tích lớn nhưng chỉ được vẽ bằng **4 đỉnh** (tức là người gán vẽ hình chữ nhật thay vì vẽ polygon). Lỗi này làm tụt mạnh `mask mAP@[.5:.95]`.
4. **Lỗi Trùng lặp Instance (Duplicate Annotations):**
   - Hai dòng trong cùng một file `.txt` có Bounding Box / Mask IoU `> 0.85` (do click đúp hoặc quên xóa nhãn cũ sau khi dùng SAM tạo nhãn mới).
5. **Lỗi Xung đột Ngữ nghĩa Người – Xe 2 bánh (Rider-Vehicle Conflict):**
   - Phát hiện `8: Pedestrian` có độ chồng lấp cao với `4: Motorcycle` hoặc `6: Bicycle` $\rightarrow$ Đưa vào danh sách nghi vấn để kiểm tra xem đó là người đang ngồi trên xe (phải gộp thành `5: Motorcyclist` / `7: Cyclist`) hay người đang dắt xe.

---

## Tầng 2: Visual & Semantic Cross-Review (Kiểm duyệt Chéo Con người)

Người gán nhãn **không tự duyệt** batch của mình. Người kiểm duyệt (QC Reviewer) mở batch trên công cụ gán nhãn và rà theo **Checklist 5 điểm**:

- [ ] **1. Quét Missing Labels (Bỏ sót đối tượng):**
  - Nhìn vào 2 bên vỉa hè: Có sót xe máy đang đỗ (`4: Motorcycle`) hoặc xe đạp đỗ (`6: Bicycle`) hay người ngồi vỉa hè (`8: Pedestrian`) không?
  - Nhìn lên phía trên / hai bên cột đèn: Có sót biển báo (`9: Sign`) và hộp đèn tín hiệu (`10: Traffic light`) không?
- [ ] **2. Soi 4 cặp Class dễ nhầm nhất:**
  - `4: Motorcycle` vs `5: Motorcyclist` (Xe đỗ/dắt vs Xe có người ngồi).
  - `6: Bicycle` vs `7: Cyclist` (Xe đạp đỗ/dắt vs Xe đạp có người đi).
  - `0: Car` vs `1: Bus` vs `2: Truck` (Xe 9–15 chỗ và bán tải đã về hết `0: Car` chưa?).
  - `2: Truck` vs `3: Other vehicle` (Xe đầu kéo đã tách cabin thành `2` và thùng sơ-mi rơ-moóc thành `3` chưa?).
- [ ] **3. Kiểm tra Gộp Instance trên Xe 2 bánh:**
  - Xe máy chở 2–3 người hoặc chở hàng cồng kềnh đã được gộp thành **1 mask duy nhất** (`5: Motorcyclist`) chưa? Có bị tách nhầm người ngồi sau thành `Pedestrian` không?
- [ ] **4. Kiểm tra Độ khít của Viền Mask (IoU .75–.95 Check):**
  - Zoom vào các xe và người ở gần camera: Viền đa giác có ôm sát bánh xe, gương, đầu người không? Có bị dính mảng lớn mặt đường nhựa dưới gầm xe không?
- [ ] **5. Kiểm tra Đối tượng ở Xa / Bị Che khuất nặng:**
  - Các đối tượng bị che khuất vẫn chỉ vẽ phần nhìn thấy (không đè lên vật chắn phía trước).

---

## Tầng 3: Model-in-the-Loop QC (Kiểm định bằng Mô hình)

Sau mỗi vòng train `yolo26n-seg (imgsz=640)`:

1. **Phân tích Confusion Matrix trên Golden Validation Set:**
   - Nếu cột `Background FN` (False Negative) của lớp nào cao (thường là `Sign`, `Traffic light`, `Bicycle`, `Other vehicle`) $\rightarrow$ Tập Train đang bị **sót nhãn (unlabeled instances)** của lớp đó, khiến model học nhầm đối tượng đó là nền đường!
   - Nếu ô giao giữa 2 lớp (ví dụ `Car` và `Truck`, hoặc `Motorcycle` và `Motorcyclist`) có giá trị cao $\rightarrow$ Tập Train vẫn còn nhãn bất nhất giữa 2 lớp này.
2. **Rà soát Top 50 Ảnh Loss Cao nhất:**
   - Xuất ảnh ghép `Ground Truth vs Prediction` của 50 ảnh có sai số lớn nhất để cả 3 thành viên cùng sửa dứt điểm.
