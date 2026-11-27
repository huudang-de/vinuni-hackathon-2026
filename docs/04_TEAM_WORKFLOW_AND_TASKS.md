# 👥 Bài 4: Phân chia Nhiệm vụ & Quy trình Phối hợp (Team 3 Người)

> [⬅️ Quay lại Quy trình QC 3 Tầng](./03_QC_GUIDELINE.md) | [Tiếp theo: Hướng dẫn Nộp bài & Báo cáo ➡️](./05_SUBMISSION_AND_REPORT.md)

Để tối ưu hóa hiệu suất trong thời gian giới hạn của Hackathon, nhóm 3 người được chia theo mô hình chuyên môn hóa nhưng hỗ trợ chéo theo từng vòng lặp (Sprint 1.5 – 2 giờ).

---

## 1. Phân vai & Trách nhiệm Cụ thể (Roles & Responsibilities)

| Thành viên | Vai trò (Role) | Trách nhiệm chính & Đầu ra (Deliverables) |
| :--- | :--- | :--- |
| **Thành viên 1** | **Pipeline, Auto-QC & Training Lead** *(Kỹ thuật & Phân tích lỗi)* | 1. Quản lý kho dữ liệu Master (`dataset/`), chạy [`scripts/qc_check.py`](../scripts/qc_check.py) kiểm tra mọi batch trước khi merge.<br>2. Thiết lập notebook huấn luyện `yolo26n-seg (imgsz=640)` với **`TEAM_ID = 1`**.<br>3. Xuất bảng điểm `mask mAP@[.5:.95]` chi tiết từng lớp (per-class AP) sau mỗi lần train.<br>4. Chạy model dự đoán để tự động lọc ra **Top ảnh nghi ngờ sai nhãn / thiếu nhãn** giao cho TV2 & TV3.<br>5. Chạy công cụ gợi ý nhãn tự động (SAM / Pre-labeling) trên dữ liệu mới để tăng tốc độ gán nhãn cho cả đội gấp 3 lần. |
| **Thành viên 2** | **QC Lead & Hard-Cases Specialist** *(Chuẩn hóa Ontology & Xử lý ca khó)* | 1. Làm chủ quy tắc [`02_ANNOTATION_RULES.md`](./02_ANNOTATION_RULES.md); giải quyết mọi ca tranh cãi của cả nhóm.<br>2. Trực tiếp xây dựng và làm sạch 100% tập **Golden Validation Set** (tập kiểm thử chuẩn không bao giờ bị nhiễu).<br>3. Chuyên trách sửa nhóm **Ca khó & Nhập nhằng ngữ nghĩa**:<br>   - Tách đầu kéo (`2: Truck`) vs rơ-moóc (`3: Other vehicle`).<br>   - Chuẩn hóa xe 9–15 chỗ & bán tải về `0: Car`.<br>   - Tách người dắt xe (`8: Pedestrian` + `4`/`6`) vs gộp xe chở nhiều người/hàng hóa (`5: Motorcyclist`).<br>   - Xử lý ảnh đêm tối, mưa lóa đèn, ngã tư kẹt xe.<br>4. Thực hiện **QC Tầng 2 (Cross-Review)** cho các batch của TV3. |
| **Thành viên 3** | **Data Curation, Rare Classes & Mask Refinement Lead** *(Cân bằng lớp & Tối ưu IoU cao)* | 1. **Săn lùng Missing Labels** trên toàn bộ tập dữ liệu cho các lớp nhỏ và dễ bị bỏ sót: `9: Sign`, `10: Traffic light`, `4: Motorcycle` (xe đỗ vỉa hè), `6: Bicycle`, `7: Cyclist`.<br>2. **Nâng điểm `mAP@[.75:.95]`:** Dùng SAM / Smart Polygon tinh chỉnh lại các mask bị vẽ thô (4–6 đỉnh) thành đa giác mịn ôm sát viền đối tượng.<br>3. **Bổ sung Public Dataset hợp lệ:** Tuyển chọn ảnh bổ sung cho các lớp thiểu số (`Bicycle`, `Cyclist`, `Bus`, `Truck`, `Other vehicle`), gán đầy đủ 11 lớp theo chuẩn BTC và ghi chép nguồn vào [`05_SUBMISSION_AND_REPORT.md`](./05_SUBMISSION_AND_REPORT.md). |

---

## 2. Lịch trình Phối hợp Thực chiến (Sprint Workflow)

```mermaid
sequenceDiagram
    participant All as Cả 3 Thành viên
    participant M1 as TV1 (Pipeline & Train)
    participant M2 as TV2 (QC Lead & Hard Cases)
    participant M3 as TV3 (Rare Classes & SAM Refine)

    All->>All: Sprint 0 (30p đầu): Thống nhất 11 lớp + Cùng gán thử 20 ảnh
    M1->>M1: Chạy EDA + Train Baseline v1 (TEAM_ID=1)
    M2->>M2: Làm sạch 100% Golden Validation Set
    M3->>M3: Quét bổ sung Missing Labels (Sign, Traffic light, Parked bikes)
    
    loop Mỗi chu kỳ 1.5 - 2 giờ (Data Iteration)
        M1->>M2: Gửi danh sách ảnh nghi sai Class / Occlusion
        M1->>M3: Gửi danh sách ảnh Coarse Mask / Thiếu Rare Classes
        M2->>M1: Giao Batch đã sửa + Đã duyệt QC Tầng 2
        M3->>M2: Giao Batch Rare Classes & Public Data để Cross-Review
        M1->>M1: Chạy scripts/qc_check.py (QC Tầng 1) -> Train & Đánh giá Per-Class AP
    end
```

### Quy tắc chia Batch tránh đụng độ (No Merge Conflict Rule)
1. **Chia theo danh sách tên file ảnh (Image Prefix / Bucket):**
   - Không bao giờ để 2 người cùng sửa chung một file `.txt` ở cùng một thời điểm.
   - Chia thư mục dữ liệu thành các batch rõ ràng: `batch_01_tv2/`, `batch_02_tv3/`, `batch_03_public/`.
2. **Đặt tên phiên bản Dataset sau mỗi vòng Merge:**
   - `dataset_v1_baseline` $\rightarrow$ `dataset_v2_cleaned_classes` $\rightarrow$ `dataset_v3_sam_refined` $\rightarrow$ `dataset_v4_balanced_public`.
   - Luôn lưu lại bản `.zip` và điểm Leaderboard tương ứng của từng version để nếu version mới bị giảm điểm thì có thể rollback ngay lập tức.

---

## 3. Lịch trình Chiến đấu 25.5 Giờ & Phân bổ 20 Lượt Nộp (27/11 – 28/11)

Cuộc thi mở nộp lúc **09:00 ngày 27/11** và đóng nộp lúc **10:30 ngày 28/11** (Thuyết trình lúc **11:30 ngày 28/11**). Với quỹ **20 lượt nộp**, đội phân bổ theo 5 mốc thời gian sau:

| Khung giờ (Giờ VN) | Giai đoạn | Nhiệm vụ trọng tâm của 3 thành viên | Ngân sách lượt nộp (Tổng: 20) |
| :--- | :--- | :--- | :---: |
| **27/11 09:00 – 12:00** *(3 giờ đầu)* | **Phase 1: Baseline & Golden Val** | - **TV1:** Chạy EDA, train ngay dữ liệu gốc trên notebook mẫu (`TEAM_ID = 1`), xuất `model.onnx` nộp thử nghiệm luồng.<br>- **TV2:** Xây xong tập **Golden Val** sạch 100% + Chốt 7 Edge Cases.<br>- **TV3:** Quét bổ sung Missing Labels (`Sign`, `Traffic light`, `Motorcycle` đỗ). | **2 lượt**<br>*(Lượt 1–2: Baseline & Smoke test)* |
| **27/11 12:00 – 18:00** *(6 giờ chiều)* | **Phase 2: Label Cleaning & Semantic Fix** | - **TV1:** Chạy OOF Prediction lọc ảnh sai nhãn đẩy cho TV2 & TV3; train định kỳ mỗi 2 tiếng.<br>- **TV2:** Sửa toàn bộ lỗi nhầm class (`Car` vs `Bus`/`Truck`, tách đầu kéo vs rơ-moóc, người dắt xe vs người đi xe).<br>- **TV3:** Dùng SAM bấm lại các polygon vẽ thô 4 đỉnh để nâng `mAP@[.75:.95]`. | **5 lượt**<br>*(Lượt 3–7: Kiểm chứng sau mỗi đợt làm sạch lớn)* |
| **27/11 18:00 – 24:00** *(6 giờ tối)* | **Phase 3: Rare Classes & Public Dataset** | - **TV1 & TV3:** Đưa dữ liệu từ Public Dataset cho các lớp hiếm (`Bicycle`, `Cyclist`, `Bus`, `Other vehicle`, cảnh đêm/mưa) đã gán đủ 11 lớp vào train thử nghiệm.<br>- **TV2:** Cross-review 100% ảnh Public trước khi merge vào Master Dataset. | **6 lượt**<br>*(Lượt 8–13: Tối ưu tỷ lệ pha trộn Public Data)* |
| **28/11 00:00 – 08:30** *(Đêm & Sáng sớm)* | **Phase 4: Hard-Case Mining & Fine-Tuning Data** | - Phân tích lớp nào trên Golden Val còn AP thấp nhất $\rightarrow$ Cả 3 người tập trung sửa triệt để lỗi False Positive / False Negative của lớp đó. | **5 lượt**<br>*(Lượt 14–18: Tinh chỉnh phân phối dữ liệu)* |
| **28/11 08:30 – 10:30** *(2 giờ cuối)* | **Phase 5: Chốt 2 Bài Private LB & Làm Slide** | - **Trước 09:30:** Nộp 2 bản cuối cùng (tránh kẹt hàng đợi chấm phút chót!).<br>- **Trước 10:15:** Tick chọn **2 bài tốt nhất** tính điểm Private LB.<br>- **09:30 – 11:20:** TV2 & TV3 hoàn thiện Slide thuyết trình (bắt đầu lúc **11:30**). | **2 lượt dự phòng cuối**<br>*(Lượt 19–20: Nộp trước 09:30 sáng!)* |

---

## 4. Bảng Theo dõi Tiến độ các Phiên bản & 20 Lượt Nộp (Experiment Tracker)

Cập nhật bảng này sau mỗi lần train/nộp `model.onnx` để chọn đúng **2 bài tốt nhất cho Private Leaderboard**:

| Lượt nộp (`# / 20`) | Version Dataset | Mô tả thay đổi dữ liệu | Số ảnh Train | Golden Val `mAP@[.5:.95]` | Public LB Score (`100 x mAP`) | Chọn Private LB? (Tối đa 2) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`v1.0`** | Dữ liệu gốc (Baseline, `TEAM_ID=1`) | ... | ... | ... | [ ] |
| **#2** | **`v2.0`** | Sửa lỗi class (`Car`/`Bus`/`Truck`, `Motorcycle`/`Motorcyclist`) + Bổ sung missing `Sign`/`Traffic light` | ... | ... | ... | [ ] |
| **#3** | **`v3.0`** | Refine biên mask bằng SAM + Thêm Public Data cho lớp hiếm (`Bicycle`, `Cyclist`, `Other vehicle`) | ... | ... | ... | [ ] |
