# 📦 Bài 5: Quy chế Nộp bài (`model.onnx`), Lịch trình & Báo cáo Thuyết trình

> [⬅️ Quay lại Phân công Nhiệm vụ 3 Người](./04_TEAM_WORKFLOW_AND_TASKS.md) | [🏠 Về trang chủ README](../README.md)

---

## 1. Lịch trình Cuộc thi (Giờ Việt Nam)

| Mốc thời gian | Sự kiện | Hành động bắt buộc của Đội |
| :---: | :--- | :--- |
| **09:00 ngày 27/11** | **Mở nộp bài** | Nộp ngay **Baseline v1** (Lượt 1/20) trong buổi sáng để kiểm tra toàn bộ luồng xuất `model.onnx` và lấy điểm mốc trên Public LB. |
| **09:30 ngày 28/11** | *(Mốc an toàn nội bộ — Trước giờ đóng 1 tiếng)* | **Chốt lượt nộp cuối cùng!** Vì hàng đợi chấm lần lượt và mỗi đội chỉ có 1 bài đang chấm tại một thời điểm, **tuyệt đối không để đến sát 10:30 mới nộp**. |
| **10:30 ngày 28/11** | **Đóng nộp bài** | Đã tích chọn xong **2 bài tốt nhất** để tính điểm Private Leaderboard trước 10:30. |
| **11:00 ngày 28/11** | **Công bố BXH Private** | Kiểm tra kết quả chung cuộc. |
| **11:30 ngày 28/11** | **Bắt đầu thuyết trình giải pháp** | Trình bày slide báo cáo chiến lược Data-Centric, quy trình QC 3 tầng, phân tích lỗi và danh mục Public Dataset đã sử dụng. |

---

## 2. Quy định Nộp bài Chính thức của BTC (Cực kỳ quan trọng)

### 2.1. Phân biệt `du_lieu.zip` và Tệp `.zip` Nộp Chấm Điểm
Luồng làm việc gồm **2 bước đóng gói**:
1. **Bước A — Đóng gói Dữ liệu (`du_lieu.zip`) đưa vào Notebook Mẫu:**
   ```text
   du_lieu.zip
   ├── images/          # Ảnh .jpg / .png
   ├── labels/          # Một tệp .txt cho mỗi ảnh (ảnh không có object -> tệp .txt rỗng)
   └── data.yaml        # (Tùy chọn)
   ```
   Đưa `du_lieu.zip` vào notebook mẫu của BTC, điền đúng **`TEAM_ID = 1`** để huấn luyện `yolo26n-seg (imgsz = 640)` và xuất ra tệp **`model.onnx`** (`fp32`, `imgsz = 640`).
2. **Bước B — Đóng gói Model (`submission.zip`) để Upload lên Web Chấm Điểm:**
   - Nộp **một tệp `.zip` (dung lượng tối đa `42 MB`)** chứa **đúng một tệp `model.onnx`**:
     ```text
     submission.zip (<= 42 MB)
     └── model.onnx
     ```
   - `model.onnx` phải là ONNX của `yolo26n-seg`, xuất bằng đúng **notebook mẫu (`fp32`, `imgsz = 640`)** với **`TEAM_ID = 1`**.

### 2.2. Các Quy tắc Sống còn trên Hệ thống Nộp bài
- **Giới hạn số lượt:** Mỗi đội có **20 lượt nộp** trong suốt cuộc thi.
- **Cơ chế hoàn lượt:** Bài sai định dạng, sai kiến trúc hoặc quá thời gian sẽ bị từ chối kèm lý do và **không tốn lượt**.
- **Hàng đợi chấm (Queue):** Mỗi đội **chỉ có một bài đang chấm tại một thời điểm**; hệ thống xếp hàng đợi chấm lần lượt $\rightarrow$ **Đừng bao giờ đợi đến phút chót (sát 10:30 ngày 28/11)** vì nghẽn hàng đợi toàn giải sẽ khiến bài không kịp chấm xong trước giờ đóng!
- **Chọn bài tính điểm Private LB:**
  - Chọn **tối đa 2 bài** để tính điểm Private trước khi đóng nộp bài (`10:30 ngày 28/11`).
  - Nếu không chọn, hệ thống tự động lấy **2 bài đã chấm gần nhất**.
  - *Chiến thuật chọn 2 bài:*
    - **Bài 1 (An toàn / Generalization cao nhất):** Bản model có điểm **Golden Validation Set** nội bộ cao nhất + phân phối dữ liệu cân bằng cả 11 lớp.
    - **Bài 2 (Tối ưu Public LB):** Bản model có điểm **Public Leaderboard** cao nhất.
- **CẤM TUYỆT ĐỐI sao chép/chia sẻ checkpoint:**
  - *"Không nộp trùng checkpoint của đội khác: đội sao chép bị trừ 10 điểm và 2 lượt, đội gốc bị trừ 10 điểm và 1 lượt."*
  - Bảo mật tuyệt đối các file `.pt`, `model.onnx` và link Google Drive/Colab/Kaggle của đội!

---

## 3. Lệnh Đóng gói Chuẩn Không Lỗi Định dạng

### 3.1. Trước khi đưa dữ liệu vào Notebook huấn luyện
1. Kiểm tra dữ liệu sạch 100% lỗi định dạng:
   ```bash
   python scripts/qc_check.py --data-dir ./dataset --fix-missing-txt
   ```
2. Nén `du_lieu.zip`:
   - **PowerShell (Windows):**
     ```powershell
     Compress-Archive -Path .\dataset\images, .\dataset\labels, .\data.yaml -DestinationPath .\du_lieu.zip -Force
     ```
   - **Bash (Linux / macOS / Git Bash):**
     ```bash
     cd dataset && zip -r ../du_lieu.zip images/ labels/ ../data.yaml && cd ..
     ```

### 3.2. Đóng gói `model.onnx` sau khi xuất từ Notebook mẫu
Đảm bảo bên trong file `.zip` nộp lên hệ thống **chỉ có duy nhất 1 file `model.onnx` ở cấp gốc** (không bọc thêm thư mục con, không kèm file `.pt` hay `.DS_Store`):

- **PowerShell (Windows):**
  ```powershell
  Compress-Archive -Path .\model.onnx -DestinationPath .\submission_v1.zip -Force
  ```
- **Bash / Python (Trong Colab / Kaggle Notebook):**
  ```python
  import zipfile, os
  assert os.path.exists("model.onnx"), "Chưa tìm thấy model.onnx!"
  with zipfile.ZipFile("submission.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
      zf.write("model.onnx", arcname="model.onnx")
  size_mb = os.path.getsize("submission.zip") / (1024 * 1024)
  print(f"Created submission.zip ({size_mb:.2f} MB) - Ready to upload (Limit <= 42 MB)")
  assert size_mb <= 42.0, "File zip vượt quá 42 MB!"
  ```

---

## 4. Checklist Trước Mỗi Lần Bấm Nộp (20-Submission Budget Checklist)

- [ ] **1. Kiểm tra `TEAM_ID`:** Trong notebook mẫu đã điền đúng `TEAM_ID = 1` chưa?
- [ ] **2. Kiểm tra Export Config:** `model.onnx` đã được xuất đúng từ code của notebook mẫu (`yolo26n-seg`, `fp32`, `imgsz = 640`) chưa?
- [ ] **3. Kiểm tra Cấu trúc `.zip`:** Mở file `.zip` xem bên trong có **đúng 1 tệp duy nhất tên là `model.onnx`** và dung lượng `< 42 MB` chưa?
- [ ] **4. Kiểm tra Golden Val:** Điểm `mask mAP@[.5:.95]` trên tập Golden Val nội bộ có cải thiện hoặc cải thiện AP ở các lớp hiếm so với lần nộp trước không?
- [ ] **5. Ghi nhật ký lượt nộp:** Lưu lại tên file (`submission_run01.zip` ... `submission_run20.zip`) kèm version dataset để biết chính xác bài nào cần tick chọn cho Private LB trước 10:30 sáng 28/11.

---

## 5. Nhật ký Sử dụng Public Dataset & Khung Thuyết trình (11:30 ngày 28/11)

### 5.1. Bảng ghi nhận Public Dataset (Bắt buộc có trong báo cáo)
| STT | Tên Bộ dữ liệu Public | Nguồn / URL | Giấy phép | Số ảnh sử dụng | Các lớp được bổ sung | Cách chuẩn hóa về 11 lớp của BTC |
| :-: | :--- | :--- | :---: | :-: | :--- | :--- |
| 1 | **Vietnam Traffic Sign Detection** | `https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam` | Public / Open | `1,500` (lọc trùng `cosine_sim <= 0.75`) | `9: Sign` + các phương tiện VN (`0, 1, 2, 4, 5, 8, 10`) | Map 82 lớp biển báo về `9: Sign` + cắt viền bằng `SAM 2`; gán tự động phương tiện bằng `yolo11x-seg` + gộp `5: Motorcyclist`, `7: Cyclist` + Mask NMS |
| 2 | **COCO 2017 (`val2017` Street Subset)** | `https://cocodataset.org/` (`val2017.zip`) | CC BY 4.0 | `~900` | `0: Car`, `1: Bus`, `2: Truck`, `4: Motorcycle`, `5: Motorcyclist`, `6: Bicycle`, `7: Cyclist`, `8: Pedestrian`, `9: Sign`, `10: Traffic light` | Lọc riêng ảnh giao thông; map ID về 11 lớp BTC; tự động gộp `person + motorcycle/bicycle` theo tư thế ngồi; điền khuyết `Sign`/`Traffic light`; tách bán tải/van về `0: Car`; lọc bỏ mask `< 64 px` |
| 3 | **Open-Vocabulary + SAM 2 Curation** | `Ultralytics YOLOv8x-Worldv2` + `Meta SAM 2` | Apache 2.0 / Open | Trên `~2,322` ảnh | `3: Other vehicle`, `9: Sign` (biển chỉ dẫn/công trường), `0: Car` (bán tải/van) | Tự động phát hiện và cắt polygon khít theo quy ước 11 lớp BTC (cắt bỏ cột biển báo, không gán đè lên phương tiện đã có) |

### 5.2. Khung Slide Thuyết trình Giải pháp (Chuẩn bị trước 11:00 ngày 28/11)
1. **Slide 1 — Phân tích Bài toán & EDA:** Thống kê mất cân bằng lớp ban đầu và các lỗi nhãn phát hiện được trong tập gốc.
2. **Slide 2 — Hệ thống Quy chuẩn 11 Lớp & 7 Edge Cases:** Cách đội giải quyết triệt để các ca nhập nhằng (xe 9–15 chỗ/bán tải $\rightarrow$ `Car`, tách đầu kéo `Truck` vs rơ-moóc `Other vehicle`, tách người dắt xe `Pedestrian` vs gộp người ngồi trên xe `Motorcyclist`).
3. **Slide 3 — Quy trình QC 3 Tầng (Auto-QC Script + Cross-Review + Model-in-the-Loop):** Minh họa ảnh Trước vs Sau khi làm sạch và refine viền mask bằng SAM để ăn điểm `mAP@[.75:.95]`.
4. **Slide 4 — Chiến lược Cân bằng Lớp & Public Dataset:** Bảng nguồn dữ liệu public hợp lệ và mức tăng AP của từng lớp qua các vòng lặp (`v1` $\rightarrow$ `v2` $\rightarrow$ `v3` $\rightarrow$ `Final`).
