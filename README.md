# 🚕 AIInAction RoboTaxi Data-Centric — Traffic Segmentation (VinUni Hackathon 2026)

Repository chính thức của đội thi (**Team Seed / `TEAM_ID = 1`**) cho bài toán **Traffic Instance Segmentation** trên đường phố Việt Nam.

---

## 📌 Thông tin cốt lõi (Quick Facts)

| Hạng mục | Quy định của BTC |
| :--- | :--- |
| **Bài toán** | Instance Segmentation cho ảnh giao thông Việt Nam (**11 lớp**) |
| **Đặc thù cuộc thi** | **Data-Centric AI** — Cố định kiến trúc mô hình, chỉ tối ưu và cải thiện **Dữ liệu** |
| **Mô hình cố định** | `yolo26n-seg` (`imgsz = 640`) |
| **Thang điểm** | $\text{Điểm} = 100 \times \text{mask mAP@[.5:.95]}$ (trung bình trên 10 ngưỡng IoU từ `0.50` đến `0.95`) |
| **Seed của đội (`TEAM_ID`)** | **`12`** *(Bắt buộc điền đúng số `12` vào ô `TEAM_ID` trong notebook huấn luyện)* |
| **Quy cách nộp bài** | Nộp file `.zip` ($\le 42\text{ MB}$) chứa **đúng 1 tệp `model.onnx`** (`yolo26n-seg`, `fp32`, `imgsz = 640`) xuất từ notebook mẫu |
| **Giới hạn lượt nộp** | **Tối đa 20 lượt nộp**; chọn **tối đa 2 bài** tính điểm Private LB |
| **Thời hạn (Giờ VN)** | Mở nộp: **09:00 ngày 27/11** $\rightarrow$ Đóng nộp: **10:30 ngày 28/11** (Thuyết trình: **11:30 ngày 28/11**) |
| **Dữ liệu bên ngoài** | **Được phép dùng Public Dataset** *(Bắt buộc ghi rõ nguồn trong báo cáo)* |
| **Thành viên đội (3)** | `@huudang-de` (Pipeline & Train Lead), `@Tuan-Bach` (QC Lead & Hard Cases), `@hungvu208` (Rare Classes & SAM Refine) |

---

## 📂 Cấu trúc tài liệu (Lab Guides & Docs)

Toàn bộ tài liệu hướng dẫn, quy tắc gán nhãn, quy trình QC và phân công nhiệm vụ cho 3 thành viên được chia thành các module trong thư mục [`docs/`](./docs/) để cả nhóm dễ tra cứu trên GitHub:

1. 📘 **[`docs/01_PROBLEM_AND_STRATEGY.md`](./docs/01_PROBLEM_AND_STRATEGY.md)** — Phân tích bài toán, các điểm nghẽn của model `yolo26n-seg (640)` và chiến lược Data-Centric 4 giai đoạn để tối đa hóa `mask mAP@[.5:.95]`.
2. 📏 **[`docs/02_ANNOTATION_RULES.md`](./docs/02_ANNOTATION_RULES.md)** — **Sổ tay Gán nhãn 11 Lớp (Bắt buộc đọc)**: Định nghĩa từng lớp của BTC, bảng phân biệt các ca dễ nhầm lẫn (xe 9–15 chỗ, bán tải, đầu kéo vs rơ-moóc, người dắt xe vs người đi xe).
3. 🛡️ **[`docs/03_QC_GUIDELINE.md`](./docs/03_QC_GUIDELINE.md)** — Quy trình Kiểm soát Chất lượng (QC 3 tầng): Tự động hóa bằng script, quy chuẩn độ mịn đa giác (Polygon tightness) và kiểm duyệt chéo (Cross-review).
4. 👥 **[`docs/04_TEAM_WORKFLOW_AND_TASKS.md`](./docs/04_TEAM_WORKFLOW_AND_TASKS.md)** — Phân chia vai trò & nhiệm vụ chi tiết cho **Team 3 người**, timeline thực chiến **25.5 giờ** (từ 09:00 ngày 27/11 đến 10:30 ngày 28/11) và chiến thuật quản lý 20 lượt nộp.
5. 📦 **[`docs/05_SUBMISSION_AND_REPORT.md`](./docs/05_SUBMISSION_AND_REPORT.md)** — Hướng dẫn chuẩn bị `du_lieu.zip` cho notebook huấn luyện, quy cách xuất & nén **`model.onnx`** ($\le 42\text{ MB}$) để nộp lên hệ thống, quy tắc chọn 2 bài Private LB và mẫu báo cáo thuyết trình 11:30 ngày 28/11.

---

## 🛠️ Công cụ & Cấu hình trong Repo

- [`data.yaml`](./data.yaml): File cấu hình chuẩn 11 lớp theo đúng thứ tự ID `0..10` của BTC.
- [`scripts/qc_check.py`](./scripts/qc_check.py): Script Python tự động kiểm tra toàn bộ tập dữ liệu trước khi train hoặc nén nộp (`du_lieu.zip`):
  - Kiểm tra khớp cặp `images/` và `labels/` (tự động phát hiện thiếu file `.txt` hoặc file rỗng).
  - Kiểm tra định dạng YOLO-seg (`<class_id> <x1> <y1> <x2> <y2> ...`), tọa độ chuẩn hóa trong `[0, 1]`, đa giác suy biến (`< 3` đỉnh).
  - Cảnh báo các polygon vẽ quá thô (ít đỉnh kiểu bounding box) làm tụt điểm `mask mAP@[.5:.95]`.
  - Cảnh báo xung đột ngữ nghĩa: `Pedestrian (8)` đè lên `Motorcycle (4)` / `Bicycle (6)` hoặc trùng lặp nhãn (Duplicate instances).
  - Thống kê phân phối số lượng instance của 11 lớp.

---

## 🚀 Hướng dẫn bắt đầu nhanh (Getting Started)

### 1. Clone repository
```bash
git clone https://github.com/huudang-de/vinuni-hackathon-2026.git
cd vinuni-hackathon-2026
```

### 2. Chạy kiểm tra chất lượng nhãn (Auto-QC) & Thống kê 11 lớp
Đặt dữ liệu theo cấu trúc `dataset/images` và `dataset/labels`, sau đó chạy:
```bash
python scripts/qc_check.py --data-dir ./dataset
```
*(Thêm cờ `--fix-missing-txt` nếu muốn script tự động tạo file `.txt` rỗng cho các ảnh background không có đối tượng).*

### 3. Đóng gói `du_lieu.zip` chuẩn để nộp bài
Xem chi tiết lệnh nén và checklist tại [`docs/05_SUBMISSION_AND_REPORT.md`](./docs/05_SUBMISSION_AND_REPORT.md).
