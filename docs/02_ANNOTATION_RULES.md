# 📏 Bài 2: Quy tắc Gán nhãn 11 Lớp (Official Annotation Rules)

> [⬅️ Quay lại Phân tích & Chiến lược](./01_PROBLEM_AND_STRATEGY.md) | [Tiếp theo: Quy trình QC 3 Tầng ➡️](./03_QC_GUIDELINE.md)

Tài liệu này tổng hợp **chính xác 100% quy định của Ban Tổ Chức** cho 11 lớp phân đoạn (`instance segmentation`). Mọi thành viên trong nhóm bắt buộc tuân thủ cùng một tiêu chuẩn để tránh mâu thuẫn nhãn (label noise).

---

## 1. Bảng Định nghĩa Chuẩn 11 Lớp (ID từ `0` đến `10`)

Thứ tự ID là **cố định**, nhãn lưu theo định dạng đa giác YOLO-seg (`<class_id> <x1> <y1> <x2> <y2> ...`).

| Class ID | Tên tiếng Anh | Tên tiếng Việt | Định nghĩa chính thức của BTC |
| :---: | :--- | :--- | :--- |
| **`0`** | `Car` | **Ô tô con** | Sedan, SUV, minivan, xe 7 chỗ, **bán tải**, taxi, **xe điện du lịch**, **xe cứu thương dạng van**, **xe 9–15 chỗ**. |
| **`1`** | `Bus` | **Xe buýt / xe khách** | Xe buýt, xe khách **từ 16 chỗ trở lên**. *(Lưu ý: Xe 9–15 chỗ thuộc lớp `0: Car`)*. |
| **`2`** | `Truck` | **Xe tải** | Xe tải các cỡ, xe ben, xe bồn, xe cứu hỏa, **đầu kéo (chỉ phần cabin và thân đầu kéo)**. |
| **`3`** | `Other vehicle` | **Phương tiện khác** | Ba gác máy, xích lô, xe lam, xe công trình, xe máy cày, **rơ-moóc và sơ-mi rơ-moóc**, mọi phương tiện không thuộc lớp khác. |
| **`4`** | `Motorcycle` | **Xe máy (không người)** | Xe máy, xe tay ga, **xe điện 2 bánh kiểu xe máy**, không có người ngồi (**đang đỗ hoặc đang dắt**). |
| **`5`** | `Motorcyclist` | **Xe máy (có người)** | Xe máy có **ít nhất một người ngồi**: **một instance duy nhất phủ cả xe và mọi người trên xe**. |
| **`6`** | `Bicycle` | **Xe đạp (không người)** | Xe đạp, **xe đạp điện kiểu xe đạp**, không có người (**đang đỗ hoặc đang dắt**). |
| **`7`** | `Cyclist` | **Xe đạp (có người)** | Xe đạp có người đi: **một instance duy nhất phủ cả xe đạp và người**. |
| **`8`** | `Pedestrian` | **Người đi bộ** | Mọi người **không ngồi trên phương tiện**: đi bộ, đứng, ngồi, trẻ em, **người dắt xe**. |
| **`9`** | `Sign` | **Biển báo** | Biển báo hiệu đường bộ, biển chỉ dẫn, biển phụ giao thông *(không bao gồm cột đỡ)*. |
| **`10`** | `Traffic light` | **Đèn giao thông** | **Cả hộp đèn tín hiệu (xe cộ, người đi bộ)**, không bao gồm cột/trụ đỡ. |

---

## 2. Sổ tay Phân xử 7 Trường hợp Biên (Critical Edge Cases)

Đây là 7 tình huống gây mất điểm nhiều nhất nếu các thành viên gán không đồng nhất:

### ⚠️ Case 1: Xe khách nhỏ 9–15 chỗ & Xe Van (Ford Transit, Hyundai Solati, Limousine, Cứu thương)
- **QUY TẮC:** Gán vào **`0: Car` (Ô tô con)**.
- **TUYỆT ĐỐI KHÔNG** gán vào `1: Bus` (chỉ dành cho xe từ 16 chỗ trở lên như xe buýt buýt nhanh, Hyundai County 29 chỗ, Universe 45 chỗ).

### ⚠️ Case 2: Xe bán tải (Pickup Truck: Ford Ranger, Hilux, Triton...)
- **QUY TẮC:** Gán vào **`0: Car` (Ô tô con)** (dù có nắp thùng kín hay thùng hở).
- **TUYỆT ĐỐI KHÔNG** gán vào `2: Truck`.

### ⚠️ Case 3: Xe đầu kéo Container (Tractor-Trailer)
- **QUY TẮC:** Phải tách thành **2 instance riêng biệt**:
  1. Phần **cabin + thân đầu kéo** phía trước $\rightarrow$ Gán là **`2: Truck`**.
  2. Phần **rơ-moóc / sơ-mi rơ-moóc (thùng container + khung gầm rơ-moóc)** phía sau $\rightarrow$ Gán là **`3: Other vehicle`**.

### ⚠️ Case 4: Người đang DẮT xe máy hoặc xe đạp (Không ngồi trên yên xe)
- **QUY TẮC:** Khi một người đứng/đi dưới đất và dắt xe bên cạnh, tách thành **2 instance riêng biệt**:
  1. Người dắt xe $\rightarrow$ Gán là **`8: Pedestrian`**.
  2. Chiếc xe đang được dắt $\rightarrow$ Gán là **`4: Motorcycle`** (nếu là xe máy) hoặc **`6: Bicycle`** (nếu là xe đạp).

### ⚠️ Case 5: Nhiều người cùng ngồi trên 1 xe máy / xe đạp (Chở gia đình, trẻ em, hàng hóa)
- **QUY TẮC:** Gộp tất cả vào **1 instance duy nhất** (`5: Motorcyclist` hoặc `7: Cyclist`).
- Đa giác phải bao trọn: **Xe + Người cầm lái + Tất cả người ngồi sau/ngồi trước (kể cả trẻ em) + Ba lô/đồ đạc trên người/xe**.
- **TUYỆT ĐỐI KHÔNG** gán riêng người ngồi sau thành `8: Pedestrian` và không tách thành 2 instance `Motorcyclist` trên cùng 1 xe.

### ⚠️ Case 6: Phân biệt Xe máy điện vs Xe đạp điện
- **Dáng xe máy điện** (sàn để chân rộng, yếm quây như VinFast Klara/Feliz/Evo, Vespa điện, Xmen, Gogo):
  - Không người ngồi $\rightarrow$ **`4: Motorcycle`**
  - Có người ngồi $\rightarrow$ **`5: Motorcyclist`**
- **Dáng xe đạp điện** (khung thanh mảnh kiểu xe đạp, có bàn đạp trợ lực hoặc giỏ trước kiểu Asama, Nijia nhỏ):
  - Không người ngồi $\rightarrow$ **`6: Bicycle`**
  - Có người ngồi $\rightarrow$ **`7: Cyclist`**

### ⚠️ Case 7: Biển báo (`9: Sign`) & Đèn giao thông (`10: Traffic light`)
- **`9: Sign`:** Chỉ vẽ viền ôm sát mặt biển báo giao thông (tròn, tam giác, chữ nhật, bát giác). Không vẽ cột sắt, không gán biển hiệu quảng cáo của cửa hàng hai bên đường. Nếu trên 1 cột có 2 biển báo tách rời nhau (ví dụ biển chính + biển phụ bên dưới), vẽ **2 instance riêng biệt**.
- **`10: Traffic light`:** Vẽ ôm sát **toàn bộ hộp đèn tín hiệu** (cả đèn cho xe cộ lẫn hộp đèn cho người đi bộ). Không vẽ cột đèn, cần đèn hoặc dây cáp treo.

---

## 3. Quy chuẩn Kỹ thuật khi Vẽ Mask Đa giác (Polygon Geometry Rules)

Để tối đa hóa **`mask mAP@[.5:.95]`**:

1. **Độ bám biên (Tightness):**
   - Đa giác phải bám sát rìa vật thể, đặc biệt ở các vùng lõm: khoảng trống giữa đầu người lái và gương xe, khoảng trống dưới gầm xe hoặc giữa bánh trước và bánh sau.
   - Không vẽ bao gồm bóng đổ (shadow) trên mặt đường hoặc vệt lóa sáng (glare/light beam) của đèn pha ban đêm.
2. **Xử lý che khuất (Occlusion):**
   - Chỉ vẽ phần diện tích **nhìn thấy được (visible region)** của đối tượng phía sau, không vẽ đè lên đối tượng đứng chắn phía trước.
   - Nếu một xe ở phía sau bị một cột điện nhỏ hoặc người đi bộ cắt ngang làm đôi nhưng vẫn rõ ràng là 1 chiếc xe: Trong định dạng YOLO-seg (1 dòng = 1 đa giác liên thông), hãy nối qua cầu nối mảnh hoặc chỉ lấy phần thân chính lớn nhất nếu mảnh kia quá nhỏ (< 5% diện tích).
3. **Ảnh không có đối tượng (Background image):**
   - Vẫn phải giữ ảnh trong `images/` và tạo một file `.txt` **rỗng (0 byte)** trùng tên trong `labels/`.
