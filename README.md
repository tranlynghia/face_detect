# 🎯 Dự án Nhận diện Khuôn mặt Real-time
````markdown

Hệ thống nhận diện khuôn mặt đơn giản, chạy **real-time qua webcam**, sử dụng:
- 🧠 **InsightFace** để trích xuất đặc trưng khuôn mặt (Face Embeddings)
- 🤖 **Scikit-learn (SVM)** để huấn luyện mô hình phân loại
- 🧍‍♂️ Có thể nhận diện nhiều người đã biết và phân biệt **người lạ (Unknown)**

---

## ⚙️ Yêu cầu cài đặt

Cài đặt các thư viện cần thiết bằng **pip**:

```bash
pip install numpy opencv-python scikit-learn joblib insightface onnxruntime
````

> 💡 **Mẹo:** Nếu bạn có GPU và muốn tăng tốc, hãy cài thêm `onnxruntime-gpu`:
>
> ```bash
> pip install onnxruntime-gpu
> ```

-----

## 🚀 Hướng dẫn sử dụng

Thực hiện lần lượt theo 4 bước dưới đây 👇

### 🧩 Bước 1: Thu thập dữ liệu cho người đầu tiên

1.  Mở file `dataset_colector.py`.
2.  Thay đổi tên người cần thu thập:
    ```python
    person_name = "Ha"
    ```
3.  Chạy script:
    ```bash
    python dataset_colector.py
    ```
4.  Một cửa sổ webcam sẽ mở ra:
      * Nhấn `s` để chụp và lưu ảnh.
      * Chụp khoảng **10–20 ảnh** ở các góc độ, biểu cảm và ánh sáng khác nhau.
      * Nhấn `q` để thoát.
5.  Script sẽ tự động tạo file embedding trung bình tại: `embeddings/Ha.npy`

### 👥 Bước 2: Thu thập dữ liệu cho người tiếp theo

1.  Lặp lại **Bước 1** cho từng người bạn muốn nhận diện.
2.  Đừng quên thay đổi biến `person_name` mỗi lần (ví dụ: `"Tuan"`, `"Linh"`...).

> ✅ **Quan trọng:** Hệ thống cần ít nhất **2 người** để huấn luyện mô hình phân loại.

### 🧠 Bước 3: Huấn luyện mô hình SVM

Sau khi có ít nhất 2 file `.npy` trong thư mục `embeddings`, chạy:

```bash
python training_face.py
```

Script sẽ:

  * Đọc toàn bộ các embedding.
  * Chuẩn hóa dữ liệu.
  * Huấn luyện SVM classifier.
  * Lưu mô hình vào file: `face_classifier.pkl`

Sau khi huấn luyện thành công, bạn sẽ thấy:

```
✅ Saved classifier to face_classifier.pkl
```

### 🎥 Bước 4: Chạy nhận diện khuôn mặt Real-time

1.  Chạy script `detect.py`:
    ```bash
    python detect.py
    ```
2.  Webcam sẽ mở ra và nhận diện các khuôn mặt.
3.  Tên người được hiển thị trên màn hình.
4.  Nếu hệ thống không tự tin → hiển thị "Unknown".
5.  Nhấn `q` để thoát.

-----

## 📁 Cấu trúc và mô tả các file

| File | Mô tả |
| :--- | :--- |
| `dataset_colector.py` | Thu thập ảnh và tạo embedding trung bình cho mỗi người. |
| `training_face.py` | Huấn luyện mô hình SVM và lưu vào `face_classifier.pkl`. |
| `detect.py` | Chạy nhận diện real-time qua webcam. |
| `tools.py` | Tiện ích nhỏ để kiểm tra nội dung file `.npy`. |

-----

## ⚙️ Cấu hình quan trọng

### 🎚️ Ngưỡng nhận diện "Unknown"

Trong file `detect.py`, có biến quan trọng:

```python
# --- HÃY ĐIỀU CHỈNH NGƯỠNG NÀY ---
DECISION_THRESHOLD = 0.6  # <<< BẮT ĐẦU VỚI GIÁ TRỊ NÀY
# ---------------------------------
```

**Ý nghĩa:**

  * Nếu điểm số dự đoán cao nhất **≥** `DECISION_THRESHOLD` → hiển thị tên người đó.
  * Nếu điểm số **\<** `DECISION_THRESHOLD` → hiển thị "Unknown".

**Cách điều chỉnh:**

| Hiện tượng | Cách xử lý |
| :--- | :--- |
| Hệ thống nhận nhầm **người lạ** thành **người quen** | 🔺 **Tăng** `DECISION_THRESHOLD` (ví dụ: `0.7` → `0.8`) |
| Hệ thống nhận nhầm **người quen** thành **"Unknown"** | 🔻 **Giảm** `DECISION_THRESHOLD` (ví dụ: `0.5` → `0.4`) |

-----

## 💡 Gợi ý cải thiện

  * Thu thập dữ liệu trong nhiều điều kiện ánh sáng (sáng, tối).
  * Chụp khuôn mặt ở nhiều góc khác nhau (nghiêng trái, phải, nhìn lên, nhìn xuống).
  * Có thể kết hợp thêm kỹ thuật **face alignment** (căn chỉnh khuôn mặt) trước khi trích xuất embedding để tăng độ chính xác.

-----

## 🏗️ Cấu trúc thư mục mẫu

```
📂 Detect_face
├── dataset_colector.py
├── training_face.py
├── detect.py
├── tools.py
├── dataset/
│   ├── Ha.npy
│   └── Ly_Nghia.npy
├── embeddings/
│   ├── Ha.npy
│   └── Ly_Nghia.npy
│   
├── face_classifier.pkl
└── README.md
```

## 📸 Kết quả minh họa

Khi chạy `detect.py`, hệ thống sẽ hiển thị khung nhận diện cùng tên người được nhận diện real-time.

-----





📅 **Phiên bản:** 1.0  
📚 **Công nghệ:** Python · OpenCV · InsightFace · Scikit-learn

```
```