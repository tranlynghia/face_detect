from insightface.app import FaceAnalysis
import cv2, time, joblib, numpy as np
from sklearn.preprocessing import normalize

# --- HÃY THAY ĐỔI 2 DÒNG NÀY ---
# 1. Đặt ngưỡng (threshold) của bạn
DECISION_THRESHOLD = 0.6  # <<< BẠN CÓ THỂ CHỈNH LẠI NGƯỠNG NÀY
# 2. Đặt đường dẫn đến ảnh bạn muốn nhận diện
IMAGE_PATH = "captured_portraits/1761323695.jpg" 
# Ví dụ: "C:/Users/Ly Nghia/Pictures/test_image.jpg"
# ---------------------------------

# 1. Khởi tạo model và classifier
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))
clf = joblib.load("face_classifier.pkl")

# Lấy số lượng lớp (người) mà mô hình đã học
num_classes = len(clf.classes_)
print(f"Đã tải classifier, được huấn luyện với {num_classes} người: {clf.classes_}")

# 2. Đọc ảnh từ file
print(f"Đang đọc ảnh từ: {IMAGE_PATH}")
frame = cv2.imread(IMAGE_PATH)

if frame is None:
    print(f"Lỗi: không thể đọc được ảnh. Vui lòng kiểm tra lại đường dẫn: {IMAGE_PATH}")
    exit()

# 3. Chạy nhận diện (chỉ 1 lần)
print("Đang tìm kiếm và nhận diện khuôn mặt...")
faces = app.get(frame)

if not faces:
    print("Không tìm thấy khuôn mặt nào trong ảnh.")
    exit()

print(f"Tìm thấy {len(faces)} khuôn mặt. Đang xử lý...")

# 4. Lặp qua từng khuôn mặt và áp dụng logic của bạn
for f in faces:
    x1, y1, x2, y2 = map(int, f['bbox'])
    emb = f['embedding'].reshape(1, -1)
    emb = normalize(emb)

    # --- PHẦN LOGIC MỚI - ĐÃ SỬA LỖI (CHÍNH XÁC NHƯ BẠN YÊU CẦU) ---

    # 1. Lấy "điểm số" (scores) thô
    decision_scores = clf.decision_function(emb)[0]

    # 2. Xử lý logic dựa trên số lượng người
    if num_classes == 2:
        # TRƯỜNG HỢP 2 NGƯỜI:
        max_score = np.abs(decision_scores)
        pred_index = 0 if decision_scores < 0 else 1
        pred_name = clf.classes_[pred_index]
    else:
        # TRƯỜNG HỢP 3+ NGƯỜI:
        pred_index = np.argmax(decision_scores)
        max_score = decision_scores[pred_index]
        pred_name = clf.classes_[pred_index]

    # 3. Kiểm tra với ngưỡng ĐIỂM SỐ
    if max_score >= DECISION_THRESHOLD:
        # Nếu điểm đủ cao, giữ nguyên tên dự đoán
        color = (0, 255, 0)  # Màu xanh cho người quen
    else:
        # Nếu điểm không đủ cao, gán là "Unknown"
        pred_name = "Unknown"
        color = (0, 0, 255)  # Màu đỏ cho người lạ

    # --- KẾT THÚC PHẦN CẬP NHẬT ---

    # Hiển thị tên và điểm số (để dễ debug)
    text = f"{pred_name} ({max_score:.2f})"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# 5. Lưu và hiển thị kết quả
output_path = "ket_qua_nhan_dien.jpg"
cv2.imwrite(output_path, frame)

print(f"✅ Xử lý xong! Đã lưu kết quả vào file: {output_path}")

# Hiển thị ảnh kết quả
cv2.imshow("Ket qua nhan dien", frame)
print("Nhấn phím bất kỳ để thoát...")
cv2.waitKey(0)
cv2.destroyAllWindows()
