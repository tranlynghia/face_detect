from insightface.app import FaceAnalysis
import cv2, time, joblib, numpy as np
from sklearn.preprocessing import normalize

# --- HÃY ĐIỀU CHỈNH NGƯỠNG NÀY ---
DECISION_THRESHOLD = 0.6  # <<< BẮT ĐẦU VỚI GIÁ TRỊ NÀY
# ---------------------------------

app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))
clf = joblib.load("face_classifier.pkl")

# Lấy số lượng lớp (người) mà mô hình đã học
num_classes = len(clf.classes_)
print(f"Đã tải classifier, được huấn luyện với {num_classes} người: {clf.classes_}")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    faces = app.get(frame)

    for f in faces:
        x1, y1, x2, y2 = map(int, f['bbox'])
        emb = f['embedding'].reshape(1, -1)
        emb = normalize(emb)

        # --- PHẦN LOGIC MỚI - ĐÃ SỬA LỖI ---

        # 1. Lấy "điểm số" (scores) thô
        decision_scores = clf.decision_function(emb)[0]

        # 2. Xử lý logic dựa trên số lượng người
        if num_classes == 2:
            # TRƯỜNG HỢP 2 NGƯỜI:
            # decision_scores là một SỐ DUY NHẤT (scalar)
            # Điểm tin cậy là giá trị tuyệt đối của số đó
            max_score = np.abs(decision_scores)
            # Quyết định dựa trên dấu (âm hay dương)
            pred_index = 0 if decision_scores < 0 else 1
            pred_name = clf.classes_[pred_index]
        else:
            # TRƯỜNG HỢP 3+ NGƯỜI:
            # decision_scores là một MẢNG (array)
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

    cv2.imshow("Realtime Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

