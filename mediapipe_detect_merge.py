import cv2
import time
import os
import mediapipe as mp
import numpy as np
import joblib
from insightface.app import FaceAnalysis
from sklearn.preprocessing import normalize

# --- CÁC THAM SỐ CẤU HÌNH ---
# 1. Ngưỡng (threshold) của bạn
DECISION_THRESHOLD = 0.8  # <<< BẠN CÓ THỂ CHỈNH LẠI NGƯỠNG NÀY

# 2. Kích thước chuẩn cho Tầng 2 (phải khớp với det_size của InsightFace)
OUTPUT_SIZE = (640, 640) 

# 3. Cấu hình crop chân dung
HEADROOM_FACTOR = 0.75
CHEST_FACTOR = 1.25
# ---------------------------------

def resize_and_pad(image, target_size):
    """
    Resize ảnh theo tỷ lệ và thêm đệm (padding) màu đen
    để đạt được target_size mà không làm méo (bóp) ảnh.
    """
    target_w, target_h = target_size
    h, w, _ = image.shape
    
    # Tránh lỗi chia cho 0 nếu crop bị rỗng
    if h == 0 or w == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    return canvas

# --- KHỞI TẠO CÁC MODEL ---

# 1. TẦNG 1: Khởi tạo MediaPipe Face Detection (siêu nhẹ)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)
print("Đã tải Tầng 1 (MediaPipe Detector).")

# 2. TẦNG 2: Khởi tạo InsightFace (nặng) và Classifier
app = FaceAnalysis(name='buffalo_l')
# Cài đặt det_size = OUTPUT_SIZE để nó tối ưu cho ảnh crop 640x640
app.prepare(ctx_id=0, det_size=OUTPUT_SIZE) 
clf = joblib.load("face_classifier.pkl")
num_classes = len(clf.classes_)
print(f"Đã tải Tầng 2 (InsightFace & Classifier {num_classes} người).")

# 3. Mở camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Lỗi: Không thể mở camera.")
    exit()

print("Bắt đầu nhận diện real-time... (Nhấn 'q' để thoát)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Lỗi: Không thể đọc frame.")
        break
    
    frame_h, frame_w, _ = frame.shape
    
    # --- TẦNG 1: PHÁT HIỆN BẰNG MEDIAPIPE ---
    
    # Chuyển sang RGB cho MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    # Biến tạm để lưu kết quả nhận diện
    pred_name = "..."
    color = (255, 255, 255) # Màu trắng (chờ)
    text = ""

    if results.detections:
        detection = results.detections[0]
        
        # 1. Lấy tọa độ khuôn mặt (từ MediaPipe)
        bboxC = detection.location_data.relative_bounding_box
        x1_face = int(bboxC.xmin * frame_w)
        y1_face = int(bboxC.ymin * frame_h)
        w_face = int(bboxC.width * frame_w)
        h_face = int(bboxC.height * frame_h)
        x2_face = x1_face + w_face
        y2_face = y1_face + h_face
        cx_face = (x1_face + x2_face) // 2

        # 2. Tính toán vùng crop chân dung (logic từ file 1)
        y1_portrait = y1_face - int(h_face * HEADROOM_FACTOR)
        y2_portrait = y2_face + int(h_face * CHEST_FACTOR)
        h_portrait = y2_portrait - y1_portrait
        
        x1_portrait = cx_face - (h_portrait // 2)
        x2_portrait = cx_face + (h_portrait // 2)

        # 3. Đảm bảo tọa độ hợp lệ
        y1_final = max(0, y1_portrait)
        y2_final = min(frame_h, y2_portrait)
        x1_final = max(0, x1_portrait)
        x2_final = min(frame_w, x2_portrait)
        
        # 4. Cắt (crop) ảnh chân dung từ khung hình gốc
        portrait_crop = frame[y1_final:y2_final, x1_final:x2_final]

        if portrait_crop.shape[0] > 0 and portrait_crop.shape[1] > 0:
            
            # 5. Resize và Pad ảnh crop thành 640x640 (không méo)
            final_image_padded = resize_and_pad(portrait_crop, OUTPUT_SIZE)
            
            # --- TẦNG 2: NHẬN DIỆN BẰNG INSIGHTFACE ---
            
            # 6. Chạy InsightFace CHỈ trên ảnh crop 640x640 (rất nhanh)
            faces_in_crop = app.get(final_image_padded)
            
            if faces_in_crop:
                # 7. Lấy embedding
                f = faces_in_crop[0]
                emb = f['embedding'].reshape(1, -1)
                emb = normalize(emb)

                # 8. ÁP DỤNG LOGIC NHẬN DIỆN (từ file 2)
                decision_scores = clf.decision_function(emb)[0]

                if num_classes == 2:
                    max_score = np.abs(decision_scores)
                    pred_index = 0 if decision_scores < 0 else 1
                    pred_name = clf.classes_[pred_index]
                else:
                    pred_index = np.argmax(decision_scores)
                    max_score = decision_scores[pred_index]
                    pred_name = clf.classes_[pred_index]

                # 9. Kiểm tra ngưỡng (threshold)
                if max_score >= DECISION_THRESHOLD:
                    color = (0, 255, 0)  # Xanh
                else:
                    pred_name = "Unknown"
                    color = (0, 0, 255)  # Đỏ
                
                text = f"{pred_name} ({max_score:.2f})"
            else:
                # InsightFace không tìm thấy mặt (dù Mediapipe thấy)
                text = "No face (Insight)"
                color = (0, 255, 255) # Vàng
        
        # VẼ KẾT QUẢ LÊN KHUNG HÌNH GỐC
        # Vẽ tại tọa độ của Mediapipe
        cv2.rectangle(frame, (x1_face, y1_face), (x2_face, y2_face), color, 2)
        cv2.putText(frame, text, (x1_face, y1_face - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Hiển thị khung hình GỐC
    cv2.imshow("Realtime Hybrid Recognition (Mediapipe + InsightFace)", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Dọn dẹp
cap.release()
cv2.destroyAllWindows()
face_detection.close()
print("Chương trình đã đóng.")
