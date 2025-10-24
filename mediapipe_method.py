import cv2
import time
import os
import mediapipe as mp
import numpy as np

# --- CÁC THAM SỐ CẤU HÌNH ---
SAVE_DIR = "captured_portraits" # Đổi tên thư mục
CAPTURE_INTERVAL = 5.0 
OUTPUT_SIZE = (640, 640) # Kích thước chuẩn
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
    
    # Tính tỷ lệ scale
    scale = min(target_w / w, target_h / h)
    
    # Tính kích thước mới
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize ảnh theo tỷ lệ
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Tạo một canvas (khung) màu đen
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Tính toán vị trí để paste ảnh đã resize vào giữa canvas
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    
    # Paste ảnh vào
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    
    return canvas

# 1. Khởi tạo MediaPipe Face Detection (siêu nhẹ)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)
print("Đã tải MediaPipe Face Detector.")

# 2. Mở camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Lỗi: Không thể mở camera.")
    exit()

# 3. Tạo thư mục lưu ảnh
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Sẽ lưu ảnh vào thư mục: {SAVE_DIR}")

# 4. Khởi tạo timer
last_capture_time = 0.0

print("Nhấn 'q' để thoát.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Lỗi: Không thể đọc frame từ camera.")
        break
    
    frame_h, frame_w, _ = frame.shape
    
    current_time = time.time()
    time_since_last_capture = current_time - last_capture_time
    can_capture = time_since_last_capture >= CAPTURE_INTERVAL

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = face_detection.process(rgb_frame)

    if results.detections:
        detection = results.detections[0]
        
        # 1. Lấy tọa độ bounding box (bbox) của KHUÔN MẶT
        bboxC = detection.location_data.relative_bounding_box
        x1_face = int(bboxC.xmin * frame_w)
        y1_face = int(bboxC.ymin * frame_h)
        w_face = int(bboxC.width * frame_w)
        h_face = int(bboxC.height * frame_h)
        x2_face = x1_face + w_face
        y2_face = y1_face + h_face
        
        cx_face = (x1_face + x2_face) // 2

        # 2. KIỂM TRA LOGIC CHỤP ẢNH
        if can_capture:
            print(f"Phát hiện khuôn mặt, đã đủ {CAPTURE_INTERVAL}s. Đang chụp ảnh chân dung...")
            
            # --- LOGIC CROP CHÂN DUNG ---
            
            # 3. Tính toán vùng crop chân dung
            y1_portrait = y1_face - int(h_face * HEADROOM_FACTOR)
            y2_portrait = y2_face + int(h_face * CHEST_FACTOR)
            h_portrait = y2_portrait - y1_portrait
            
            x1_portrait = cx_face - (h_portrait // 2)
            x2_portrait = cx_face + (h_portrait // 2)

            # 4. Đảm bảo các tọa độ không đi ra ngoài khung hình
            y1_final = max(0, y1_portrait)
            y2_final = min(frame_h, y2_portrait)
            x1_final = max(0, x1_portrait)
            x2_final = min(frame_w, x2_portrait)
            
            # 5. CẮT (CROP) ẢNH CHÂN DUNG TỪ KHUNG HÌNH GỐC
            portrait_crop = frame[y1_final:y2_final, x1_final:x2_final]

            if portrait_crop.shape[0] > 0 and portrait_crop.shape[1] > 0:
                
                # 6. RESIZE VÀ THÊM ĐỆM (KHÔNG BÓP HÌNH)
                final_image = resize_and_pad(portrait_crop, OUTPUT_SIZE)
                
                # 7. LƯU FILE (file final_image đã chuẩn 640x640)
                filename = f"{SAVE_DIR}/{int(current_time)}.jpg"
                cv2.imwrite(filename, final_image)
                print(f"✅ Đã lưu ảnh: {filename}")
                
                # 8. RESET TIMER
                last_capture_time = current_time
            
            # Vẽ Bbox màu đỏ (báo hiệu vừa chụp)
            cv2.rectangle(frame, (x1_face, y1_face), (x2_face, y2_face), (0, 0, 255), 3)
            cv2.putText(frame, "CAPTURED!", (x1_face, y1_face - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        else:
            # Nếu chưa đủ 5s, vẽ Bbox màu xanh
            cooldown_remaining = CAPTURE_INTERVAL - time_since_last_capture
            text = f"Cooldown: {cooldown_remaining:.1f}s"
            cv2.rectangle(frame, (x1_face, y1_face), (x2_face, y2_face), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1_face, y1_face - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("MediaPipe Portrait Capture (Padded)", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_detection.close()
print("Chương trình đã đóng.")
