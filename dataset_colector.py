from insightface.app import FaceAnalysis
import cv2, os
import numpy as np

app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))

person_name = "Ha"
save_dir = f"dataset/{person_name}"
embed_dir = "embeddings"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(embed_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0
embeds = []  # Danh sách để lưu trữ embeddings

print("Nhấn 's' để chụp ảnh, 'q' để thoát và lưu embedding.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Tạm thời vẽ lên khung hình, nhưng chưa xử lý
    temp_frame = frame.copy()
    faces_preview = app.get(temp_frame)
    for f in faces_preview:
        x1, y1, x2, y2 = map(int, f['bbox'])
        cv2.rectangle(temp_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Collect Faces", temp_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):  # Khi nhấn 's'
        faces = app.get(frame)  # Chạy get() trên frame gốc
        if len(faces) == 1:  # Chỉ lưu nếu có đúng 1 khuôn mặt
            f = faces[0]
            x1, y1, x2, y2 = map(int, f['bbox'])
            face_crop = frame[y1:y2, x1:x2]

            # 1. Lưu ảnh crop (để kiểm tra)
            path = os.path.join(save_dir, f"{count:04d}.jpg")
            cv2.imwrite(path, face_crop)

            # 2. Lưu embedding
            embeds.append(f['embedding'])

            print(f"Đã chụp ảnh {count:04d}.jpg | Tổng số ảnh: {len(embeds)}")
            count += 1
        elif len(faces) > 1:
            print("Lỗi: Phát hiện nhiều hơn 1 khuôn mặt. Vui lòng thử lại.")
        else:
            print("Lỗi: Không phát hiện thấy khuôn mặt.")

    elif key == ord('q'):  # Khi nhấn 'q'
        break

cap.release()
cv2.destroyAllWindows()

# Tính toán và lưu embedding trung bình khi thoát
if embeds:
    mean_emb = np.mean(np.stack(embeds), axis=0)
    np.save(os.path.join(embed_dir, f"{person_name}.npy"), mean_emb)
    print(f"✅ Đã lưu {count} ảnh trong {save_dir}")
    print(f"✅ Đã lưu embedding trung bình tại: embeddings/{person_name}.npy")
else:
    print("Không có ảnh nào được chụp.")