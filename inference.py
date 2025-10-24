import cv2
import logging
import argparse
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from config import data_config
from helpers import get_model, draw_bbox_gaze
import uniface
import sys
from pathlib import Path
import time

YOLOV5_PATH = str(Path(__file__).resolve().parent / "yolov5")
sys.path.insert(0, YOLOV5_PATH)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(message)s')


def parse_args():
    parser = argparse.ArgumentParser(description="Gaze estimation inference with object detection for video")
    parser.add_argument("--model", type=str, default="resnet34")
    parser.add_argument("--weight", type=str, default="weights/resnet34.pt")
    parser.add_argument("--view", action="store_true", default=True)
    parser.add_argument("--source", type=str, default="0",  # <--- ĐÃ SỬA THÀNH CHỈ SỐ WEBCAM
                        help="Video file path or camera index (0 for webcam)")
    parser.add_argument("--output", type=str, default="out_0708_2.mp4",
                        help="Output video file path (optional)")
    parser.add_argument("--dataset", type=str, default="gaze360")
    parser.add_argument("--yolo_model", type=str, default="yolov5s.pt")
    parser.add_argument("--fps", type=int, default=30,
                        help="Output video FPS")
    parser.add_argument("--skip_frames", type=int, default=1,
                        help="Process every N frames (for performance)")
    parser.add_argument("--max_frames", type=int, default=-1,
                        help="Maximum frames to process (-1 for unlimited)")

    args = parser.parse_args()

    if args.dataset in data_config:
        cfg = data_config[args.dataset]
        args.bins = cfg["bins"]
        args.binwidth = cfg["binwidth"]
        args.angle = cfg["angle"]
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    return args


def pre_process(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return tf(image).unsqueeze(0)


def is_looking_at(face_bbox, pitch, yaw, object_bbox):
    x1, y1, x2, y2 = map(int, face_bbox[:4])
    face_ctr = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)

    dx = -np.sin(pitch) * np.cos(yaw)
    dy = -np.sin(yaw)
    gv = np.array([dx, dy], dtype=np.float32)
    gv /= np.linalg.norm(gv)

    ox1, oy1, ox2, oy2 = map(int, object_bbox)

    def ray_bbox_intersection(origin, direction, bbox):
        min_x, min_y, max_x, max_y = bbox
        tmin = float('-inf')
        tmax = float('inf')

        if direction[0] != 0:
            tx1 = (min_x - origin[0]) / direction[0]
            tx2 = (max_x - origin[0]) / direction[0]
            tmin = max(tmin, min(tx1, tx2))
            tmax = min(tmax, max(tx1, tx2))
        else:
            if origin[0] < min_x or origin[0] > max_x:
                return False

        if direction[1] != 0:
            ty1 = (min_y - origin[1]) / direction[1]
            ty2 = (max_y - origin[1]) / direction[1]
            tmin = max(tmin, min(ty1, ty2))
            tmax = min(tmax, max(ty1, ty2))
        else:
            if origin[1] < min_y or origin[1] > max_y:
                return False

        return tmin <= tmax and tmax >= 0

    return ray_bbox_intersection(face_ctr, gv, [ox1, oy1, ox2, oy2])


def process_frame(frame, face_detector, yolo, gaze_detector, params, device, idx_tensor):
    """Process a single frame for gaze estimation and object detection"""

    # Detect faces
    bboxes, keypoints = face_detector.detect(frame)

    # Detect objects using YOLO
    from yolov5.utils.augmentations import letterbox
    from yolov5.utils.general import non_max_suppression, scale_boxes

    img = letterbox(frame, new_shape=640)[0]
    img = img.transpose((2, 0, 1))  # HWC to CHW
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0  # Normalize to [0,1]
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # YOLO inference
    pred = yolo(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, classes=[77], agnostic=False)

    # Scale boxes back to original image size
    object_bboxes = []
    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], frame.shape).round()
            object_bboxes.extend(det.cpu().numpy())

            # Draw object bounding boxes
            for *xyxy, conf, cls in det:
                label = f"Teddy {conf:.2f}"
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1)

    # Process faces and gaze estimation
    with torch.no_grad():
        for bbox, keypoint in zip(bboxes, keypoints):
            x_min, y_min, x_max, y_max = map(int, bbox[:4])
            if x_min >= x_max or y_min >= y_max:
                continue

            face_img = frame[y_min:y_max, x_min:x_max]
            if face_img.size == 0:
                continue

            inp = pre_process(face_img).to(device)
            pitch, yaw = gaze_detector(inp)

            p_prob = F.softmax(pitch, dim=1)
            y_prob = F.softmax(yaw, dim=1)

            pr = torch.sum(p_prob * idx_tensor, dim=1) * params.binwidth - params.angle
            yr = torch.sum(y_prob * idx_tensor, dim=1) * params.binwidth - params.angle

            pitch_rad = np.radians(pr.cpu().item())
            yaw_rad = np.radians(yr.cpu().item())

            # Draw gaze direction
            draw_bbox_gaze(frame, bbox, pitch_rad, yaw_rad)

            # Check if looking at any object
            found = False
            for obj in object_bboxes:
                ox1, oy1, ox2, oy2, conf, cls = obj[:6]
                if is_looking_at(bbox, pitch_rad, yaw_rad, [ox1, oy1, ox2, oy2]):
                    cv2.putText(frame, "Looking at teddy!", (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    found = True
                    break

            if not found:
                cv2.putText(frame, "Not looking at teddy", (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return frame


def main(params):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_tensor = torch.arange(params.bins, device=device, dtype=torch.float32)

    # Initialize models
    face_detector = uniface.RetinaFace()

    # Load YOLOv5 model
    from yolov5.models.common import DetectMultiBackend
    yolo = DetectMultiBackend('checkpoints/yolov5s.pt', device=device)
    yolo.eval()

    # Load gaze model
    gaze_detector = get_model(params.model, params.bins, inference_mode=True)
    state_dict = torch.load(params.weight, map_location=device)
    gaze_detector.load_state_dict(state_dict)
    gaze_detector.to(device).eval()

    logging.info("All models loaded successfully.")

    # Initialize video capture
    if params.source.isdigit():
        cap = cv2.VideoCapture(int(params.source))
        logging.info(f"Using camera {params.source}")
    else:
        cap = cv2.VideoCapture(params.source)
        logging.info(f"Processing video: {params.source}")

    if not cap.isOpened():
        logging.error(f"Cannot open video source: {params.source}")
        return

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logging.info(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

    # Initialize video writer if output is specified
    out = None
    if params.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(params.output, fourcc, params.fps, (width, height))
        logging.info(f"Output will be saved to: {params.output}")

    # Processing loop
    frame_count = 0
    processed_frames = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Skip frames for performance if specified
            if frame_count % params.skip_frames != 0:
                continue

            # Process frame
            processed_frame = process_frame(frame, face_detector, yolo, gaze_detector,
                                            params, device, idx_tensor)
            processed_frames += 1

            # Add frame info
            info_text = f"Frame: {frame_count}/{total_frames if total_frames > 0 else 'Unknown'}"
            cv2.putText(processed_frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Calculate and display FPS
            elapsed_time = time.time() - start_time
            current_fps = processed_frames / elapsed_time if elapsed_time > 0 else 0
            fps_text = f"FPS: {current_fps:.1f}"
            cv2.putText(processed_frame, fps_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Save frame if output is specified
            if out is not None:
                out.write(processed_frame)

            # Display frame if view is enabled
            if params.view:
                cv2.imshow("Gaze Estimation - Video", processed_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logging.info("Quit requested by user")
                    break
                elif key == ord('p'):
                    logging.info("Paused - Press any key to continue")
                    cv2.waitKey(0)

            # Check max frames limit
            if params.max_frames > 0 and processed_frames >= params.max_frames:
                logging.info(f"Reached maximum frames limit: {params.max_frames}")
                break

            # Progress logging
            if processed_frames % 100 == 0:
                logging.info(f"Processed {processed_frames} frames, Current FPS: {current_fps:.1f}")

    except KeyboardInterrupt:
        logging.info("Processing interrupted by user")

    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

        # Final statistics
        total_time = time.time() - start_time
        avg_fps = processed_frames / total_time if total_time > 0 else 0
        logging.info(f"Processing completed:")
        logging.info(f"  Total frames processed: {processed_frames}")
        logging.info(f"  Total time: {total_time:.2f} seconds")
        logging.info(f"  Average FPS: {avg_fps:.2f}")


if __name__ == "__main__":
    args = parse_args()
    if not args.view and not args.output:
        raise Exception("At least one of --view or --output must be provided.")
    main(args)