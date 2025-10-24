# config.py - Configuration for Gaze Estimation and Face Recognition

# Dataset configuration
data_config = {
    "gaze360": {
        "bins": 90,
        "binwidth": 4,
        "angle": 180,
    },
    "mpiigaze": {
        "bins": 28,
        "binwidth": 3,
        "angle": 42,
    }
}

# System configuration
SYSTEM_CONFIG = {
    # Gaze Model
    "gaze_model": "resnet34",
    "gaze_weights_path": "weights/resnet34.pt",
    "gaze_dataset": "gaze360",

    # Face Detection
    "face_detector": "retinaface",

    # Face Embedding
    "facenet_model_path": "facenet.onnx",
    "embedding_dim": 512,

    # Data Collection
    "dataset_dir": "dataset",
    "embeddings_dir": "embeddings",
    "num_target_images": 50,
    "yaw_threshold": 15,
    "pitch_threshold": 10,

    # Recognition
    "similarity_threshold": 0.6,
    "recognition_interval": 2.0,
}
