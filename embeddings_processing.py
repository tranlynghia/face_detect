import cv2
import numpy as np, os
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640,640))

dataset = "dataset"
embed_dir = "embeddings"
os.makedirs(embed_dir, exist_ok=True)

for person in os.listdir(dataset):
    person_dir = os.path.join(dataset, person)
    embeds = []
    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        img = cv2.imread(img_path)
        faces = app.get(img)
        if faces:
            emb = faces[0]['embedding']
            embeds.append(emb)
            print(person, img_name, len(faces))

    if embeds:
        mean_emb = np.mean(np.stack(embeds), axis=0)
        np.save(os.path.join(embed_dir, f"{person}.npy"), mean_emb)
        print(f"✅ {person}: {len(embeds)} ảnh -> embeddings/{person}.npy")
