import numpy as np, os
from sklearn.svm import SVC
from sklearn.preprocessing import normalize
import joblib

X, y = [], []
emb_dir = "embeddings"
for f in os.listdir(emb_dir):
    if f.endswith(".npy"):
        X.append(np.load(os.path.join(emb_dir, f)))
        y.append(f.replace(".npy", ""))

X = normalize(np.array(X))
clf = SVC(kernel='linear', probability=True)
clf.fit(X, y)
joblib.dump(clf, "face_classifier.pkl")
print("✅ Saved classifier to face_classifier.pkl")
