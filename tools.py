import numpy as np

path = "embeddings/Ha.npy"
emb = np.load(path)
print("Shape:", emb.shape)
print("Vector (rút gọn):", emb[:10])  # in 10 phần tử đầu
print("Mean:", emb.mean(), "Std:", emb.std())
