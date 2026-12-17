
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.h5")

weights = model.get_weights()

np.savez("model_weights.npz", *weights)

print("Ekspor bobot berhasil!")
print("Jumlah parameter:", model.count_params())
print("Jumlah array bobot:", len(weights))
