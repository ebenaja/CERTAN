
from tensorflow.keras.models import load_model

# Memuat model asli
model = load_model("model.h5")

# Mengekspor bobot dalam format HDF5 lama
model.save_weights("model_legacy_weights.h5")

print("Ekspor bobot berhasil!")
print("Jumlah parameter:", model.count_params())
