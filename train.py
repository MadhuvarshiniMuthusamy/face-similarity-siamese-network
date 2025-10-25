from model.siamese_model import build_siamese_model
from utils.data_loader import load_data

IMG_SHAPE = (64, 64, 3)

# Load dataset
(X1_train, X2_train, y_train), (X1_test, X2_test, y_test) = load_data()
print("✅ Dataset loaded successfully!")

# Build Siamese model
model = build_siamese_model(IMG_SHAPE)
model.summary()

model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# Train the model
print("🔹 Training started...")
history = model.fit(
    [X1_train, X2_train], y_train,
    validation_data=([X1_test, X2_test], y_test),
    epochs=10,
    batch_size=16
)

# Save trained model
import os
save_path = "face_siamese_model.h5"
if os.path.exists(save_path):
    os.remove(save_path)
    print("🗑️ Old model deleted.")
model.save(save_path)
print(f"✅ Model saved as {save_path}")
