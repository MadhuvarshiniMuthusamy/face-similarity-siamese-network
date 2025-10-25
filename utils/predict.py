import cv2
import numpy as np
from tensorflow.keras.models import load_model
from keras import config
from tensorflow.keras import backend as K

# Define the same function again here
def l1_distance(vectors):
    x, y = vectors
    return K.abs(x - y)

IMG_SIZE = (64, 64)

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def predict_similarity(model_path, img1_path, img2_path):
    config.enable_unsafe_deserialization()
    model = load_model(model_path, custom_objects={'l1_distance': l1_distance}, safe_mode=False)

    img1 = preprocess_image(img1_path)
    img2 = preprocess_image(img2_path)

    pred = model.predict([img1, img2])[0][0]
    print(f"Similarity Score: {pred:.3f}")
    if pred > 0.4:
        print("✅ Faces are similar!")
    else:
        print("❌ Faces are different.")
