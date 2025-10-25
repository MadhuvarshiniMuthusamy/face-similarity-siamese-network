import sys
import os
import matplotlib.pyplot as plt
from utils.predict import predict_similarity

# =========================
# 🔹 Main Script
# =========================
if __name__ == "__main__":
    print("\n=== 🧠 Face Similarity Test ===")

    # If you want command-line arguments (python test.py img1 img2)
    if len(sys.argv) == 3:
        img1_path = sys.argv[1]
        img2_path = sys.argv[2]
    else:
        # Interactive input (you can just paste paths in terminal)
        img1_path = input("Enter path for Image 1: ").strip('"')
        img2_path = input("Enter path for Image 2: ").strip('"')

    # Validate image paths
    if not os.path.exists(img1_path):
        print(f"❌ Error: Image not found → {img1_path}")
        sys.exit(1)
    if not os.path.exists(img2_path):
        print(f"❌ Error: Image not found → {img2_path}")
        sys.exit(1)

    # Call the predict function from utils/predict.py
    print("\n🔍 Comparing faces...")
    predict_similarity(
        model_path="face_siamese_model.h5",
        img1_path=img1_path,
        img2_path=img2_path
    )

    # Display both images for reference
    plt.figure(figsize=(4, 2))
    plt.subplot(1, 2, 1)
    plt.imshow(plt.imread(img1_path))
    plt.title("Image 1")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(plt.imread(img2_path))
    plt.title("Image 2")
    plt.axis("off")

    plt.show()
