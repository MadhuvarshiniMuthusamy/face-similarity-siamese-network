import os
import cv2
import numpy as np
import random

def load_data(dataset_path='dataset', img_size=(64, 64)):
    """
    Load dataset and create positive (same person) and negative (different person) image pairs.
    """
    data = {}
    print("🔹 Loading dataset and creating pairs...")

    # Load all images per class
    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)
        if not os.path.isdir(person_path):
            continue

        images = []
        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img / 255.0)

        if len(images) >= 2:
            data[person] = images

    persons = list(data.keys())
    X1, X2, y = [], [], []

    # Create positive pairs
    for person in persons:
        imgs = data[person]
        for i in range(len(imgs) - 1):
            X1.append(imgs[i])
            X2.append(imgs[i + 1])
            y.append(1)  # same person

    # Create negative pairs
    for _ in range(len(X1)):
        p1, p2 = random.sample(persons, 2)
        X1.append(random.choice(data[p1]))
        X2.append(random.choice(data[p2]))
        y.append(0)  # different person

    X1, X2, y = np.array(X1), np.array(X2), np.array(y)
    print(f"✅ Dataset ready! Total pairs: {len(y)}")

    # Shuffle and split
    indices = np.arange(len(y))
    np.random.shuffle(indices)
    X1, X2, y = X1[indices], X2[indices], y[indices]

    split = int(0.8 * len(y))
    return (X1[:split], X2[:split], y[:split]), (X1[split:], X2[split:], y[split:])
