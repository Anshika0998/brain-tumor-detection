import os
import shutil
import random

source = "data/brain-mri-images-for-brain-tumor-detection"
train_dir = "data/train"
test_dir = "data/test"

for category in ["yes", "no"]:
    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(test_dir, category), exist_ok=True)

    images = os.listdir(os.path.join(source, category))
    random.shuffle(images)

    split = int(0.8 * len(images))

    train_images = images[:split]
    test_images = images[split:]

    for img in train_images:
        shutil.copy(os.path.join(source, category, img),
                    os.path.join(train_dir, category, img))

    for img in test_images:
        shutil.copy(os.path.join(source, category, img),
                    os.path.join(test_dir, category, img))

print("Dataset split done!")