import os
import torch
from PIL import Image
from torchvision import transforms
from models.model import BrainTumorCNN

# Load model
from torchvision import models
import torch.nn as nn

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("brain_tumor_model.pth"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ✅ THIS FUNCTION WAS MISSING
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    output = model(image)
    _, predicted = torch.max(output, 1)

    return predicted.item()

# Folder path
test_folder = "data/test"

correct = 0
total = 0

for label in ["yes", "no"]:
    folder_path = os.path.join(test_folder, label)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        # skip non-files
        if not os.path.isfile(img_path):
            continue

        # only images
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        try:
            pred = predict_image(img_path)
        except Exception as e:
            print(f"Skipping {img_name}: {e}")
            continue

        true_label = 1 if label == "yes" else 0

        if pred == true_label:
            correct += 1

        total += 1

print(f"Total images: {total}")
print(f"Correct predictions: {correct}")

if total > 0:
    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")
else:
    print("No valid images found.")