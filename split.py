import os
import shutil
import random

dataset_dir = r"C:\Users\user\Desktop\mini\PlantVillage"  # your folder path
base_dir = r"C:\Users\user\Desktop\mini\PlantVillage_split"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")
split_ratio = 0.8  # 80% train, 20% val

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

for cls in os.listdir(dataset_dir):
    cls_path = os.path.join(dataset_dir, cls)
    
    # Skip if not a folder
    if not os.path.isdir(cls_path):
        continue

    # Only image files
    images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        print(f"⚠ Skipping {cls}, no images found.")
        continue

    random.shuffle(images) 
    split_index = int(len(images) * split_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

    for img in train_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))
    for img in val_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(val_dir, cls, img))

print("✅ Dataset successfully split into train and val folders!")
