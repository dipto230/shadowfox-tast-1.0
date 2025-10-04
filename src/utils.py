import os
import shutil
from sklearn.model_selection import train_test_split

def prepare_data(src_dir="data/raw", dst_dir="data/processed", val_ratio=0.2):
    os.makedirs(dst_dir, exist_ok=True)
    for cls in os.listdir(src_dir):
        cls_path = os.path.join(src_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.endswith(('.jpg','.png'))]
        train_imgs, val_imgs = train_test_split(images, test_size=val_ratio, random_state=42)

        for split, split_imgs in zip(['train', 'val'], [train_imgs, val_imgs]):
            split_cls_dir = os.path.join(dst_dir, split, cls)
            os.makedirs(split_cls_dir, exist_ok=True)
            for img in split_imgs:
                shutil.copy(os.path.join(cls_path, img), split_cls_dir)

# Run the function if executed directly
if __name__ == "__main__":
    prepare_data(src_dir="data/raw", dst_dir="data/processed", val_ratio=0.2)
    print("Processed data created successfully!")
