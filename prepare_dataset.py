import os
import shutil
import random
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
BASE_DIR = Path(__file__).parent
RAW_DATASET = BASE_DIR / "Dataset"
TARGET_DATASET = BASE_DIR / "processed_dataset"
IMG_SIZE = (128, 128)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
def collect_source_images():
    real_images = []
    fake_images = []
    real_dirs = [
        RAW_DATASET / "2000_dataset",
        RAW_DATASET / "500_dataset",
    ]
    real_feature_dirs = [
        RAW_DATASET / "2000_Features",
        RAW_DATASET / "500_Features",
    ]
    real_feature_dataset_dirs = [
        RAW_DATASET / "2000_Features Dataset",
        RAW_DATASET / "500_Features Dataset",
    ]
    for d in real_dirs:
        if d.exists():
            for f in d.iterdir():
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    real_images.append(f)
    for d in real_feature_dirs:
        if d.exists():
            for f in d.iterdir():
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    real_images.append(f)
    for d in real_feature_dataset_dirs:
        if d.exists():
            for sub in d.iterdir():
                if sub.is_dir():
                    for f in sub.iterdir():
                        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                            real_images.append(f)
    fake_dir = RAW_DATASET / "Fake Notes"
    if fake_dir.exists():
        for sub in fake_dir.iterdir():
            if sub.is_dir():
                for f in sub.iterdir():
                    if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        fake_images.append(f)
    print(f"[INFO] Found {len(real_images)} real images")
    print(f"[INFO] Found {len(fake_images)} fake images")
    return real_images, fake_images
def preprocess_image(src_path, dst_path):
    img = cv2.imread(str(src_path))
    if img is None:
        print(f"[WARNING] Could not read: {src_path}")
        return False
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst_path), img)
    return True
def augment_image(img, idx):
    augmented = []
    h, w = img.shape[:2]
    flipped = cv2.flip(img, 1)
    augmented.append(('flip', flipped))
    for angle in [-15, -10, -5, 5, 10, 15]:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h),
                                  borderMode=cv2.BORDER_REFLECT)
        augmented.append((f'rot{angle}', rotated))
    for beta in [-30, -15, 15, 30]:
        bright = cv2.convertScaleAbs(img, alpha=1.0, beta=beta)
        augmented.append((f'bright{beta}', bright))
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    noisy = cv2.add(img, noise)
    augmented.append(('noise', noisy))
    crop_h, crop_w = int(h * 0.8), int(w * 0.8)
    start_h, start_w = (h - crop_h) // 2, (w - crop_w) // 2
    cropped = img[start_h:start_h + crop_h, start_w:start_w + crop_w]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    augmented.append(('zoom', zoomed))
    return augmented
def split_and_organize(images, label, augment_train=True):
    random.shuffle(images)
    n = len(images)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    splits = {
        'train': images[:train_end],
        'validation': images[train_end:val_end],
        'test': images[val_end:],
    }
    if len(splits['test']) == 0 and len(splits['train']) > 2:
        splits['test'] = [splits['train'].pop()]
    if len(splits['validation']) == 0 and len(splits['train']) > 2:
        splits['validation'] = [splits['train'].pop()]
    for split_name, split_images in splits.items():
        dest_dir = TARGET_DATASET / split_name / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [{split_name.upper():>10}] {label}: {len(split_images)} original images")
        count = 0
        for i, src_path in enumerate(split_images):
            dst_path = dest_dir / f"{label}_{split_name}_{i:04d}.jpg"
            if preprocess_image(src_path, dst_path):
                count += 1
                if augment_train and split_name == 'train':
                    img = cv2.imread(str(dst_path))
                    if img is not None:
                        aug_images = augment_image(img, i)
                        for aug_name, aug_img in aug_images:
                            aug_path = dest_dir / f"{label}_{split_name}_{i:04d}_aug_{aug_name}.jpg"
                            cv2.imwrite(str(aug_path), aug_img)
                            count += 1
        print(f"             -> Total saved (with augmentation): {count}")
def create_dataset():
    print("=" * 60)
    print(" FAKE CURRENCY DETECTION - DATASET PREPARATION")
    print("=" * 60)
    if TARGET_DATASET.exists():
        print("[INFO] Removing existing 'dataset/' directory...")
        shutil.rmtree(TARGET_DATASET)
    print("\n[STEP 1] Collecting source images...")
    real_images, fake_images = collect_source_images()
    if len(real_images) == 0 or len(fake_images) == 0:
        print("[ERROR] No images found! Check your Dataset folder.")
        return
    print("\n[STEP 2] Processing REAL currency images...")
    split_and_organize(real_images, 'real', augment_train=True)
    print("\n[STEP 3] Processing FAKE currency images...")
    split_and_organize(fake_images, 'fake', augment_train=True)
    print("\n" + "=" * 60)
    print(" DATASET PREPARATION COMPLETE")
    print("=" * 60)
    for split in ['train', 'validation', 'test']:
        for label in ['real', 'fake']:
            d = TARGET_DATASET / split / label
            if d.exists():
                n = len(list(d.glob('*.jpg')))
                print(f"  {split:>12}/{label:<6} -> {n} images")
    print("=" * 60)
if __name__ == '__main__':
    create_dataset()
