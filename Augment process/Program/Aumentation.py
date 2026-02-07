import os
import cv2
import albumentations as A

# ===== PATHS =====
input_dir = r"C:\Users\User\Downloads\Augment process\Original\Image"
output_dir = r"C:\Users\User\Downloads\Augment process\Output\Image"

os.makedirs(output_dir, exist_ok=True)

# ===== AUGMENTATION PIPELINE =====
aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),

    A.OneOf([
        A.Rotate(limit=25),
        A.Affine(scale=(0.8, 1.2), translate_percent=0.1),
        A.Perspective(scale=(0.05, 0.1)),
    ], p=0.7),

    A.OneOf([
        A.RandomBrightnessContrast(),
        A.HueSaturationValue(),
        A.RGBShift(),
    ], p=0.7),

    A.OneOf([
        A.GaussianBlur(blur_limit=5),
        A.MotionBlur(blur_limit=5),
        A.GaussNoise(),
    ], p=0.4),
])

# ===== PROCESS =====
for name in os.listdir(input_dir):
    if not name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(input_dir, name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    base, ext = os.path.splitext(name)

    # create 10 augmented versions
    for i in range(1, 151):
        aug_img = aug(image=img)["image"]
        out_name = f"{base}_{i}{ext}"
        cv2.imwrite(os.path.join(output_dir, out_name), aug_img)

print("✅ 150x augmentation per image finished")
