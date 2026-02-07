import os
import cv2
import albumentations as A

# ===== PATHS =====
in_img = r"C:\Users\User\Downloads\Augment process\Input\Original"
in_lbl = r"C:\Users\User\Downloads\Augment process\Input\Label-Original"

out_img = r"C:\Users\User\Downloads\Augment process\Output\Image-Original"
out_lbl = r"C:\Users\User\Downloads\Augment process\Output\Label-Original"

os.makedirs(out_img, exist_ok=True)
os.makedirs(out_lbl, exist_ok=True)

# ===== AUGMENTATION PIPELINE =====
aug = A.Compose(
    [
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
    ],
    bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["labels"],
        min_visibility=0.2
    )
)

# ===== PROCESS =====
for name in os.listdir(in_img):
    if not name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img = cv2.imread(os.path.join(in_img, name))
    if img is None:
        continue

    # load YOLO labels
    bboxes, labels = [], []
    label_file = name.rsplit(".", 1)[0] + ".txt"

    with open(os.path.join(in_lbl, label_file)) as f:
        for line in f:
            c, x, y, w, h = map(float, line.split())
            bboxes.append([x, y, w, h])
            labels.append(int(c))

    base, ext = os.path.splitext(name)

    # 10 augmentations per image
    for i in range(1, 11):
        out = aug(image=img, bboxes=bboxes, labels=labels)

        # save image
        img_name = f"{base}_{i}{ext}"
        cv2.imwrite(os.path.join(out_img, img_name), out["image"])

        # save labels
        lbl_name = f"{base}_{i}.txt"
        with open(os.path.join(out_lbl, lbl_name), "w") as f:
            for box, lab in zip(out["bboxes"], out["labels"]):
                f.write(f"{lab} {' '.join(map(str, box))}\n")

print("✅ Bounding-box augmentation finished")
