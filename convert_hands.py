# save as convert_hands.py
import json, os
from collections import defaultdict

base_dir = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\dataset\Hands"
coco_json = os.path.join(base_dir, "labels.json")
labels_dir = os.path.join(base_dir, "yolo_labels")
os.makedirs(labels_dir, exist_ok=True)

with open(coco_json) as f:
    data = json.load(f)

img_map = {img['id']: img for img in data['images']}
cat_map = {cat['id']: i for i, cat in enumerate(data['categories'])}

ann_map = defaultdict(list)
for ann in data['annotations']:
    ann_map[ann['image_id']].append(ann)

for img_id, anns in ann_map.items():
    img = img_map[img_id]
    W, H = img['width'], img['height']
    fname = os.path.splitext(img['file_name'])[0]
    with open(os.path.join(labels_dir, fname + ".txt"), 'w') as f:
        for ann in anns:
            cat_id = cat_map[ann['category_id']]
            x, y, w, h = ann['bbox']
            cx = (x + w/2) / W
            cy = (y + h/2) / H
            f.write(f"{cat_id} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}\n")

print("✅ YOLO labels saved to yolo_labels/")