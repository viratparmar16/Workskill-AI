# save as download_hands.py
import fiftyone.zoo as foz
import fiftyone as fo

print("Downloading Human hand images...")

dataset = foz.load_zoo_dataset(
    'open-images-v7',
    split='train',
    label_types=['detections'],
    classes=['Human hand'],
    max_samples=200,
    dataset_name='oi-hands'
)

export_dir = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\dataset\Hands"

dataset.export(
    export_dir=export_dir,
    dataset_type=fo.types.COCODetectionDataset,
    label_field="ground_truth",
)

fo.delete_dataset('oi-hands')
print("✅ Done! Hands saved with bounding boxes.")