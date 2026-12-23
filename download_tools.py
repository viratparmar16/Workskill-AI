import fiftyone.zoo as foz
import fiftyone as fo

classes = ['Hammer', 'Screwdriver', 'Wrench']

for cls in classes:
    print(f"\nDownloading {cls}...")
    
    dataset = foz.load_zoo_dataset(
        'open-images-v7',
        split='train',
        label_types=['detections'],
        classes=[cls],
        max_samples=200,
        dataset_name=f"oi-{cls.lower()}"
    )

    export_dir = rf"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\dataset\{cls}"

    dataset.export(
        export_dir=export_dir,
        dataset_type=fo.types.YOLOv5Dataset
    )

    fo.delete_dataset(f"oi-{cls.lower()}")
    print(f"✓ {cls} exported with labels")

print("\n✅ Done!")