import os

base_path = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test"
combined_labels = os.path.join(base_path, "combined_dataset", "labels")

# Tools have images in images/val/ subfolder
hammer_imgs = set(os.path.splitext(f)[0] for f in os.listdir(os.path.join(base_path, "dataset", "Hammer", "images", "val")))
screw_imgs  = set(os.path.splitext(f)[0] for f in os.listdir(os.path.join(base_path, "dataset", "Screwdriver", "images", "val")))
wrench_imgs = set(os.path.splitext(f)[0] for f in os.listdir(os.path.join(base_path, "dataset", "Wrench", "images", "val")))

# Hands has train/valid/test subfolders
hand_imgs = set()
for split in ["train", "valid", "test"]:
    split_path = os.path.join(base_path, "dataset", "Hands", split, "images")
    if os.path.exists(split_path):
        hand_imgs.update(os.path.splitext(f)[0] for f in os.listdir(split_path))

print(f"Hammer: {len(hammer_imgs)}, Screwdriver: {len(screw_imgs)}, Wrench: {len(wrench_imgs)}, Hands: {len(hand_imgs)}")

fixed = 0
unmatched = []

for file in os.listdir(combined_labels):
    if not file.endswith(".txt"):
        continue

    name = os.path.splitext(file)[0]
    file_path = os.path.join(combined_labels, file)

    if name in hammer_imgs:
        class_id = "1"
    elif name in screw_imgs:
        class_id = "2"
    elif name in wrench_imgs:
        class_id = "3"
    elif name in hand_imgs:
        class_id = "0"
    else:
        unmatched.append(name)
        continue

    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            parts[0] = class_id
            new_lines.append(" ".join(parts) + "\n")

    with open(file_path, "w") as f:
        f.writelines(new_lines)

    fixed += 1

print(f"✅ Fixed {fixed} label files")
print(f"⚠️  Unmatched: {len(unmatched)}")
if unmatched:
    print("First 10 unmatched:", unmatched[:10])