import os

labels_path = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\combined_dataset\labels"

for file in os.listdir(labels_path):

    if not file.endswith(".txt"):
        continue

    file_path = os.path.join(labels_path, file)

    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        parts = line.split()

        # IMPORTANT: detect class using number range
        cls = int(parts[0])

        # Hand dataset often has multiple classes → convert ALL to 0
        if cls >= 0:
            parts[0] = "0"  # temporary set all to hand

        new_lines.append(" ".join(parts) + "\n")

    with open(file_path, "w") as f:
        f.writelines(new_lines)

print("Step 1 done: all set to hand")