import os

labels_path = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\combined_tools_dataset\labels"

for file in os.listdir(labels_path):

    file_path = os.path.join(labels_path, file)

    if not file.endswith(".txt"):
        continue

    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        parts = line.split()

        # detect class from filename
        if "hammer" in file.lower():
            parts[0] = "0"
        elif "screwdriver" in file.lower():
            parts[0] = "1"
        elif "wrench" in file.lower():
            parts[0] = "2"

        new_lines.append(" ".join(parts) + "\n")

    with open(file_path, "w") as f:
        f.writelines(new_lines)

print("Class IDs fixed successfully.")