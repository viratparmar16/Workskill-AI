import os

labels_path = r"C:\Users\singh\OneDrive\Documents\Visual Resume Parser\Yolo_test\combined_tools_dataset\labels"

for file in os.listdir(labels_path):

    if not file.endswith(".txt"):
        continue

    file_path = os.path.join(labels_path, file)

    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        parts = line.split()
        filename = file.lower()

        if "hand" in filename:
            parts[0] = "0"
        elif "hammer" in filename:
            parts[0] = "1"
        elif "screwdriver" in filename:
            parts[0] = "2"
        elif "wrench" in filename:
            parts[0] = "3"
        else:
            continue

        new_lines.append(" ".join(parts) + "\n")

    with open(file_path, "w") as f:
        f.writelines(new_lines)

print("Done fixing labels")