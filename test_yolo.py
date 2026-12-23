from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict("test.png")

for r in results:
    print(r.boxes)