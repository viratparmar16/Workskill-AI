from ultralytics import YOLO

# load pretrained model
model = YOLO("yolov8n.pt")

# train the model
model.train(
    data="combined_tools_dataset/data.yaml",
    epochs=30,
    imgsz=640
)