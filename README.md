# WorkSkill AI — Real-Time Worker Skill Assessment System

A computer vision system that detects hand-tool interactions in real-time video and automatically scores worker skill level using object detection, motion analysis, and temporal scoring.

---

## Demo

> Hand + Hammer interaction detected with live skill scoring and motion pattern analysis.

---

## Features

- **Real-time Object Detection** — Detects hands, hammers, screwdrivers, and wrenches using a custom-trained YOLOv8 model
- **Multi-object Tracking** — Assigns persistent IDs to each detected object across frames
- **Interaction Detection** — Identifies when a hand is actively holding or using a tool
- **Motion Pattern Analysis** — Classifies hand motion as `HAMMERING`, `HOLDING`, or `MOVING` using Y-axis peak/trough detection
- **Live Skill Scoring** — Rolling score that rises during active hammering and decays smoothly when idle
- **Session Score** — Cumulative best score that never drops, reflecting overall session performance
- **Consistency Rating** — Rates skill consistency as Good / Average / Poor based on hammering ratio
- **Annotated Video Output** — Saves fully annotated output video with bounding boxes, IDs, motion graphs, and score panels

---

## Tech Stack

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Open Images Dataset v7 (via FiftyOne)

---

## Dataset

Custom dataset built from Open Images v7 and Roboflow Universe:

| Class       | Images |
|-------------|--------|
| Hand        | 249    |
| Hammer      | 200    |
| Screwdriver | 200    |
| Wrench      | 200    |

---

## Model

- Architecture: YOLOv8n (nano)
- Training: 40 epochs, imgsz=640
- Classes: Hand, Hammer, Screwdriver, Wrench
- Format: PyTorch `.pt`

---

