from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model("https://ultralytics.com/images/bus.jpg", device=0)

for r in results:
    for box in r.boxes:
        cls_name = model.names[int(box.cls)]
        conf = float(box.conf)
        print(f"{cls_name}: {conf:.2f}")