import io

import torch
from PIL import Image
from ultralytics import YOLO

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}


class VehicleDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.25):
        self.model = YOLO(weights)
        self.conf = conf
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def predict_bytes(self, data: bytes) -> list[dict]:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        result = self.model.predict(
            image, conf=self.conf, device=self.device, verbose=False
        )[0]

        detections = []
        for box in result.boxes:
            label = self.model.names[int(box.cls)]
            if label not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (round(v, 1) for v in box.xyxy[0].tolist())
            detections.append(
                {
                    "label": label,
                    "confidence": round(float(box.conf), 3),
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections