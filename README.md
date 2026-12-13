\# Vehicle Detection API



A FastAPI service and web demo that detects vehicles (bicycles, cars, motorcycles, buses, trucks) in images using YOLOv8. Upload an image and get back labels, confidence scores and bounding boxes.



![Web demo](docs/demo\_web.png)



\## Features



\- `POST /detect` accepts JPEG or PNG and returns detections as JSON

\- Web demo at `/` draws bounding boxes on the uploaded image

\- Interactive API documentation at `/docs` (Swagger UI)

\- Model is loaded once at startup and runs on GPU when CUDA is available

\- Unsupported file types return `415`, unreadable images return `400`

\- Tests with pytest and FastAPI's TestClient



\## Tech Stack



Python 3.11, PyTorch (CUDA), Ultralytics YOLOv8, FastAPI, Uvicorn, Pillow, pytest



\## Quick Start



Clone the repository:



```bash

git clone https://github.com/thisisequal/vehicle-detection.git

cd vehicle-detection

```



Create and activate a virtual environment.



On Windows PowerShell:



```powershell

python -m venv .venv

.\.venv\Scripts\Activate.ps1

```



On macOS or Linux:



```bash

python -m venv .venv

source .venv/bin/activate

```



Install the dependencies and start the server:



```bash

pip install -r requirements.txt

uvicorn app.main:app --reload

```



Then open:



\- http://127.0.0.1:8000 for the web demo

\- http://127.0.0.1:8000/docs for the API documentation



\## API Example

```bash
curl -X POST "http://127.0.0.1:8000/detect" -H "accept: application/json" -F "file=@street.jpg;type=image/jpeg"
```

Response:

```json
{"count": 1, "detections": [{"label": "motorcycle", "confidence": 0.843, "bbox": [105.2, 34.1, 846.1, 556.5]}]}
```

## Running Tests

```bash
pytest -q
```

## Project Structure

- `app/detector.py`: YOLOv8 wrapper and vehicle filtering
- `app/main.py`: FastAPI routes
- `app/static/index.html`: web demo
- `tests/test_api.py`: API tests
- `docs/demo_web.png`: screenshot

## Notes

The model is the pretrained yolov8n.pt from Ultralytics, trained on COCO. This project does not include custom training. The next planned step is fine-tuning on a vehicle dataset and reporting mAP.

## Author

[thisisequal](https://github.com/thisisequal)