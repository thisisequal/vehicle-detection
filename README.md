## Vehicle Detection API

A FastAPI service and web demo that detects vehicles (bicycles, cars, motorcycles, buses, trucks) in images using YOLOv8. Upload an image and get back labels, confidence scores and bounding boxes.

![Web demo](docs/demo_web.png)

## Features

- `POST /detect` accepts JPEG or PNG and returns detections as JSON
- Web demo at `/` draws bounding boxes on the uploaded image
- Interactive API documentation at `/docs` (Swagger UI)
- Model is loaded once at startup and runs on GPU when CUDA is available
- Unsupported file types return `415`, unreadable images return `400`
- Tests with pytest and FastAPI's TestClient

## Tech Stack

Python 3.11, PyTorch (CUDA), Ultralytics YOLOv8, FastAPI, Uvicorn, Pillow, pytest

## Quick Start

Clone the repository and enter the folder:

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

Install PyTorch first. If you have an NVIDIA GPU, go to pytorch.org, select your OS, Pip, and a CUDA version, then copy the command it shows. Without an NVIDIA GPU, the CPU build is enough and you can run `pip install torch torchvision`.

Install the remaining dependencies and start the server:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open:

- http://127.0.0.1:8000 for the web demo
- http://127.0.0.1:8000/docs for the API documentation

## API Example

Request:

```bash
curl -X POST "http://127.0.0.1:8000/detect" -H "accept: application/json" -F "file=@street.jpg;type=image/jpeg"
```

Example response for a sample image of a motorcycle:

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
- `quick_test.py`: standalone YOLOv8 check
- `requirements.txt`: Python dependencies

## Notes

The model is the pretrained yolov8n.pt from Ultralytics, trained on COCO. This project does not include custom training. The next planned step is fine-tuning on a vehicle dataset and reporting mAP.

## Author

[thisisequal](https://github.com/thisisequal)