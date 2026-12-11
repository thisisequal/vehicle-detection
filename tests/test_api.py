import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def make_blank_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_rejects_unsupported_file_type():
    with TestClient(app) as client:
        response = client.post(
            "/detect", files={"file": ("note.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 415


def test_blank_image_has_no_vehicles():
    with TestClient(app) as client:
        response = client.post(
            "/detect", files={"file": ("blank.png", make_blank_png(), "image/png")}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 0
        assert body["detections"] == []


def test_corrupt_image_returns_400():
    with TestClient(app) as client:
        response = client.post(
            "/detect", files={"file": ("bad.png", b"not really a png", "image/png")}
        )
        assert response.status_code == 400
def test_index_page():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Nhận diện phương tiện" in response.text