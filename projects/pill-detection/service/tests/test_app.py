"""가중치 없이 돌리는 시험. 모델 자리에는 정해진 답을 내는 가짜를 넣는다. 실행: pytest"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import app as service
from model import MAX_PILLS, PillModel, letterbox, nms


class FakeModel:
    def __init__(self, *args, **kwargs):
        pass

    def predict(self, rgb):
        self.shape = rgb.shape
        return []


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "PillModel", FakeModel)
    with TestClient(service.app) as c:
        yield c


def picture(size=(40, 20), fmt="JPEG", **kwargs):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, fmt, **kwargs)
    return buf.getvalue()


def post(client, data):
    return client.post("/predict", files={"file": ("a.jpg", data)})


def test_pages(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "알약 찾기" in client.get("/").text


def test_predict(client):
    body = post(client, picture()).json()
    assert (body["width"], body["height"], body["pills"]) == (40, 20, [])


def test_exif_rotation(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # 휴대폰을 세워 찍은 사진
    body = post(client, picture(exif=exif)).json()
    assert (body["width"], body["height"]) == (20, 40)


@pytest.mark.parametrize("data", [b"", b"not an image", picture()[:200], picture(fmt="GIF")])
def test_bad_file(client, data):
    assert post(client, data).status_code == 400


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_PIXELS", 100)
    assert post(client, picture()).status_code == 413
    monkeypatch.setattr(service, "MAX_BYTES", 100)
    assert post(client, picture()).status_code == 413


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]], float)
    assert nms(boxes, np.array([0.8, 0.9, 0.7])) == [1, 2]
    far = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(MAX_PILLS + 5)], float)
    assert len(nms(far, np.linspace(1, 0.5, len(far)))) == MAX_PILLS


def pill_model(detections, logits):
    """ONNX 파일 대신 정해진 출력을 내는 PillModel."""
    class Session:
        def __init__(self, fn):
            self.run = lambda _, feed: [fn(feed["images"])]

    model = PillModel.__new__(PillModel)
    model.detector = Session(lambda x: np.array(detections, np.float32).reshape(-1, 5).T[None])
    model.classifier = Session(lambda x: np.tile(np.array(logits, np.float32), (len(x), 1)))
    model.classes = [{"code": str(i), "name": str(i)} for i in range(len(logits))]
    model.det_conf, model.cls_conf = 0.25, 0.6
    return model


def test_box_returns_to_original_pixels():
    rgb = np.zeros((1280, 976, 3), np.uint8)
    _, scale, left, top = letterbox(rgb)
    x1, y1, x2, y2 = 100, 200, 300, 500
    det = [(x1 + x2) / 2 * scale + left, (y1 + y2) / 2 * scale + top, (x2 - x1) * scale, (y2 - y1) * scale, 0.9]
    pill, = pill_model([det], [9, 0, 0, 0]).predict(rgb)
    assert pill["box"] == pytest.approx([x1, y1, x2, y2], abs=0.2)
    assert pill["certain"] and pill["candidates"][0]["code"] == "0"


def test_unsure_and_empty():
    rgb = np.zeros((960, 960, 3), np.uint8)
    pill, = pill_model([[480, 480, 100, 100, 0.9]], [1, 1, 1, 1]).predict(rgb)
    assert not pill["certain"]
    assert pill_model([[480, 480, 100, 100, 0.1]], [1, 1, 1, 1]).predict(rgb) == []
    # 사진 밖으로 나가 넓이가 없어진 박스는 버린다
    assert pill_model([[-50, 480, 20, 100, 0.9]], [1, 1, 1, 1]).predict(rgb) == []
