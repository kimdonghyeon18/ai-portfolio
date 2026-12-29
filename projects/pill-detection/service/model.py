"""알약 탐지(YOLO11s)와 분류(ResNet18)를 ONNX Runtime으로 실행한다.

전처리와 후처리는 학습 때 쓴 코드(Ultralytics predict, pill_cls.py)와 같은 결과가 나오도록 맞췄다.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

IMG_SIZE, STRIDE = 960, 32
NMS_IOU, MAX_PILLS = 0.6, 50
CROP_PAD, CROP_SIZE = 0.08, 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def letterbox(rgb):
    """비율을 지키며 960에 맞추고, 남는 곳은 32의 배수가 될 만큼만 회색으로 채운다."""
    h, w = rgb.shape[:2]
    scale = min(IMG_SIZE / h, IMG_SIZE / w)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_w, pad_h = (IMG_SIZE - new_w) % STRIDE / 2, (IMG_SIZE - new_h) % STRIDE / 2
    if (w, h) != (new_w, new_h):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = round(pad_w - 0.1), round(pad_h - 0.1)
    right, bottom = round(pad_w + 0.1), round(pad_h + 0.1)
    out = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, scale, left, top


def nms(boxes, scores):
    """확신이 높은 박스부터 남기고, 많이 겹치는 박스는 버린다. 남긴 순서대로 번호를 돌려준다."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = scores.argsort()[::-1], []
    while len(order) and len(keep) < MAX_PILLS:
        i, rest = order[0], order[1:]
        keep.append(i)
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(rb - lt, 0, None).prod(1)
        order = rest[inter / (area[i] + area[rest] - inter) <= NMS_IOU]
    return keep


def crop(rgb, box):
    """박스보다 8% 넓게 잘라 분류기 입력으로 만든다."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    height, width = rgb.shape[:2]
    x1, y1 = max(0, int(x1 - w * CROP_PAD)), max(0, int(y1 - h * CROP_PAD))
    x2, y2 = min(width, int(x2 + w * CROP_PAD)), min(height, int(y2 + h * CROP_PAD))
    pill = Image.fromarray(rgb[y1:y2, x1:x2]).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    return ((np.asarray(pill, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class PillModel:
    def __init__(self, model_dir, det_conf=0.25, cls_conf=0.6):
        ort.disable_telemetry_events()
        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", os.cpu_count() or 1))
        self.detector, self.classifier = (
            ort.InferenceSession(model_dir / name, options, providers=["CPUExecutionProvider"])
            for name in ("detector.onnx", "classifier.onnx")
        )
        self.classes = json.loads((Path(__file__).parent / "classes.json").read_text(encoding="utf-8"))
        n_out = self.classifier.get_outputs()[0].shape[1]
        if n_out != len(self.classes):
            raise ValueError(f"분류기 출력 {n_out}개와 classes.json {len(self.classes)}종이 다릅니다")
        self.det_conf, self.cls_conf = det_conf, cls_conf

    def detect(self, rgb):
        """알약 박스(x1, y1, x2, y2, 원본 픽셀)와 확신."""
        image, scale, left, top = letterbox(rgb)
        x = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.detector.run(None, {"images": x})[0][0].T  # (후보 수, 4 + 클래스 수)
        scores = out[:, 4:].max(1)
        keep = scores > self.det_conf
        center, size, scores = out[keep, :2], out[keep, 2:4], scores[keep]
        boxes = np.concatenate([center - size / 2, center + size / 2], 1)
        order = nms(boxes, scores)
        boxes = (boxes[order] - [left, top, left, top]) / scale
        h, w = rgb.shape[:2]
        return boxes.clip(0, [w, h, w, h]), scores[order]

    def classify(self, rgb, boxes):
        """0, 90, 180, 270도로 돌린 네 장의 확률을 평균한다."""
        x = np.stack([crop(rgb, box) for box in boxes])
        turns = [np.ascontiguousarray(np.rot90(x, k, (2, 3))) for k in range(4)]
        return np.mean([softmax(self.classifier.run(None, {"images": t})[0]) for t in turns], axis=0)

    def predict(self, rgb):
        boxes, scores = self.detect(rgb)
        # 사진 끝에 걸려 너비나 높이가 1픽셀도 안 되는 박스는 자를 수 없다
        valid = ((boxes[:, 2:] - boxes[:, :2]) >= 1).all(1)
        boxes, scores = boxes[valid], scores[valid]
        if not len(boxes):
            return []
        pills = []
        for box, score, probs in zip(boxes, scores, self.classify(rgb, boxes)):
            top = [{**self.classes[i], "probability": round(float(probs[i]), 4)} for i in probs.argsort()[::-1][:3]]
            pills.append({
                "box": [round(float(v), 1) for v in box],
                "detection_score": round(float(score), 4),
                "certain": top[0]["probability"] >= self.cls_conf,
                "candidates": top,
            })
        return pills
