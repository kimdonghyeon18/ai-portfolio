"""최종 모델(EXP-068)이 사진 1장을 처리하는 단계별 시간을 잰다.

사용: python measure_latency.py <팀 저장소> <탐지기.pt> <분류기.pt> <cuda|cpu> <사진 수>
경로는 절대경로로 적는다. 팀 저장소의 data/test_images에 대회 사진이 있어야 한다.
"""
import os
import sys
import time
from pathlib import Path

REPO, DET, CLS, DEV, N = sys.argv[1:6]
WARMUP, MIN_CONF = 5, 0.05  # 처음 5장은 준비 시간이 섞여 제외, 확신이 낮은 박스는 분류하지 않음
SRC = Path(REPO) / "src"
sys.argv = [sys.argv[0], REPO, "out_latency"]  # box_ens가 import할 때 sys.argv를 읽음
sys.path[1:1] = [str(SRC / "s04_evaluation/robustness"), str(SRC / "s03_models")]

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

import box_ens

os.chdir(REPO)
import pill_cls

pill_cls.DEV, pill_cls.SIZE = DEV, 224
pill_cls.TF_TRAIN, pill_cls.TF_EVAL = pill_cls.make_tfs(224)
state = torch.load(CLS, map_location="cpu")
classifier = torchvision.models.resnet18(num_classes=state["fc.weight"].shape[0])
classifier.load_state_dict(state)
classifier = classifier.to(DEV).eval()
detector = YOLO(DET).to(DEV)

paths = sorted(f for f in Path("data/test_images").iterdir() if f.stem.isdigit())[: int(N) + WARMUP]
times, counts = [], []
with torch.inference_mode():
    for i, path in enumerate(paths):
        marks = [time.perf_counter()]

        def mark():
            if DEV != "cpu":
                torch.cuda.synchronize()  # GPU 계산이 끝난 시각을 잰다
            marks.append(time.perf_counter())

        image = cv2.imread(str(path))
        mark()
        boxes = box_ens.predict(detector, [image])
        mark()
        fused = box_ens.fuse(boxes, [box_ens.predict(detector, [image], flip=1)])[0]
        mark()
        kept = fused[fused[:, 4] >= MIN_CONF]
        rgb = image[:, :, ::-1]
        pill_cls.cls_probs([classifier], [pill_cls.crop(rgb, x, y, x + w, y + h) for x, y, w, h, _ in kept])
        mark()
        if i >= WARMUP:
            times.append(np.diff(marks) * 1000)
            counts.append(len(kept))

times = np.array(times)
print(f"{DEV}: 사진 {len(times)}장, 사진당 알약 {np.mean(counts):.1f}개")
for name, column in zip(["사진 읽기", "탐지", "뒤집기 탐지와 평균", "분류(4방향)"], times.T):
    print(f"{name}: 중앙값 {np.median(column):.0f}ms")
total = times.sum(1)
print(f"전체: 중앙값 {np.median(total):.0f}ms, 95백분위 {np.percentile(total, 95):.0f}ms")
