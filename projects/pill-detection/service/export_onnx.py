"""학습한 PyTorch 가중치 두 개를 서버가 쓰는 ONNX 파일로 바꾼다.

사용: python export_onnx.py <EXP-068_det_best.pt> <EXP-068_resnet18_combo.pt> [출력 폴더]
필요: pip install -r requirements-export.txt
"""
import shutil
import sys
from pathlib import Path

import torch
import torchvision
from ultralytics import YOLO

det, cls = sys.argv[1:3]
out = Path(sys.argv[3] if len(sys.argv) > 3 else Path(__file__).parent / "models")
out.mkdir(parents=True, exist_ok=True)

shutil.move(YOLO(det).export(format="onnx", imgsz=960, dynamic=True, simplify=True), out / "detector.onnx")

state = torch.load(cls, map_location="cpu", weights_only=True)
classifier = torchvision.models.resnet18(num_classes=state["fc.weight"].shape[0])
classifier.load_state_dict(state)
torch.onnx.export(
    classifier.eval(),
    torch.zeros(2, 3, 224, 224),
    out / "classifier.onnx",
    input_names=["images"],
    output_names=["logits"],
    dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    dynamo=False,
)
print("저장:", *(f"{p.name} {p.stat().st_size / 1e6:.0f}MB" for p in sorted(out.glob("*.onnx"))))
