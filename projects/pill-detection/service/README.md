# 알약 탐지 서비스

사진을 올리면 알약의 위치와 종류를 돌려주는 웹 화면과 API입니다. 대회 최종 모델(EXP-068)의 탐지기와 분류기를 ONNX로 바꿔 CPU에서 실행합니다.

포트폴리오용 시연이므로 약을 먹거나 구분하는 데 쓰면 안 됩니다.

## 실행

가중치는 저장소에 없습니다. [EXP-068 재현 기록](https://github.com/kimdonghyeon18/AI_16_Part2/blob/main/docs/reproducibility/EXP-068/README.md)의 두 파일을 받아 먼저 변환합니다.

```bash
pip install -r requirements-export.txt
python export_onnx.py EXP-068_det_best.pt EXP-068_resnet18_combo.pt

docker build -t pill .
docker run --rm -p 8080:8080 pill
```

`http://localhost:8080`은 웹 화면, `/docs`는 API 문서입니다.

```bash
curl -F "file=@pills.jpg" http://localhost:8080/predict
```

```json
{
  "width": 976, "height": 1280, "inference_ms": 438,
  "pills": [{
    "box": [556.6, 70.5, 957.5, 475.0],
    "detection_score": 0.9675,
    "certain": true,
    "candidates": [{"code": "K-016551", "name": "동아가바펜틴정 800mg", "probability": 0.9498}]
  }]
}
```

`box`는 원본 사진의 픽셀 좌표(왼쪽, 위, 오른쪽, 아래)입니다. `candidates`에는 확률이 높은 3종이 들어갑니다. 위 예시는 첫 번째만 적었습니다.

## 대회 코드와 다른 점

| 항목 | 대회 제출 | 서비스 | 이유 |
| --- | --- | --- | --- |
| 실행 도구 | PyTorch, Ultralytics | ONNX Runtime | 서버에 PyTorch를 설치하지 않아도 됩니다. |
| 뒤집은 사진 탐지, 박스 보정 | 사용 | 사용 안 함 | 박스를 몇 픽셀 다듬는 단계라 속도를 택했습니다. |
| 확신이 낮은 박스 | 모두 제출 | 0.25 이하는 버림 | 화면에 잘못 찾은 박스를 줄입니다. |
| 확률이 0.6보다 낮은 종류 | 그대로 제출 | "확실하지 않음"으로 표시 | 틀린 약 이름을 단정하지 않습니다. |

## 확인한 것

- **제출 결과와 비교:** 74종이 모두 나오도록 고른 대회 test 사진 46장(알약 172개)에서 종류가 모두 같았고, 놓치거나 더 찾은 알약은 없었습니다. 박스 IoU는 중앙값 0.990, 최솟값 0.983입니다. 정답이 아니라 EXP-068 제출 파일과 비교한 값입니다.
- **속도와 메모리:** CPU 2개, 메모리 1GB로 제한한 컨테이너에서 사진 1장 추론에 약 0.5초, 메모리는 약 360MB였습니다.
- **자동 시험:** `pip install -r requirements.txt pytest httpx` 후 `pytest`. 가중치 없이 돌아갑니다.

## 한계

- 학습한 74종만 구분합니다. 다른 알약도 74종 중 하나로 답할 수 있고, 기준값 0.6이 이런 알약을 얼마나 거르는지는 재지 않았습니다.
- 휴대폰으로 찍은 사진에서는 정확도를 확인하지 못했습니다.
- 한 번에 사진 한 장씩 처리하므로 요청이 몰리면 기다려야 합니다.

## Cloud Run 배포

`models/`에 ONNX 파일이 있는 상태에서 실행합니다. 결제 계정이 연결된 Google Cloud 프로젝트가 필요합니다.

```bash
gcloud run deploy pill-detection --source . --region asia-northeast1 \
  --cpu 2 --memory 1Gi --concurrency 4 --min-instances 0 --max-instances 1 \
  --allow-unauthenticated
```

`--max-instances 1`은 요청이 몰려도 서버가 늘지 않게 해 비용을 제한합니다.
