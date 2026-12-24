# AI 엔지니어 포트폴리오

이미지 데이터를 다루는 컴퓨터비전 프로젝트를 중심으로, 데이터 분석과 머신러닝 프로젝트를 함께 정리했습니다.
**점수가 멈추면 원인을 찾고, 점수가 오르면 믿을 수 있는지 확인합니다.**

바로 써 보기: [문서 노이즈 제거 웹 데모](https://huggingface.co/spaces/donyeon/document_denoising) (설치 없이 브라우저에서 실행)

## 대표 프로젝트

### 1. [알약 탐지와 분류](./projects/pill-detection)

| 항목 | 내용 |
| --- | --- |
| 역할 | 5인 팀의 Experimentation Lead. 모델 실험, 데이터 보강, 누수 검증 |
| 모델 | YOLO11s 탐지 + ResNet18 분류(74종) |
| 데이터 | 대회 사진 230장(train 196, val 34) + AI Hub 조합 사진 10,323장, 알약 조각 23,588개 |
| 개선 | Kaggle Public 0.698 -> **1.000**, Private **0.99992** |

- **원인 찾기:** 모델을 바꾸는 대신 분류기가 확신하지 못한 사진을 확인해, 학습 데이터에 없던 알약 18종을 찾았습니다. 이 데이터를 보강한 단계에서 점수가 0.747에서 0.957로 올랐습니다.
- **검증:** 비슷한 사진 5,480장을 빼고 다시 학습해도 0.996이었습니다.
- **대회 밖 시험:** 실제 사진 7,026장으로 약점을 찾고 외부 데이터를 더해, 탐지 재현율을 0.69에서 0.97로 높였습니다.

### 2. [문서 이미지 노이즈 제거](./projects/document-denoising)

| 항목 | 내용 |
| --- | --- |
| 역할 | 개인 프로젝트. 학습부터 웹 데모 배포까지 |
| 모델 | PyTorch U-Net 오토인코더 |
| 데이터 | 손상 문서 train 144장, test 72장 |
| 개선 | 검증 RMSE 0.1551 -> **0.0128** (Kaggle 0.01837) |

- **원인 찾기:** 층을 늘린 모델이 모든 픽셀을 흰색으로 예측하는 문제를 학습률에서 찾아 해결했습니다.
- **배포:** 모델을 ONNX로 바꾸고 PyTorch와 출력이 같은지 확인한 뒤, 서버 없이 브라우저에서 실행되게 만들었습니다.

## 데이터 분석·머신러닝 프로젝트

| 프로젝트 | 데이터와 모델 | 핵심 결과 |
| --- | --- | --- |
| [타이타닉 생존자 예측](./projects/titanic-survival) | 승객 891명, 랜덤 포레스트 | 교차검증 1위 모델이 기준선보다 낮았던 원인을 오답에서 찾아 0.761 -> **0.787** |
| [호텔 예약 취소 분석](./projects/hotel-cancellation) | 예약 119,390건, 요인별 비교 분석 | 다른 요인으로 나눠 봐도 유지되는 취소 요인 5개로 호텔별 대응 순서 제안 |

## 기술과 근거

| 기술 | 사용한 곳 |
| --- | --- |
| PyTorch 학습, 전이학습, 증강 | [알약](./projects/pill-detection), [문서 복원](./projects/document-denoising) |
| 객체 탐지(YOLO11), 이미지 분류(ResNet) | [알약](./projects/pill-detection) |
| OpenCV, NumPy, pandas 데이터 처리 | [알약](./projects/pill-detection), [호텔](./projects/hotel-cancellation) |
| 성능 검증(누수 점검, 조건별 시험, 교차검증) | [알약](./projects/pill-detection), [타이타닉](./projects/titanic-survival) |
| ONNX 변환, ONNX Runtime Web, Gradio | [문서 복원](./projects/document-denoising) |
| 단계별 처리 시간 측정 | [알약](./projects/pill-detection) |
| Git 협업 | [팀 저장소에 병합된 PR 26건](https://github.com/spy630-ux/AI_16_Part2/pulls?q=is%3Apr+author%3Akimdonghyeon18+is%3Amerged) |

## 정리 원칙

- 모든 수치는 노트북이나 실험 코드를 직접 실행해 얻은 값입니다. 팀 프로젝트는 팀원의 결과를 따로 표시합니다.
- 결과와 함께 **한계와 다음 실험**을 적습니다.
