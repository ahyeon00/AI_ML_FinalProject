# AI Study Posture Monitor

공부할 때 어떤 자세를 자주 하는지 확인해 보고 싶어서 책상 앞 자세를 네 가지로 나눴다. 영상에서 MediaPipe로 3D 관절 좌표를 뽑고, MLP로 `forward`(앞으로 숙이기), `rest`(턱 괴기), `stretch`(양팔 스트레칭), `upright`(바르게 앉기)를 분류했다.

## 실행 방법

GitHub에서 **Code → Download ZIP**으로 파일을 받아서 압축을 푼다. VS Code에서 `README.md`가 보이는 폴더를 열고 아래 명령을 실행하면 된다. Mac에서 Python 3.9.25로 실행했다.

```bash
python -m pip install -r requirements.txt
python -m scripts.p2_create_dataset
python -m scripts.p4_predict
python -m scripts.evaluate_test
python -m scripts.evaluate_test --model body_alignment
```

`p2`는 영상 20편을 학습용 16편과 검증용 4편으로 나눈다. 각 영상에서 30프레임씩 잘라 학습 구간 215개와 검증 구간 39개를 만들었다. `evaluate_test`는 따로 둔 테스트 영상 12편을 영상당 한 번씩 판정한다.

`p4`의 기본 예시는 `test_front_forward.npz`이다. 실제 자세는 `forward`이고, 모델은 `Predicted action: upright`를 출력한다. 다른 파일을 보려면 `--input`에 프로젝트 폴더 기준 경로를 넣고, 3D 관절을 보려면 `--viser`를 붙이면 된다.

### Windows에서 실행하기

Python 3.9 64비트가 설치된 Windows에서 프로젝트 폴더를 열고 PowerShell에 아래 명령을 입력한다.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.p2_create_dataset
.\.venv\Scripts\python.exe -m scripts.p4_predict
.\.venv\Scripts\python.exe -m scripts.evaluate_test
.\.venv\Scripts\python.exe -m scripts.evaluate_test --model body_alignment
```

## 다시 학습하기

본 프로젝트는 저장된 3D 키포인트를 직접 사용하므로,
p2 → p3 → p4 순서로 데이터셋 생성, 모델 학습 및 예측을 재현할 수 있다.

`p2`를 실행한 뒤 아래 두 줄로 기본 모델을 다시 학습하고 그 모델의 예측을 확인할 수 있다. 새 가중치는 `checkpoints/best_mlp.pth`에 저장된다.

```bash
python -m scripts.p3_train_mlp
python -m scripts.p4_predict --checkpoint checkpoints/best_mlp.pth
```

손목 가리기 실험은 `MASK_WRISTS=1`을 설정하고 `p2`, `p3` 순서로 실행한다. 나머지 실험은 기본 데이터셋을 만든 뒤 각 스크립트를 실행하면 된다.

```bash
python -m scripts.experiment_upper_body
python -m scripts.experiment_torso_tilt
python -m scripts.experiment_dropout
python -m scripts.experiment_body_alignment
```

보고서 실험은 저장된 키포인트를 읽는 `p2`부터 시작한다. `p1`은 원본 영상에서 좌표를 뽑을 때 썼고, `p1_2`는 수업의 CSV 내보내기·시각화 예제이다. 데모처럼 영상 위에 관절을 다시 그리려면 로컬 원본 테스트 영상이 필요하다.

## 실험 결과

기본 MLP는 검증에서 앞으로 숙이기 20구간을 모두 턱 괴기로 분류했다. 오분류 영상을 다시 보니 한쪽 손목이 잘 잡히지 않는 경우가 있어서, 먼저 가시성이 낮은 손목 좌표를 가렸다. 이후 하체 좌표를 가리거나 상체 기울기를 추가해 봤고, 학습 후반의 과적합을 줄이려고 Dropout도 넣었다.

| 실험 | 최고 검증 정확도 (30프레임 구간 기준) |
| --- | --- |
| 기본 MLP | 13/39 (33.3%) |
| 가시성이 낮은 손목 좌표 가리기 | 13/39 (33.3%) |
| 무릎·발목·발 좌표 가리기 | 13/39 (33.3%) |
| 상체 기울기 추가 | 7/39 (17.9%) |
| Dropout 0.3 추가 | 13/39 (33.3%) |
| 어깨 방향 기준으로 좌표 정렬 | 32/39 (82.1%) |

마지막에는 촬영 방향에 따라 좌표가 달라지는 영향을 줄이려고, 어깨 방향을 기준으로 좌표를 돌려 봤다. 검증에서는 앞으로 숙이기를 20구간 중 19구간 맞혔지만, 턱 괴기 6구간을 모두 앞으로 숙이기로 분류했다.

기본 MLP는 별도로 둔 테스트 영상에서 **7/12편(58.3%)**을 맞혔다. 이미 확인한 같은 12편에 좌표 정렬을 적용한 모델을 돌려 보니 앞으로 숙이기는 **0/3 → 2/3편**, 턱 괴기는 **2/3 → 0/3편**이었고, 전체는 **6/12편(50.0%)**이었다. 네 자세를 모두 분류하는 데모에는 기본 MLP를 사용했다. 학습 로그와 혼동행렬은 [results](results/) 폴더에 있다.
