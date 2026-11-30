# TESOLLO Dual-Arm GR00T N1.7 학습 파이프라인

**목적:** 새 에피소드 수집 후 `전체 검사 → LeRobot v2.1 변환 → 결과 검증 → RunPod 전송 → Stats 생성 → GR00T N1.7 Fine-tuning → 로컬 Offline Inference` 과정을 반복한다.

- 입력: Front / Left / Right RGB 3뷰 + 상체 20D + 왼손 DG5F 20D + 오른손 DG5F 20D
- 출력: 60D Action (상체 20D + 양손 40D)
- 기록/변환 FPS: 30
- 모델: `nvidia/GR00T-N1.7-3B`, `NEW_EMBODIMENT`, Action Horizon 32 (기존 구성 유지)
- 파지 키보드 트리거: **이번 학습에는 포함하지 않음**
- 현재 검증 완료 v3: **52 episodes / 43,441 frames / 52 parquet / 156 videos**

> **매번 바꿀 것:** `DATASET_NAME` (예: `tesollo_dual_test_v4`)와 새 Pod의 `POD_HOST`, `POD_PORT`. 작업 내용이 바뀌면 `TASK`도 변경한다. 한 데이터셋에 이름을 중복 사용하지 않는다.
>
> **중요:** 아래 `로컬 Ubuntu` 블록과 `RunPod SSH` 블록은 **각기 다른 터미널**에서 실행한다. 독립된 셸이므로 `DATASET_NAME`도 각 블록에서 다시 지정한다.

## 0. 이번 학습과 다음 학습의 언어 명령

실제 작업: **왼팔/왼손으로 초록 포도를 집고, 오른팔/오른손으로 보라 포도를 집기.**

- **v3 학습 당시 변환에 사용한 문장:** `Pick and place the grapes into the box.`
- **v3 모델 추론 시:** 가능하면 학습에 쓴 **같은 문장**을 사용한다.
- **v4 이후 권장 문장(작업 내용에 맞게):** `Pick up the green grapes with the left hand and the purple grapes with the right hand.`
- 에피소드 모두 같은 문장이면 언어 간 작업 구별을 학습하는 것은 아니다. RGB와 State로 작업 패턴을 구별할 수는 있지만 일반화가 보장되지는 않는다.

## 1. [로컬 Ubuntu] 전체 에피소드 검사 및 LeRobot 변환

원본 경로: `~/tesollo_teleop/dataset/test/episode_*`

아래 블록은 **에피소드 전체 검사 후 통과한 에피소드만 한 번 변환**한다. 이미 같은 이름의 결과 폴더가 있으면 덮어쓰지 않는다.

```bash
cd ~/Isaac-GR00T || exit 1

DATA_ROOT="$HOME/tesollo_teleop/dataset/test"
DATASET_NAME="tesollo_dual_test_v4"  # 새 데이터셋마다 v5, v6...로 변경
TASK="Pick up the green grapes with the left hand and the purple grapes with the right hand."

VALID_EPISODES=()
INVALID_EPISODES=()

for ep in "$DATA_ROOT"/episode_*; do
    [ -d "$ep" ] || continue
    echo
    echo "========== $(basename "$ep") =========="

    if [ ! -f "$ep/episode.json" ]; then
        echo "[SKIP] episode.json 없음"
        INVALID_EPISODES+=("$ep")
        continue
    fi

    if ./.venv/bin/python convert_tesollo_to_gr00t.py \
        --source "$ep" \
        --output demo_data/_check_only \
        --mode dual \
        --timing resample \
        --task "$TASK" \
        --check-only; then
        VALID_EPISODES+=("$ep")
        echo "[PASS] $(basename "$ep")"
    else
        INVALID_EPISODES+=("$ep")
        echo "[FAIL] $(basename "$ep")"
    fi
done

echo "VALID   : ${#VALID_EPISODES[@]}"
echo "INVALID : ${#INVALID_EPISODES[@]}"
printf '%s\n' "${INVALID_EPISODES[@]}"

if [ "${#VALID_EPISODES[@]}" -eq 0 ]; then
    echo "ERROR: 정상 에피소드가 없습니다."
elif [ -e "demo_data/$DATASET_NAME" ]; then
    echo "ERROR: demo_data/$DATASET_NAME 이 이미 존재합니다. 새 이름을 사용하세요."
else
    ./.venv/bin/python convert_tesollo_to_gr00t.py \
        --source "${VALID_EPISODES[@]}" \
        --output "demo_data/$DATASET_NAME" \
        --mode dual \
        --timing resample \
        --task "$TASK"
fi
```

**주의:** `--check-only`의 종료 코드가 개별 에피소드의 유효성을 정확하게 반영한다는 전제이다. 검사 중 출력되는 경고나 프레임 누락도 직접 확인한다. 키보드 트리거는 변환 대상에 넣지 않는다. 기존 v3를 덮어쓰지 않는다.

## 2. [로컬 Ubuntu] 변환 결과 검증

```bash
cd ~/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v4"

./.venv/bin/python - "$DATASET_NAME" <<'PY'
import json
import sys
from pathlib import Path

root = Path("demo_data") / sys.argv[1]
info = json.loads((root / "meta/info.json").read_text())

n = info["total_episodes"]
parquets = sorted(root.glob("data/chunk-*/episode_*.parquet"))
videos = sorted(root.glob("videos/chunk-*/*/episode_*.mp4"))

print("========== LeRobot v2.1 ==========")
print("Episodes :", n)
print("Frames   :", info["total_frames"])
print("FPS      :", info["fps"])
print("Parquet  :", len(parquets))
print("Videos   :", len(videos))
print("State    :", info["features"]["observation.state"]["shape"])
print("Action   :", info["features"]["action"]["shape"])

assert n > 0
assert info["total_frames"] > 0
assert info["fps"] == 30
assert len(parquets) == n
assert len(videos) == n * 3
assert info["features"]["observation.state"]["shape"] == [60]
assert info["features"]["action"]["shape"] == [60]
print("LEROBOT DATASET VERIFIED!")
PY
```

검증은 **메타데이터와 파일 개수/형태 중심**이다. 영상 품질, 관절값 NaN, 동작 레이블 정확성까지 자동 검증했다고 볼 수는 없다.

## 3. [로컬 Ubuntu] RunPod으로 업로드

아래는 **2026-11-27 사용했던 Pod 주소 예시**다. **새 Pod를 만들면 IP와 SSH 포트가 달라질 수 있다.**

```bash
# 로컬 Ubuntu 터미널
cd ~/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v4"
POD_HOST="213.173.104.144"    # 새 Pod의 SSH 호스트로 변경
POD_PORT="22860"            # 새 Pod의 SSH 포트로 변경

# 로컬 데이터셋 경로 확인
ls -lh "demo_data/$DATASET_NAME/meta/info.json"

# 데이터 전송
rsync -avhP --no-owner --no-group --no-perms \
  -e "ssh -p $POD_PORT -i $HOME/.ssh/id_ed25519" \
  "demo_data/$DATASET_NAME/" \
  "root@$POD_HOST:/workspace/Isaac-GR00T/demo_data/$DATASET_NAME/"
```

- **기존 원격 폴더와 이름이 겹치면 먼저 확인**한다. 일반 rsync는 원격에만 남아 있는 예전 파일을 삭제하지 않으므로 **새 이름**으로 업로드하는 것이 안전하다.
- 업로드가 끝나야 새 데이터셋 기준 Stats를 생성할 수 있다.

## 4. [RunPod SSH] 업로드된 데이터 검증 및 Stats 생성

```bash
# RunPod SSH 터미널
cd /workspace/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v4"

./.venv/bin/python - "$DATASET_NAME" <<'PY'
import json, sys
from pathlib import Path
root = Path("demo_data") / sys.argv[1]
info = json.loads((root / "meta/info.json").read_text())
n = info["total_episodes"]
parquets = list(root.glob("data/chunk-*/episode_*.parquet"))
videos = list(root.glob("videos/chunk-*/*/episode_*.mp4"))
print("Episodes:", n, "Frames:", info["total_frames"], "FPS:", info["fps"])
print("Parquet:", len(parquets), "Videos:", len(videos))
assert n > 0 and len(parquets) == n and len(videos) == n * 3
assert info["fps"] == 30
assert info["features"]["observation.state"]["shape"] == [60]
assert info["features"]["action"]["shape"] == [60]
print("REMOTE DATASET VERIFIED!")
PY

./.venv/bin/python gr00t/data/stats.py \
  --dataset-path "demo_data/$DATASET_NAME" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/TESOLLO/tesollo_dual_config.py
```

**Stats는 항상 업로드 완료 후 새 데이터셋 기준으로 생성한다.** 기존 통계가 남아 있을 경우 학습에 사용되는 통계가 새로 계산된 것인지 확인한다.

## 5. [RunPod SSH] W&B 로그인 확인

```bash
cd /workspace/Isaac-GR00T || exit 1
uv run wandb status

# 실제 API 인증 확인
uv run python - <<'PY'
import wandb
try:
    viewer = wandb.Api(timeout=15).viewer
    print("W&B 인증 성공:", viewer.get("username"))
except Exception as exc:
    print("W&B 인증 확인 실패:", type(exc).__name__, str(exc))
PY
```

로그인이 필요하면 `uv run wandb login`을 실행한다. **API Key를 채팅이나 로그에 붙여넣지 않는다.**

## 6. [RunPod SSH] GR00T N1.7 20k Fine-tuning

현재 Workspace 할당량이 약 **100GB**인 상황을 고려하여 **20k 최종 체크포인트만 저장**하는 설정이다. (`SAVE_STEPS=20000`; 중간 체크포인트 없음.)

```bash
cd /workspace/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v4"

HF_HUB_ENABLE_HF_TRANSFER=0 \
NO_ALBUMENTATIONS_UPDATE=1 \
NUM_GPUS=1 \
MAX_STEPS=20000 \
SAVE_STEPS=20000 \
USE_WANDB=1 \
GLOBAL_BATCH_SIZE=32 \
DATALOADER_NUM_WORKERS=4 \
uv run bash examples/finetune.sh \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /workspace/Isaac-GR00T/demo_data/$DATASET_NAME \
  --modality-config-path examples/TESOLLO/tesollo_dual_config.py \
  --embodiment-tag NEW_EMBODIMENT \
  --output-dir /workspace/Isaac-GR00T/outputs/${DATASET_NAME}_20k \
  --experiment-name ${DATASET_NAME}_20k \
  --wandb-project tesollo_dual_60d
```

학습 시작 후 GPU/데이터셋 로딩/Step/Loss/W&B를 확인한다. W&B는 학습 로그용이며 데이터셋이나 학습 완료 모델을 Hugging Face에 자동 업로드하지 않는다. `nvidia/GR00T-N1.7-3B`는 **베이스 모델을 내려받는 지정값**이다.

## 7. [RunPod SSH] Workspace 용량 확인 및 정리

```bash
# 내 /workspace 데이터 사용량
 du -sh /workspace

# GR00T 프로젝트 폴더별 사용량
 du -h --max-depth=1 /workspace/Isaac-GR00T | sort -h

# 체크포인트별 사용량
 du -h --max-depth=2 /workspace/Isaac-GR00T/outputs | sort -h

# 데이터셋별 사용량
 du -h --max-depth=1 /workspace/Isaac-GR00T/demo_data | sort -h
```

- 이전 v2 20k 체크포인트 폴더 크기: 약 **36GB** (새 학습도 비슷할 수 있으나 보장되지 않음).
- `/workspace` 할당량이 100GB인 경우, 체크포인트 10k·20k를 모두 보관하면 용량이 부족할 수 있다.
- `df -h /workspace`는 공유 스토리지 전체 크기를 보여줄 수 있으므로, **내 사용량은 `du -sh /workspace`**, **할당량은 RunPod 대시보드**에서 함께 확인한다.
- 사용하지 않는 이전 `outputs/<old_model>`와 `demo_data/<old_dataset>`는 **백업 여부를 확인한 뒤 특정 경로만** 삭제한다. `.venv`, 현재 데이터셋, 진행 중인 학습 체크포인트는 삭제하지 않는다.

## 8. 학습 종료 후 체크포인트 확인 및 로컬 백업 (선택)

```bash
# RunPod SSH
cd /workspace/Isaac-GR00T
DATASET_NAME="tesollo_dual_test_v4"

du -sh "outputs/${DATASET_NAME}_20k"
find "outputs/${DATASET_NAME}_20k" -maxdepth 3 -type d | head -30
```

필요하면 **로컬 Ubuntu**에서 전체 학습 결과 폴더를 rsync로 백업한다.

```bash
cd ~/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v4"
POD_HOST="213.173.104.144"
POD_PORT="22860"

mkdir -p "checkpoints/${DATASET_NAME}_20k"
rsync -avhP --no-owner --no-group --no-perms \
  -e "ssh -p $POD_PORT -i $HOME/.ssh/id_ed25519" \
  "root@$POD_HOST:/workspace/Isaac-GR00T/outputs/${DATASET_NAME}_20k/" \
  "checkpoints/${DATASET_NAME}_20k/"
```

이는 학습 결과 **전체 폴더의 백업**이다. 실제 추론 모델 로딩에 사용할 체크포인트 디렉터리는 출력 폴더 구조를 보고 별도로 지정한다.

## 9. [로컬 Ubuntu] 학습 완료 모델 Offline Inference 및 결과 시각화

실제 로봇 및 ROS 연결 없이 저장된 LeRobot 데이터셋의 RGB 3뷰, Joint State, 언어 명령을 입력하여 Ground Truth Action과 예측 Action을 비교한다. 아래는 **실행 검증 완료된 v3 모델** 기준이다. 이후 버전은 모델과 데이터셋 경로를 함께 변경한다.

### 9-1. 모델, 데이터셋 및 평가 스크립트 확인

```bash
cd ~/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v3"
MODEL_PATH="checkpoints/tesollo-dual-60d-h32-v3-20k"

ls -lh "$MODEL_PATH"
ls -lh "demo_data/$DATASET_NAME/meta"
ls -lh open_loop_eval_upper_body_grid.py
```

평가 스크립트 `open_loop_eval_upper_body_grid.py`는 `~/Isaac-GR00T/`에 저장한다. 모델 경로에는 `config.json`, 모델 safetensors 및 `processor/` 등이 있어야 한다. v3의 State/Action Key는 `upper_body`, `left_hand`, `right_hand`이다.

### 9-2. 로컬 Stats 생성 (누락된 경우)

RunPod에서 생성한 Stats가 로컬 데이터셋에 없으면 아래 명령어를 실행한다. 모델 재학습이나 가중치 변경은 발생하지 않는다. Modality Config는 해당 모델의 학습 당시 설정과 동일해야 한다.

```bash
cd ~/Isaac-GR00T || exit 1
DATASET_NAME="tesollo_dual_test_v3"

if [ ! -f "demo_data/$DATASET_NAME/meta/stats.json" ]; then
    NO_ALBUMENTATIONS_UPDATE=1 \
    uv run python -m gr00t.data.stats \
      --dataset-path "demo_data/$DATASET_NAME" \
      --embodiment-tag NEW_EMBODIMENT \
      --modality-config-path examples/TESOLLO/tesollo_dual_config.py
fi
ls -lh "demo_data/$DATASET_NAME/meta/stats.json"
```

### 9-3. Offline Inference 실행 (RTX 5090)

```bash
cd ~/Isaac-GR00T || exit 1

NO_ALBUMENTATIONS_UPDATE=1 \
CUDA_VISIBLE_DEVICES=0 \
uv run python open_loop_eval_upper_body_grid.py \
  --model-path checkpoints/tesollo-dual-60d-h32-v3-20k \
  --dataset-path demo_data/tesollo_dual_test_v3 \
  --embodiment-tag NEW_EMBODIMENT \
  --traj-ids 0 \
  --steps 100000 \
  --execution-horizon 10 \
  --denoising-steps 4 \
  --dataset-fps 30 \
  --save-full-chunks-dir offline_eval/v3_20k_h10
```

- Prediction Horizon 32: 매 추론마다 `(32, 60)` Action Chunk 전체 저장.
- Execution Horizon 10: 앞 10 step씩 이어 붙여 비교하고, 다음 추론은 데이터셋의 실제 영상과 State를 사용한다.
- `--steps 100000`: 실제 에피소드 길이에서 제한된다.
- 여러 에피소드 평가: `--traj-ids 0 1 2 3 4`.
- Horizon 비교 시 `--execution-horizon 32` 및 별도 출력 폴더(예: `offline_eval/v3_20k_h32`) 사용.
- 기존 결과를 보존하려면 별도 출력 폴더를 지정한다.

### 9-4. 결과 확인

```bash
cd ~/Isaac-GR00T || exit 1
OUT="offline_eval/v3_20k_h10/traj_0"
ls -lh "$OUT"
cat "$OUT/metrics.csv"
cat "$OUT/joint_metrics.csv"
cat "$OUT/chunk_summary.csv"
xdg-open "$OUT"
```

| 파일 | 내용 |
|---|---|
| `full_chunks.npz` | 전체 Action Chunk, GT, State, stitched prediction |
| `actions_60j.csv` | 프레임별 GT / Prediction / Error |
| `full_chunk_predictions.csv` | 모든 추론 시점의 32-step 예측 |
| `metrics.csv` | 전체 및 그룹별 MAE / RMSE / MSE |
| `joint_metrics.csv` | 관절별 MAE / RMSE |
| `chunk_summary.csv` | Chunk 내부 변화량, 경계 불연속성 및 중첩 예측 편차 |
| `upper_body_comparison.png` | 상체 20개 관절, 5행×4열 |
| `left_hand_comparison.png` | 왼손 20개 관절, 5행×4열 |
| `right_hand_comparison.png` | 오른손 20개 관절, 5행×4열 |

### 9-5. 기존 추론 결과에서 그래프만 다시 생성

기존 `full_chunks.npz`를 사용하므로 GPU 추론을 다시 실행할 필요가 없다.

```bash
cd ~/Isaac-GR00T || exit 1

uv run python open_loop_eval_upper_body_grid.py \
  --replot-npz offline_eval/v3_20k_h10/traj_0/full_chunks.npz

xdg-open offline_eval/v3_20k_h10/traj_0/
```

세 비교 PNG를 5행×4열, 160 DPI로 다시 저장한다. GT, stitched prediction, 전체 미래 Action Chunk를 표시한다. 같은 이름의 PNG는 덮어쓰지만 기존 CSV/NPZ는 유지한다. 손가락 행은 Thumb → Index → Middle → Ring → Pinky 순서(관절 배열이 손가락별 연속 4개라는 가정)로 표시하므로 실제 모델의 관절 순서와 일치하는지 확인한다.

### 9-6. v3 20k Offline Inference 검증 기록 (2026-11-30)

| 항목 | 결과 |
|---|---:|
| Trajectory ID | 0 |
| 평가 프레임 | 735 |
| 추론 횟수 | 74 |
| Full chunks | `(74, 32, 60)` |
| Stitched predictions | `(735, 60)` |
| MAE | 0.00622383 rad (약 0.357°) |
| RMSE | 0.0153836 rad (약 0.881°) |
| MSE | 0.0002366543 rad² |
| 마지막 4회 추론 시간 | 약 54~56 ms |

위 수치는 기존 평가 스크립트의 실제 실행 로그이며, 변경된 그래프 레이아웃은 시각화만 수정한다. 단일 에피소드의 Open-loop 평가이므로 실제 로봇 성공률이나 미학습 환경의 일반화 성능을 보장하지 않는다. 추가 검증 시 미학습 에피소드도 별도로 평가한다.

## 10. 매번 체크리스트

- [ ] 원본 에피소드 수집 완료, 미완성 에피소드 제외
- [ ] `DATASET_NAME`을 새 이름으로 변경
- [ ] 실제 작업에 맞는 `TASK` 문장 확인
- [ ] 전체 `--check-only` 결과 확인 및 정상 에피소드만 변환
- [ ] LeRobot 데이터셋 Episodes/Frames/FPS/60D/3뷰 검증
- [ ] 새 Pod IP/포트 확인 후 rsync 업로드
- [ ] RunPod의 에피소드 수가 로컬과 같은지 확인
- [ ] 업로드 완료 후 Stats 생성
- [ ] W&B 로그인 확인
- [ ] `du -sh /workspace`로 용량 확인
- [ ] 20k 학습 시작, Step/Loss/W&B 확인
- [ ] 체크포인트 백업 후 Pod/불필요한 파일 정리
- [ ] 로컬 모델 및 해당 데이터셋 확인, Stats 누락 시 생성
- [ ] Offline Inference 실행 및 MAE/RMSE, Chunk 경계 확인
- [ ] 상체/양손 5행×4열 비교 그래프 확인
