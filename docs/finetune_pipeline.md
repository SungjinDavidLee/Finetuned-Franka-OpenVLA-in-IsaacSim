# Isaac 관측 파인튜닝 데이터 파이프라인

`openvla-7b-finetuned-libero-spatial`은 MuJoCo 렌더로 학습됐고 Isaac RTX
화면에서는 16.8%를 낸다. 격차의 상당 부분이 렌더링 도메인 갭이라면, Isaac
관측으로 파인튜닝하는 것이 다음 수순이다.

문제는 성공률 16.8%로는 정책 롤아웃만으로 데이터를 모을 수 없다는 점이다.

---

## 두 경로

### replay

MuJoCo 벤치마크에서 성공한 데모의 EEF 궤적을 Isaac에서 재생하고 RTX 관측을
새로 촬영한다. 액션은 사람 시연의 것이고 이미지만 바뀐다.

```
MuJoCo NPZ 844개 (성공분, 84.4%)
  ↓ eef_pos / eef_quat 를 Lula IK 로 재생
Isaac RTX 관측 새로 촬영
  ↓ 파지 성립 여부로 필터
494개
```

### rollout

정책이 스스로 성공한 에피소드다. 액션은 정책 자신의 출력이라 지도 신호로는
약하지만, 관측은 같은 Isaac 렌더이고 그것이 적응 대상이다.

`v13_s5fix_50ep`의 성공분 97개를 썼다. **task 6을 담은 유일한 경로다.**

---

## 초기 배치 정합

브리지는 태스크당 고정 배치 하나를 쓰는데, 데모 궤적은 에피소드마다 다른
배치를 향해 기록돼 있다. 그대로 재생하면 그릇이 없는 곳에서 손을 닫는다.

`initial_state`(92차원)에서 물체 포즈를 뽑아 에피소드별 pose JSON을 만들었다.
qpos는 1만큼 오프셋되어 있으며, 10개 태스크 모두 같은 free joint 순서를
쓴다(MuJoCo 모델에서 확인).

```
qposadr  9  akita_black_bowl_1              → initial_state[10:17]
qposadr 16  akita_black_bowl_2              → [17:24]
qposadr 23  cookies_1                       → [24:31]
qposadr 30  glazed_rim_porcelain_ramekin_1  → [31:38]
qposadr 37  plate_1                         → [38:45]
```

각 블록은 `[x, y, z, qw, qx, qy, qz]`이고 pose JSON의 WXYZ 규약과 일치한다.
`wooden_cabinet_1_main`은 free joint가 없는 고정 객체라 템플릿 값을 유지한다.

검증은 이렇게 했다. 배포된 pose JSON은 task 0 episode_000의 배치로 만들어졌고,
그 에피소드의 `initial_state`에서 생성한 결과가 원본과 소수점 5자리까지
일치한다.

---

## 재현율

844개 replay 결과다.

| Task | 파지 성립 | 비율 |
|---:|---:|---:|
| 0 | 48 / 98 | 49% |
| 1 | 76 / 90 | 84% |
| 2 | 64 / 84 | 76% |
| 3 | 64 / 96 | 67% |
| 4 | 4 / 68 | 6% |
| 5 | 72 / 88 | 82% |
| 6 | **0 / 88** | **0%** |
| 7 | 82 / 82 | 100% |
| 8 | 46 / 74 | 62% |
| 9 | 38 / 76 | 50% |
| 합계 | 494 / 844 | 58.5% |

task 6은 88개 전부가 접근 도중 IK 실패로 종료됐다. 원인과 시도한 대응은
`rejected_hypotheses.md` 5장에 있다.

전체의 55%(468/844)에서 IK 실패로 조기 종료가 있었으나, 대부분은 파지 이후
후반부였다. replay는 설계상 IK 실패를 전파하므로 그 시점에서 궤적이 끊긴다.

---

## 최종 구성

```
591 에피소드, 53,294 스텝
```

| Task | replay | rollout | 합계 |
|---:|---:|---:|---:|
| 0 | 48 | 16 | 64 |
| 1 | 76 | 8 | 84 |
| 2 | 64 | 15 | 79 |
| 3 | 64 | 11 | 75 |
| 4 | 4 | 0 | **4** |
| 5 | 72 | 1 | 73 |
| 6 | 0 | 33 | 33 |
| 7 | 82 | 0 | 82 |
| 8 | 46 | 9 | 55 |
| 9 | 38 | 4 | 42 |

task 4는 4개뿐이다. 정책 롤아웃 성공률이 0–2%이고 데모 재현도 6%에 그쳐
어느 경로로도 시연을 확보할 수 없었다. 데이터 수집 문제가 아니라 태스크
난이도 문제이며, 이 태스크의 파인튜닝 효과는 기대하기 어렵다.

---

## 전처리

학습 입력과 추론 입력이 어긋나면 학습이 무의미해진다. 서버의
`preprocess_openvla_image`를 그대로 재현했다.

```
640×480  →  정사각 크롭 480×480
         →  중앙 크롭, 변마다 √0.35 = 0.5916 → 284×284
         →  224×224 BILINEAR
```

면적이 아니라 변에 √를 적용하는 것이 핵심이다. 그래야 요청한 crop
*면적* 0.35가 보존된다.

캡처는 에피소드당 프레임 수가 액션보다 하나 많다. `frame[i]`가 `action[i]`를
취한 관측이고 마지막 프레임은 종료 상태이므로, 꼬리 프레임을 버린다.

---

## 액션 규약

세 곳에서 규약이 다르다.

| 위치 | 규약 |
|---|---|
| OpenVLA 추론 출력 | 0 = close, 1 = open |
| NPZ `action_env` | −1 = open, +1 = close |
| RLDS 저장 | −1 = open, +1 = close |

`libero_dataset_transform`이 `clip(x, 0, 1)` 후 `1 − x`를 적용하므로, RLDS에는
LIBERO 원본 규약으로 저장해야 최종 라벨이 OpenVLA 출력 형식이 된다.

```
저장 −1 (open)  → clip 0 → invert 1 → 라벨 open   ✓
저장 +1 (close) → clip 1 → invert 0 → 라벨 close  ✓
```

`action_raw`(0/1)를 그대로 넣으면 라벨이 뒤집혀 "잡아야 할 때 열고 놓아야 할
때 닫는" 모델이 된다.

`action_env`의 부호는 `gripper_qpos`와 대조해 확인했다. −1일 때 핑거가
0.039 m(열림)에 있고 +1일 때 0.0005 m(닫힘)로 간다.

rollout은 로그의 `raw=[...]`가 정책 원출력(0/1)이므로 `1 − 2·raw`로
변환했다.

---

## RLDS 변환

스키마는 `libero_spatial_no_noops`를 그대로 따른다. 같은 로봇, 같은 7-D
end-effector 액션, 같은 224×224이므로 기존 `libero_dataset_transform`을
변경 없이 쓸 수 있다.

원본과 다른 점 둘이다.

**`wrist_image` 없음.** Isaac 캡처는 agentview 하나뿐이다. 설정에서
`"wrist": None`으로 두면 로더가 패딩 이미지를 넣는다. OpenVLA는 어차피
단일 시점만 입력받는다.

**`state`는 0으로 채움.** 설정이 `state_obs_keys`를 선언하고 변환 함수가
`observation["state"]`를 슬라이싱하므로 필드는 있어야 하지만, 학습 로더가
`load_proprio=False`로 동작해 값을 읽지 않는다. OpenVLA는 이미지와 명령문만
조건으로 쓴다.

### 등록

```python
# prismatic/vla/datasets/rlds/oxe/configs.py
"isaac_libero_spatial": {
    "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
    "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
    "state_obs_keys": ["EEF_state", None, "gripper_state"],
    "state_encoding": StateEncoding.POS_EULER,
    "action_encoding": ActionEncoding.EEF_POS,
},

# prismatic/vla/datasets/rlds/oxe/transforms.py
"isaac_libero_spatial": libero_dataset_transform,
```

### 검증

`RLDSDataset`으로 한 배치를 뽑아 확인했다.

```
image  (1, 224, 224, 3) uint8
action (1, 7), 그리퍼 성분 1.0
lang   "pick up the black bowl on the ramekin and place it on the ..."
```

RLDS에 −1(open)로 저장한 것이 변환을 거쳐 1(open)이 됐다. 생성된
`dataset_statistics.json`의 그리퍼 분위수도 q01 = 0.0, q99 = 1.0으로 나온다.

---

## 학습

| 항목 | 값 |
|---|---|
| 베이스 | `openvla-7b-finetuned-libero-spatial` |
| 방식 | LoRA rank 32 |
| 학습 파라미터 | 110,828,288 / 7,652,065,472 (1.45%) |
| batch | 16 |
| max steps | 8,000 (약 5 epoch) |
| GPU | RTX PRO 6000 Blackwell 96 GB × 1 |

```bash
export WANDB_MODE=offline
torchrun --standalone --nnodes 1 --nproc-per-node 1 \
  vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b-finetuned-libero-spatial \
  --data_root_dir ~/tensorflow_datasets \
  --dataset_name isaac_libero_spatial \
  --run_root_dir ~/openvla_runs \
  --batch_size 16 \
  --max_steps 8000 \
  --save_steps 1000 \
  --use_lora True --lora_rank 32
```

### 베이스 모델 선택

순수 `openvla-7b`가 아니라 LIBERO 파인튜닝본에서 이어 학습한다. 이유는
셋이다.

53,294 스텝은 태스크를 처음부터 배우기에 부족하다. 비교 기준이 유지되어야
개선폭을 읽을 수 있다. 그리고 목적이 태스크 학습이 아니라 도메인 적응이다.

### 다중 GPU

`--nproc-per-node 2`로 두 장을 쓰면 NCCL collective가 타임아웃된다.

```
Received a dump signal due to a collective timeout
Last enqueued NCCL work: 1, last completed NCCL work: -1
```

Blackwell Max-Q는 NVLink가 없어 PCIe로 통신하며, 이 환경에서 첫 collective가
완료되지 않았다. `NCCL_P2P_DISABLE=1` 등을 시도할 수 있으나 단일 GPU로도
96 GB이므로 batch 16이 충분히 들어간다.

`finetune.py`가 DDP를 무조건 쓰므로 GPU 한 장이라도 `torchrun`으로 실행해야
프로세스 그룹이 초기화된다.

---

## 평가 계획

어댑터와 하네스는 그대로 두고 모델만 바꾼다.

```bash
python bridge/openvla_server.py \
  --model <파인튜닝 체크포인트> \
  --unnorm-key isaac_libero_spatial \
  --host 127.0.0.1 --port 8000 \
  --device cuda --dtype bfloat16 \
  --center-crop --square-crop --center-crop-area 0.35
```

벤치마크 명령은 동일하다. 비교 대상은 판정 수정본 84 / 500이며, 같은 판정
기준으로 측정된 유일한 데이터다.

특히 볼 것은 S3 → S4 낙폭(현재 244)이다. 도메인 적응이 통했다면 접촉
단계에서 개선이 나타나야 한다.

학습 데이터가 적었던 task 4(4개)와 rollout만 있는 task 6(33개)이 나빠지지
않는지도 확인해야 한다.
