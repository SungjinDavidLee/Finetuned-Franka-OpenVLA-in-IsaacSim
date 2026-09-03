# Isaac Sim 관측으로 OpenVLA 파인튜닝하기

[English](README.md) | [한국어](README_ko.md)

> 순천향대학교 시스템지능연구실에서 수행한 연구입니다.

`openvla/openvla-7b-finetuned-libero-spatial`은 MuJoCo에서 **84.4%**, Isaac Sim
6.0.1에서 **16.8%**를 낸다. 같은 체크포인트, 같은 seed, 같은 220스텝 예산이다.
격차의 상당 부분이 렌더링 도메인 갭이라면 Isaac 관측으로 파인튜닝해 메울 수
있어야 한다.

격차는 메워지지 않았다. 자리를 옮겼을 뿐이다.

| | 제로샷 | 파인튜닝 | z |
|---|---:|---:|---:|
| Task 성공 | 84 / 500 (16.8%) | 86 / 500 (17.2%) | +0.17 |
| **S4 접촉** | **232** | **306** | **+4.69** |
| **S1 목표 선택** | **490** | **449** | **−5.42** |

접촉은 유의하게 좋아졌고 목표 선택은 유의하게 나빠졌다. 두 방향이 총합에서
상쇄됐다.

![단계별 낙폭](figures/stage_funnel.png)

**단계별 프로토콜이 없었다면 "효과 없음"으로 기록됐을 결과다.**

---

## 얻은 것과 잃은 것

**접촉이 개선됐고, 그것이 파인튜닝의 목적이었다.** 제로샷에서 가장 큰 낙폭이던
S3→S4 구간이 244건에서 132건으로 절반이 됐다. 그 전이의 조건부 통과율은
48.7%에서 69.9%로 올랐고, S4 이후 모든 단계가 함께 상승했다. 렌더링 차이가 접촉
실패의 원인 중 하나였다는 가설이 뒷받침된다.

**목표 선택이 나빠졌고, 그것은 의도한 바가 아니다.** S1은 최초 파지 시도가
명령문이 지정한 그릇을 향하는지를 본다. 여기서 41건을 잃었다. 학습 데이터에는
언어 접지를 강화하는 신호가 없으므로, **보존되어야 할 능력이 손상된 것**이다.

![단계별 유의성](figures/stage_significance.png)

---

## 데이터

Isaac 성공률이 16.8%라 정책 롤아웃만으로는 학습 데이터를 모을 수 없다. 두 경로를
합쳤다.

**replay** — MuJoCo 데모의 EEF 궤적을 Isaac에서 재생하고 RTX 관측을 새로 촬영한다.
액션은 사람 시연의 것이고 이미지만 바뀐다. 844개 중 494개에서 파지가 성립했다.

**rollout** — 정책이 Isaac에서 스스로 성공한 에피소드다. 액션은 정책 자신의
출력이라 지도 신호로는 약하지만, 관측은 같은 Isaac 렌더이고 그것이 적응
대상이다. 97개이며, replay가 88개 전부 접근 도중 IK 실패로 종료된 task 6을 담은
유일한 경로다.

```
591 에피소드, 53,294 스텝
```

전처리는 추론 서버를 그대로 재현했다. 학습 입력과 추론 입력이 어긋나면 학습이
무의미해진다.

```
640×480 → 정사각 크롭 480×480 → 중앙 크롭 √0.35 → 284×284 → 224×224 BILINEAR
```

액션 규약을 잘못 쓰면 모든 파지 라벨이 뒤집히는데, 그 함정을 포함한 상세는
[`docs/finetune_pipeline.md`](docs/finetune_pipeline.md)에 있다.

---

## 학습

| | |
|---|---|
| 베이스 | `openvla-7b-finetuned-libero-spatial` |
| 방식 | LoRA rank 32 |
| 학습 파라미터 | 110,828,288 / 7,652,065,472 (1.45%) |
| batch | 16 |
| steps | 8,000 (약 5 epoch) |
| 하드웨어 | RTX PRO 6000 Blackwell 96 GB × 1 |
| 소요 | 3시간 30분 |
| 최종 action accuracy | 0.857 |

평가는 제로샷과 동일한 어댑터, 하네스, seed, crop, 스텝 예산을 쓴다. **모델
하나만 바뀐 비교다.**

---

## 태스크별

![태스크별 성공](figures/task_three_way.png)

task 3은 14에서 35로 올랐다. task 6은 파인튜닝 전 가장 잘하던 태스크였는데 39에서
23으로 떨어졌으며, 롤아웃만으로 학습한 유일한 태스크다. task 1과 9는 0이 됐다.

태스크별 학습 데이터 수와 성능 변화의 상관은 낮다(r = 0.24). task 1은 84개로 가장
많은데 하락했고 task 3은 75개로 크게 올랐다. **데이터 양만으로는 설명되지
않는다.**

![평면 대 받침](figures/planar_vs_support.png)

받침 태스크는 0에 가까운 채 변화가 없다. 이들의 실패 원인은 렌더링이 아니라 자산
형상이다. Isaac의 스토브는 LIBERO보다 5.2 cm, 캐비닛은 9.7 cm 낮으며 관측
적응으로는 메울 수 없다.

---

## 구성

```
docs/
  finetune_comparison.md   전체 보고서: 결과, 태스크별, 한계
  finetune_pipeline.md     데이터 수집, 전처리, 액션 규약
data/
  zeroshot/summary.json    제로샷 500 에피소드
  finetuned/summary.json   파인튜닝 500 에피소드
scripts/
  make_replay_npz.py            MuJoCo NPZ → replay 입력
  make_episode_poses.py         initial_state → 에피소드별 물체 포즈
  build_finetune_dataset.py     캡처 프레임 + 액션 → 데이터셋 NPZ
  fix_dataset_actions.py        액션 규약 교정, state 필드 추가
  rlds_builder/                 RLDS 데이터셋 TFDS 빌더
  make_figures.py               요약에서 모든 그림을 재생성
figures/
```

그림은 하드코딩이 아니라 실행 요약에서 생성된다.

```bash
python3 scripts/make_figures.py --out figures/
```

---

## 한계

**액션이 MuJoCo의 것이다.** replay 494개의 액션은 Isaac 접촉 물리에 맞춰 최적화된
적이 없는 시연 궤적이다. Isaac에서 직접 수집한 시연이 낫지만 성공률 16.8%로는 그
양을 확보할 수 없다.

**데모에 해제 동작이 없다.** MuJoCo 에피소드는 배치 술어가 참이 되는 순간 종료되며
그리퍼가 닫힌 채로 끝난다(`gripper_qpos` 0.0018). "접시 위에서 열어라"라는 예시가
부족하다.

**단일 조건만 시험했다.** LoRA rank 32, 8,000 스텝 하나다. rank나 스텝을 줄이면
접촉 개선을 유지하면서 목표 선택을 보존할 수 있는지는 확인하지 않았다.

**task 4는 학습 데이터가 4개다.** replay로도 rollout으로도 더 확보할 수 없었다.

**태스크당 50 에피소드**는 태스크 단위 결론에 충분하지 않다. 500 기준의 결론만
통계적으로 뒷받침된다.

---

## 관련 저장소

| 저장소 | 내용 |
|---|---|
| [Libero-Spatial-MuJoCo-Baseline](https://github.com/bbiyak12e/Libero-Spatial-MuJoCo-Baseline) | 기준 측정, 422/500 (84.4%) |
| [Libero-Spatial-IsaacSim](https://github.com/bbiyak12e/Libero-Spatial-IsaacSim) | 최초 재현, 43/500 |
| [Libero-Failure-Analysis-IsaacSim](https://github.com/bbiyak12e/Libero-Failure-Analysis-IsaacSim) | S0–S10 프로토콜, 48/500 |
| [Libero-Harness-Tuning-IsaacSim](https://github.com/bbiyak12e/Libero-Harness-Tuning-IsaacSim) | 하네스 종료 정책, 88/500 |
| [Libero-Evaluation-and-Finetuning](https://github.com/bbiyak12e/Libero-Evaluation-and-Finetuning) | 단계 판정 결함, 84/500 |

## 라이선스

MIT. LIBERO와 OpenVLA도 MIT 라이선스다.
