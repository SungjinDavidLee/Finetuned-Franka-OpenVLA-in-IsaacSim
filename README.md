# Fine-tuning OpenVLA on human demonstration data

> Research conducted at the System Intelligence Laboratory, Soonchunhyang University.

[English](README.md) | [한국어](README_ko.md)

---

## 1. Context

`openvla-7b-finetuned-libero-spatial` performs the ten LIBERO-Spatial tasks at
**84.4%** in MuJoCo, the environment it was trained in. Moved to Isaac Sim 6.0.1
with the same checkpoint and seed it initially scored **8.6%**; earlier stages of
this work repaired the episode-termination condition and several evaluator
defects, bringing it to **16.8%**.

If much of the remaining gap is the **difference in rendering**, re-training on
Isaac imagery should close it. This repository records that attempt.

### What it was taught with

At a 16.8% success rate the policy's own successes are too few to collect —
500 attempts yield 84. Two sources were combined.

| Source | Who produced the motion | Method | Obtained |
|---|---|---|---:|
| replay | a person | Replay LIBERO's released human teleoperation records in Isaac and **film the view afresh** | 494 |
| rollout | the policy | Episodes the pre-fine-tuning policy completed on its own in Isaac | 97 |

```
591 episodes,  53,294 steps
```

**Only the imagery changed.** The motions are the human operator's, and what the
model has to adapt to is Isaac's rendering.

Evaluation uses exactly the zero-shot conditions — same adapter, termination
rules, seed, preprocessing and step budget. **Only the model differs.**

---

## 2. Result — the total is unchanged; capability moved

| | zero-shot | fine-tuned |
|---|---:|---:|
| placement success | 84 / 500 (16.8%) | 86 / 500 (17.2%) |

**It looks like nothing happened.** The stage breakdown says otherwise.

This study splits "pick and place" into eleven stages and records how far each
attempt got. The scheme is not part of LIBERO; it was added in an earlier stage.

| Stage | zero-shot | fine-tuned | difference |
|---|---:|---:|---:|
| **S1 chose the named object** | **490** | **449** | **−41** |
| S2 reached it | 492 | 450 | −42 |
| S3 assumed a grasp pose | 476 | 438 | −38 |
| **S4 gripper went in and touched** | **232** | **306** | **+74** |
| S5 gripper closed and held | 148 | 222 | +74 |
| S6 lifted the object | 109 | 158 | +49 |
| S7 cleared the surface | 67 | 96 | +29 |
| S8 carried it to the plate | 56 | 79 | +23 |
| S9 set it down | 48 | 66 | +18 |
| S10 opened and withdrew | 36 | 47 | +11 |

**The early stages got worse and the later ones got better.** The two directions
cancel in the total, which is why it reads as "no effect".

![Stage-wise passes](figures/stage_funnel.png)

Both are significant under a two-proportion test.

```
S4 contact          +74    z = +4.69
S1 target choice    −41    z = −5.42
placement success    +2    z = +0.17   (not significant)
```

![Stage-wise significance](figures/stage_significance.png)

**Without the staged verdicts this result would have been recorded as "no
effect".**

---

## 3. What was gained — contact

The largest drop in the zero-shot funnel was S3 → S4: the pose is right but the
gripper does not get in.

| | zero-shot | fine-tuned |
|---|---:|---:|
| passed S3 | 476 | 438 |
| passed S4 | 232 | 306 |
| drop | **244** | **132** |
| conditional pass rate | 48.7% | **69.9%** |

**The drop halved and every stage after S4 rose with it.** This supports the
hypothesis that rendering difference was one cause of contact failure.

---

## 4. What was lost — the early stages

S1 asks whether **the first grasp attempt targets the named object**. The staged
verdict lost 41 there, and S2 and S3 fell by similar margins.

The training data contains motion only, with **no signal that reinforces
language grounding**. One reading is that an ability the model already had was
overwritten during training, which was not the intent.

### This figure is not conclusive

A later recount, comparing the coordinates of the first grasp attempt against
the object coordinates directly, gave a different answer.

| | staged verdict S1 | coordinate recount |
|---|---:|---:|
| zero-shot | 490 / 500 (98%) | 384 / 500 (77%) |
| fine-tuned | 449 / 500 (90%) | 387 / 500 (77%) |

**By coordinates there is no difference.** The two instruments disagree, and a
later experiment confirmed that the staged S1 does not reliably detect object
misidentification
([next repository](https://github.com/bbiyak12e/OpenVLA-Noise-Franka-in-IsaacSim),
observation 6).

**Whether the −41 is a real loss of ability or noise in the verdict cannot be
settled from this experiment alone.** The S2 and S3 drops carry the same caveat.

---

## 5. By the grasp criterion the improvement is clearer

Placement success asks only whether **the bowl ended on the plate**. An episode
that never closed the gripper and pushed the bowl along with the wrist also
passes. Episodes that actually held the bowl were therefore counted separately.

| | placement success | actually held the bowl | share of successes |
|---|---:|---:|---:|
| zero-shot | 84 (16.8%) | 63 (12.6%) | 75% |
| fine-tuned | 86 (17.2%) | **80 (16.0%)** | **93%** |

![Success under two criteria](figures/grasp_quality_en.png)

**By placement the gap is 2 episodes; by grasp it is 17.** Of the zero-shot's 84
successes, 21 moved the bowl without holding it; for the fine-tuned model only 6.

**What fine-tuning raised was not the count of successes but the quality of the
grasp.** The placement criterion alone does not show it.

---

## 6. Variation across tasks

| Task | training episodes | replay share | zero-shot | fine-tuned | difference |
|---:|---:|---:|---:|---:|---:|
| 3 | 75 | 85% | 14 | **35** | **+21** |
| 8 | 55 | 84% | 3 | 13 | +10 |
| 0 | 64 | 75% | 7 | 9 | +2 |
| 4 | 4 | 100% | 0 | 0 | 0 |
| 5 | 73 | 99% | 0 | 0 | 0 |
| 7 | 82 | 100% | 0 | 0 | 0 |
| 9 | 42 | 90% | 4 | **0** | −4 |
| 1 | 84 | 90% | 5 | **0** | −5 |
| 2 | 79 | 81% | 12 | 6 | −6 |
| 6 | 33 | **0%** | 39 | **23** | **−16** |

![Per-task success](figures/task_three_way.png)

**The correlation between training volume and performance change is weak**
(r = 0.24). Task 1 had the most data at 84 and went to zero; task 3 had 75 and
rose sharply.

**Task 6 is unusual.** All 88 of its replay attempts ended in inverse-kinematics
failure during the approach, so it is the only task trained on rollouts alone.
It was the strongest task zero-shot at 39 and fell to 23.

### Tasks with the bowl on a support did not move

```
flat-surface tasks (0, 1, 2, 3, 6, 8)    80 -> 86
support tasks (4, 5, 7, 9)                4 ->  0
```

![Planar versus support](figures/planar_vs_support.png)

**Their failure cause is not rendering but object geometry.** The Isaac stove
sits 5.2 cm and the cabinet 9.7 cm lower than in LIBERO. No amount of visual
adaptation changes a height.

---

## 7. Training configuration

| | |
|---|---|
| Base | `openvla-7b-finetuned-libero-spatial` |
| Method | LoRA rank 32, dropout 0.0 |
| Trainable parameters | 110,828,288 / 7,652,065,472 (**1.45%**) |
| batch / learning rate | 16 / 5e-4 |
| steps | 8,000 (about 5 epochs) |
| Hardware | RTX PRO 6000 Blackwell 96 GB × 1 |
| Time | 3 h 30 min |
| Final action accuracy | 0.857 |
| Final L1 loss | 0.019 |

The base is the LIBERO fine-tune rather than plain `openvla-7b` for three
reasons: 53,294 steps is too little to learn the tasks from scratch, the
comparison baseline must be preserved to read the improvement, and the goal is
**visual adaptation** rather than task learning.

### Preprocessing was matched exactly to the inference server

If the training input and the inference input diverge, the training is
meaningless.

```
640x480  ->  square crop 480x480  ->  centre crop sqrt(0.35) -> 284x284  ->  224x224
```

The key is applying the square root **to the side, not the area**, so that the
requested crop area of 0.35 is preserved.

The numbers used for gripper open and close also need care. Getting them wrong
**inverts every grasp label.** Details are in
[`docs/finetune_pipeline.md`](docs/finetune_pipeline.md).

---

## 8. Conclusion

**Fine-tuning did not add capability; it moved it.**

```
gained   contact        S3 -> S4 conditional pass rate 48.7% -> 69.9%
lost     early stages   S1-S3 each down 38-42  (verdict reliability in doubt)
```

By placement the score is unchanged, 16.8% to 17.2%; **by grasp it rose from
12.6% to 16.0%**, and the share of successes that actually held the bowl went
from 75% to 93%.

**Neither change would have been visible without the staged verdicts and the
grasp instrumentation.**

---

## 9. Limitations

**The motions are MuJoCo's.** The 494 replay motions were recorded in MuJoCo and
were never optimised for Isaac contact physics. Demonstrations made directly in
Isaac would be better, but a 16.8% success rate cannot supply that volume. The
attempt to get past this limit is the
[next repository](https://github.com/bbiyak12e/OpenVLA-Noise-Franka-in-IsaacSim).

**The demonstrations contain no release.** A MuJoCo episode ends the moment the
placement predicate becomes true, with the gripper still closed. Examples of
"open it above the plate" are scarce.

**Only one configuration was tried.** LoRA rank 32, 8,000 steps. Whether fewer
steps would keep the contact gain while reducing the early-stage loss was not
tested.

**Task 4 has four training episodes.** Neither replay nor rollout could supply
more.

**Fifty attempts per task is not enough for per-task conclusions.** Only the
500-attempt conclusions are statistically supported.

---

## 10. Layout

```
docs/
  finetune_comparison.md   full report: results, per task, limitations
  finetune_pipeline.md     data collection, preprocessing, action convention
data/
  zeroshot/summary.json    500 zero-shot episodes
  finetuned/summary.json   500 fine-tuned episodes
scripts/
  make_replay_npz.py            MuJoCo NPZ -> replay input
  make_episode_poses.py         initial state -> per-episode object poses
  build_finetune_dataset.py     captured frames + motions -> training data
  fix_dataset_actions.py        action convention correction
  rlds_builder/                 dataset builder for training
  make_figures.py               regenerate every figure from the summaries
figures/
```

Figures are generated from the run summaries, not hard-coded.

```
python3 scripts/make_figures.py --out figures/
```

---

## 11. Related work in this series

The study is divided into eight stages, each in its own repository.

| Stage | Repository | Result |
|---|---|---|
| MuJoCo baseline | [Libero-Spatial-MuJoCo-Baseline](https://github.com/bbiyak12e/Libero-Spatial-MuJoCo-Baseline) | 422/500 (84.4%) |
| Porting to Isaac Sim | [Libero-Spatial-IsaacSim](https://github.com/bbiyak12e/Libero-Spatial-IsaacSim) | 43/500 (8.6%) |
| The eleven-stage scheme | [Libero-Failure-Analysis-IsaacSim](https://github.com/bbiyak12e/Libero-Failure-Analysis-IsaacSim) | 48/500 (9.6%) |
| Termination condition fix | [Libero-Harness-Tuning-IsaacSim](https://github.com/bbiyak12e/Libero-Harness-Tuning-IsaacSim) | 88/500 (17.6%) |
| Instruction wording experiment | [Libero-Prompt-AB-IsaacSim](https://github.com/bbiyak12e/Libero-Prompt-AB-IsaacSim) | 25/500 (5.0%) |
| Evaluator defect repair | [Libero-Evaluation-and-Finetuning](https://github.com/bbiyak12e/Libero-Evaluation-and-Finetuning) | 84/500 (16.8%) |
| **Training on human demonstrations** | **this repository** | **86/500 (17.2%)** |
| Training on program-generated data | [OpenVLA-Noise-Franka-in-IsaacSim](https://github.com/bbiyak12e/OpenVLA-Noise-Franka-in-IsaacSim) | 37/500 (7.4%) |

## License

MIT. LIBERO and OpenVLA are also MIT licensed.
