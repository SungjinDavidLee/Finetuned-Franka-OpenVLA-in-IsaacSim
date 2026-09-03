# Fine-tuning OpenVLA on Isaac Sim observations

[English](README.md) | [한국어](README_ko.md)

> Research conducted at the System Intelligence Laboratory, Soonchunhyang University.

`openvla/openvla-7b-finetuned-libero-spatial` scores **84.4%** on LIBERO-Spatial
in MuJoCo and **16.8%** in Isaac Sim 6.0.1 — same checkpoint, same seed, same
220-step budget. If most of that gap is a rendering domain shift, fine-tuning on
Isaac observations should close it.

It did not close the gap. It moved it.

| | Zero-shot | Fine-tuned | z |
|---|---:|---:|---:|
| Task success | 84 / 500 (16.8%) | 86 / 500 (17.2%) | +0.17 |
| **S4 contact** | **232** | **306** | **+4.69** |
| **S1 target selection** | **490** | **449** | **−5.42** |

Contact improved significantly. Target selection degraded significantly. The two
cancelled out in the total.

![Stage attrition](figures/stage_funnel.png)

**Without a stage-level protocol this would have been recorded as "no effect".**

---

## What was learned, and what was lost

**Contact improved, which is what the fine-tune was for.** The S3→S4 attrition —
the largest single drop in the zero-shot run — halved, from 244 episodes to 132.
The conditional pass rate at that transition rose from 48.7% to 69.9%, and every
stage after S4 rose with it. The hypothesis that rendering differences were a
cause of contact failure is supported.

**Target selection degraded, which it was not.** S1 asks whether the first grasp
attempt goes to the bowl the instruction names. That fell by 41 episodes. The
training data contains no signal that strengthens language grounding, so this is
a capability that should have been preserved and was not.

![Stage significance](figures/stage_significance.png)

---

## The data

Isaac success is 16.8%, so policy rollouts alone cannot supply a training set.
Two sources were combined.

**replay** — the recorded end-effector trajectory of a MuJoCo demonstration is
played back in Isaac and the RTX view is captured fresh. Actions come from the
human demonstration; only the image changes. 494 of 844 replays produced a
grasp.

**rollout** — the policy drove the episode in Isaac and succeeded. Actions are
the policy's own, which is weaker supervision, but the observations are the same
Isaac render and that is the adaptation target. 97 episodes. This is the only
source covering task 6, whose replays all end on an IK failure during approach.

```
591 episodes, 53,294 steps
```

Preprocessing reproduces the inference server exactly, because training inputs
that differ from inference inputs make the training meaningless:

```
640×480 → square crop 480×480 → centre crop √0.35 → 284×284 → 224×224 BILINEAR
```

Full detail, including the gripper-convention trap that would have inverted every
grasp label, is in [`docs/finetune_pipeline.md`](docs/finetune_pipeline.md).

---

## Training

| | |
|---|---|
| Base | `openvla-7b-finetuned-libero-spatial` |
| Method | LoRA rank 32 |
| Trainable | 110,828,288 / 7,652,065,472 (1.45%) |
| Batch | 16 |
| Steps | 8,000 (≈5 epochs) |
| Hardware | RTX PRO 6000 Blackwell 96 GB × 1 |
| Wall time | 3 h 30 m |
| Final action accuracy | 0.857 |

Evaluation uses the same adapter, harness, seed, crop and step budget as the
zero-shot run. **Only the model changes.**

---

## Per-task

![Per-task success](figures/task_three_way.png)

Task 3 rose from 14 to 35. Task 6 — the strongest task before fine-tuning —
fell from 39 to 23; it is the only task trained on rollouts alone. Tasks 1 and 9
went to zero.

The correlation between per-task training data volume and performance change is
weak (r = 0.24). Task 1 had the most data (84 episodes) and dropped; task 3 had
75 and improved most. **Volume alone does not explain the variance.**

![Planar versus support](figures/planar_vs_support.png)

The support tasks are unchanged at near zero. Their failure is not rendering but
asset geometry: the Isaac stove sits 5.2 cm and the cabinet 9.7 cm below their
LIBERO counterparts, which no amount of observation adaptation can correct.

---

## Layout

```
docs/
  finetune_comparison.md   full report: results, per-task, limitations
  finetune_pipeline.md     data collection, preprocessing, action conventions
data/
  zeroshot/summary.json    500-episode zero-shot run
  finetuned/summary.json   500-episode fine-tuned run
scripts/
  make_replay_npz.py            MuJoCo NPZ → replay input
  make_episode_poses.py         initial_state → per-episode object poses
  build_finetune_dataset.py     capture frames + actions → dataset NPZ
  fix_dataset_actions.py        action-convention correction, state field
  rlds_builder/                 TFDS builder for the RLDS dataset
  make_figures.py               regenerates every figure from the summaries
figures/
```

Every figure is generated from the run summaries, not hard-coded:

```bash
python3 scripts/make_figures.py --out figures/
```

---

## Limitations

**Actions are MuJoCo's.** The 494 replay episodes carry demonstration
trajectories that were never optimised for Isaac contact physics. Isaac-native
demonstrations would be better; a 16.8% success rate cannot produce them at
scale.

**The demonstrations never release.** MuJoCo episodes terminate the moment the
placement predicate holds, with the gripper still closed (`gripper_qpos`
0.0018). The training data is thin on "open above the plate".

**One configuration was tested.** LoRA rank 32 at 8,000 steps. Whether a smaller
rank or fewer steps preserves target selection while keeping the contact gain is
an open question.

**Task 4 has 4 training episodes.** Neither replay nor rollout could supply more.

**Fifty episodes per task** is not enough for per-task conclusions; only the
500-episode totals are statistically supported.

---

## Related

| Repository | Contents |
|---|---|
| [Libero-Spatial-MuJoCo-Baseline](https://github.com/bbiyak12e/Libero-Spatial-MuJoCo-Baseline) | Reference run, 422/500 (84.4%) |
| [Libero-Spatial-IsaacSim](https://github.com/bbiyak12e/Libero-Spatial-IsaacSim) | Initial reproduction, 43/500 |
| [Libero-Failure-Analysis-IsaacSim](https://github.com/bbiyak12e/Libero-Failure-Analysis-IsaacSim) | S0–S10 protocol, 48/500 |
| [Libero-Harness-Tuning-IsaacSim](https://github.com/bbiyak12e/Libero-Harness-Tuning-IsaacSim) | Harness termination policy, 88/500 |
| [Libero-Evaluation-and-Finetuning](https://github.com/bbiyak12e/Libero-Evaluation-and-Finetuning) | Stage-evaluation defects, 84/500 |

## License

MIT. LIBERO and OpenVLA are likewise MIT-licensed.
