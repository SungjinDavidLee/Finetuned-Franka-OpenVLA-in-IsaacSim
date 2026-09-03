"""Prepare NPZ files for --action-replay.

The runner looks for a 'libero_actions' field, which the benchmark NPZ does
not carry under that name. action_env already uses the -1/+1 gripper
convention the runner expects; action_raw holds the 0/1 form and would be
sign-flipped a second time, which starts the episode with a closed gripper.

Two collection runs share the same task/episode numbering, so the source
subtree is folded into the filename to keep them distinct.

Only the fields replay needs are written. The MuJoCo rgb stream is 11 MB per
episode and is unused during replay.
"""
import glob
import os

import numpy as np

SRC_ROOT = ("/home/user/LIBERO/experiments/back/libero_spatial_benchmark123/"
            "openvla-7b-finetuned-libero-spatial/seed_7")
DST_ROOT = "/home/user/LIBERO/experiments/replay_src"

KEEP = ("eef_pos", "eef_quat", "eef_axisangle", "gripper_qpos",
        "action_raw", "action_env", "initial_state",
        "success", "task_id", "episode_idx", "instruction")

files = sorted(glob.glob(f"{SRC_ROOT}/**/trajectories/*.npz", recursive=True))
print(f"found {len(files)} npz")

written = skipped = failed = 0
seen = set()

for i, src in enumerate(files):
    try:
        d = np.load(src, allow_pickle=True)
        if not bool(d["success"][0]):
            skipped += 1
            continue
        task = int(d["task_id"][0])
        ep = int(d["episode_idx"][0])
        rel = os.path.relpath(src, SRC_ROOT)
        group = rel.split("/task_")[0].replace("/", "_") or "root"
        out = {k: d[k] for k in KEEP if k in d.files}
        out["libero_actions"] = d["action_env"]
        dst_dir = f"{DST_ROOT}/task_{task:02d}"
        os.makedirs(dst_dir, exist_ok=True)
        path = f"{dst_dir}/{group}_episode_{ep:03d}.npz"
        if path in seen:
            print("  DUP", path)
        seen.add(path)
        np.savez_compressed(path, **out)
        written += 1
    except Exception as exc:
        print(f"  FAIL {src}: {exc!r}")
        failed += 1
    if (i + 1) % 200 == 0:
        print(f"  ... {i+1}/{len(files)}  written={written}")

print()
print(f"written {written}  skipped {skipped}  failed {failed}")
