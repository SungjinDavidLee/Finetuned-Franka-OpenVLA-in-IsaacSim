"""Build the OpenVLA fine-tuning dataset from Isaac observations.

Two sources are merged because neither covers every task on its own.

  replay   The recorded LIBERO trajectory is played back through Isaac and the
           RTX view is captured. Actions come from the human demonstration.
           Task 6 yields nothing here: all 88 episodes end on an IK failure
           around the approach, and replay propagates that failure by design.

  rollout  The policy drove the episode itself and succeeded. Actions are the
           policy's own, which is weaker supervision, but the observations are
           the same Isaac render and that is what the fine-tune has to adapt
           to. This is the only source that covers task 6.

Both give 640x480 frames, so the server's preprocessing is reproduced here to
keep training inputs identical to inference inputs:

    square crop 640x480 -> 480x480
    centre crop by sqrt(0.35) per side -> 284x284
    resize to 224x224, BILINEAR

Actions are stored in the LIBERO convention (gripper 0 = close, 1 = open),
matching what the policy emits at inference. The replay NPZ's action_env uses
a different sign convention and is not used here.

A capture holds one more frame than there are actions: frame[i] is the
observation the action at index i was taken from, and the final frame is the
terminal state. The trailing frame is dropped.
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image

SQUARE_CROP = True
CROP_AREA = 0.35
OUTPUT_SIZE = 224

STEP_ACTION_RE = re.compile(
    r"\[step (\d+)\] raw=\[([-0-9.eE, ]+)\]"
)


def preprocess(frame: Image.Image) -> np.ndarray:
    """Reproduce openvla_server.preprocess_openvla_image."""
    image = frame.convert("RGB")

    if SQUARE_CROP:
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))

    # The server crops each side by sqrt(area) so that the requested fraction
    # of the *area* is kept.
    side_fraction = math.sqrt(CROP_AREA)
    width, height = image.size
    crop_w = max(1, min(width, int(round(width * side_fraction))))
    crop_h = max(1, min(height, int(round(height * side_fraction))))
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    image = image.crop((left, top, left + crop_w, top + crop_h))

    image = image.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def extract_frames(video_path: str) -> list[np.ndarray]:
    """Decode a capture video and preprocess every frame."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", video_path,
             "-vsync", "0", f"{tmp}/f_%05d.png"],
            capture_output=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()[:200]}")
        paths = sorted(glob.glob(f"{tmp}/f_*.png"))
        return [preprocess(Image.open(p)) for p in paths]


def parse_rollout_actions(log_path: str) -> np.ndarray:
    """Read the policy's 7-D outputs from a benchmark episode log.

    The runner logs each applied action as `[step NNNN] raw=[...]`. Candidate
    lines for the same step are also logged during close handling, so the last
    entry seen for a step is the one that was applied.
    """
    by_step: dict[int, list[float]] = {}
    with open(log_path, errors="ignore") as handle:
        for line in handle:
            if "] raw=[" not in line or "candidate" in line:
                continue
            match = STEP_ACTION_RE.search(line)
            if match:
                step = int(match.group(1))
                values = [float(v) for v in match.group(2).split(",")]
                if len(values) == 7:
                    by_step[step] = values
    if not by_step:
        return np.zeros((0, 7), dtype=np.float32)
    steps = sorted(by_step)
    return np.asarray([by_step[s] for s in steps], dtype=np.float32)


def write_episode(out_dir, name, images, actions, instruction, task_id, source):
    n = min(len(images), len(actions))
    if n < 5:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        f"{out_dir}/{name}.npz",
        image=np.asarray(images[:n], dtype=np.uint8),
        action=np.asarray(actions[:n], dtype=np.float32),
        instruction=str(instruction),
        task_id=np.asarray([task_id], dtype=np.int32),
        source=str(source),
    )
    return n


def build_replay(args, summary):
    """Episodes whose replay produced a real grasp."""
    written = steps = 0
    for row in summary:
        if "object_between_fingers" not in row["grasp"]:
            continue
        task, name = row["task"], row["episode"]
        video = f"{args.replay_root}/{task}/{name}/raw_rgb.mp4"
        npz = f"{args.replay_src}/{task}/{name}.npz"
        if not (os.path.exists(video) and os.path.exists(npz)):
            continue
        try:
            data = np.load(npz, allow_pickle=True)
            images = extract_frames(video)
            # action_raw is the LIBERO-convention stream the policy emits.
            actions = np.asarray(data["action_raw"], dtype=np.float32)
            n = write_episode(
                f"{args.output_root}/{task}", f"replay_{name}",
                images, actions, str(data["instruction"]),
                int(data["task_id"][0]), "replay",
            )
            if n:
                written += 1
                steps += n
        except Exception as exc:
            print(f"  FAIL replay {task}/{name}: {exc!r}")
    return written, steps


def build_rollout(args):
    """Episodes the policy completed on its own."""
    written = steps = 0
    pattern = f"{args.rollout_root}/task_*/success/*/"
    for episode_dir in sorted(glob.glob(pattern)):
        episode_dir = episode_dir.rstrip("/")
        name = os.path.basename(episode_dir)
        task = os.path.basename(os.path.dirname(os.path.dirname(episode_dir)))
        video = f"{episode_dir}/raw_rgb.mp4"
        log = f"{episode_dir}/episode.log"
        result = f"{episode_dir}/episode_result.json"
        if not (os.path.exists(video) and os.path.exists(log)):
            continue
        try:
            actions = parse_rollout_actions(log)
            if actions.shape[0] < 5:
                continue
            images = extract_frames(video)
            instruction = ""
            task_id = int(task.split("_")[1])
            if os.path.exists(result):
                meta = json.load(open(result))
                instruction = meta.get("instruction", "")
                task_id = int(meta.get("task_id", task_id))
            n = write_episode(
                f"{args.output_root}/{task}", f"rollout_{name}",
                images, actions, instruction, task_id, "rollout",
            )
            if n:
                written += 1
                steps += n
        except Exception as exc:
            print(f"  FAIL rollout {task}/{name}: {exc!r}")
    return written, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root",
                        default="/home/user/LIBERO/experiments/replay_all")
    parser.add_argument("--replay-src",
                        default="/home/user/LIBERO/experiments/replay_src")
    parser.add_argument("--summary",
                        default="/home/user/LIBERO/experiments/replay_all_summary.tsv")
    parser.add_argument("--rollout-root",
                        default="/home/user/LIBERO/experiments/v13_s5fix_50ep")
    parser.add_argument("--output-root",
                        default="/home/user/LIBERO/experiments/finetune_dataset")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--skip-rollout", action="store_true")
    args = parser.parse_args()

    summary = []
    if os.path.exists(args.summary):
        with open(args.summary) as handle:
            header = handle.readline().rstrip("\n").split("\t")
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == len(header):
                    summary.append(dict(zip(header, parts)))
    print(f"summary rows: {len(summary)}")

    total_ep = total_steps = 0

    if not args.skip_replay:
        print("\n[replay]")
        n, s = build_replay(args, summary)
        print(f"  {n} episodes, {s} steps")
        total_ep += n
        total_steps += s

    if not args.skip_rollout:
        print("\n[rollout]")
        n, s = build_rollout(args)
        print(f"  {n} episodes, {s} steps")
        total_ep += n
        total_steps += s

    print()
    print(f"total {total_ep} episodes, {total_steps} steps")
    print()
    for task in range(10):
        files = glob.glob(f"{args.output_root}/task_{task:02d}/*.npz")
        replay_n = len([f for f in files if "/replay_" in f])
        rollout_n = len(files) - replay_n
        print(f"  task_{task:02d}: {len(files):3d}  "
              f"(replay {replay_n}, rollout {rollout_n})")


if __name__ == "__main__":
    main()
