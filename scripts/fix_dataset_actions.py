"""Rewrite the fine-tuning NPZ files for the OpenVLA RLDS pipeline.

Two changes, both in place. Images are untouched, so no video is decoded again.

Gripper convention
------------------
OpenVLA emits 0 = close, 1 = open, and the bridge server reports exactly that
(`openvla_libero_0_close_1_open`). The dataset currently stores that stream
verbatim, taken from action_raw.

But `libero_dataset_transform` in the OpenVLA repo assumes the *pre-conversion*
LIBERO form and applies:

    clip(x, 0, 1) -> 1 - x

Feeding the already-converted stream through it flips the label:

    action_raw 0.996 (open)  -> clip 1 -> invert 0 -> label says close
    action_raw 0.000 (close) -> clip 0 -> invert 1 -> label says open

So the model would learn to open when it should grip. What the transform wants
is action_env, whose -1/+1 form was verified against gripper_qpos on a task-0
episode: -1 held the fingers at 0.039 m (open) and +1 drove them to 0.0005 m
(closed).

    action_env -1 (open)  -> clip 0 -> invert 1 -> label open
    action_env +1 (close) -> clip 1 -> invert 0 -> label close

Rollout episodes have no action_env; their logs record the policy's raw output,
which converts with `1 - 2 * raw`: 0 (close) -> +1, 0.996 (open) -> -0.992.

State field
-----------
The RLDS config declares `state_obs_keys: ["EEF_state", None, "gripper_state"]`
and the transform slices `observation["state"]`, so the field has to exist. It
is written as zeros because the training loader sets `load_proprio=False`:
OpenVLA conditions on the image and the instruction only, so the values are
never read. Eight columns matches the slicing (first six EEF, last two gripper).
"""

import argparse
import glob
import os

import numpy as np

STATE_DIM = 8


def env_action_for_replay(episode_name: str, task: str, replay_src: str):
    """Read action_env from the source NPZ the replay episode came from."""
    stem = episode_name[len("replay_"):]
    path = f"{replay_src}/{task}/{stem}.npz"
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=True) as data:
        if "action_env" not in data.files:
            return None
        return np.asarray(data["action_env"], dtype=np.float32)


def env_gripper_from_raw(raw_gripper: np.ndarray) -> np.ndarray:
    """Map the policy's 0=close/1=open channel onto action_env's -1/+1."""
    return (1.0 - 2.0 * raw_gripper).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="/home/user/LIBERO/experiments/finetune_dataset",
    )
    parser.add_argument(
        "--replay-src",
        default="/home/user/LIBERO/experiments/replay_src",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = sorted(glob.glob(f"{args.dataset_root}/task_*/*.npz"))
    print(f"found {len(files)} episodes")
    if not files:
        return

    done = skipped = failed = 0
    already = 0

    for i, path in enumerate(files):
        try:
            with np.load(path, allow_pickle=True) as data:
                fields = {k: data[k] for k in data.files}

            action = np.asarray(fields["action"], dtype=np.float32)
            gripper = action[:, 6]

            # A file that already carries the -1/+1 convention has negative
            # values in the gripper column; the 0/1 form never does.
            if float(gripper.min()) < -0.5:
                already += 1
                if "state" in fields:
                    skipped += 1
                    continue

            name = os.path.splitext(os.path.basename(path))[0]
            task = os.path.basename(os.path.dirname(path))

            if name.startswith("replay_"):
                env = env_action_for_replay(name, task, args.replay_src)
                if env is None:
                    print(f"  no source action_env: {task}/{name}")
                    failed += 1
                    continue
                n = min(action.shape[0], env.shape[0])
                if n != action.shape[0]:
                    print(f"  length mismatch {task}/{name}: "
                          f"{action.shape[0]} vs {env.shape[0]}, trimming")
                new_action = np.array(action[:n], dtype=np.float32)
                new_action[:, 6] = env[:n, 6]
                fields["image"] = np.asarray(fields["image"])[:n]
            else:
                new_action = np.array(action, dtype=np.float32)
                new_action[:, 6] = env_gripper_from_raw(gripper)
                n = new_action.shape[0]

            fields["action"] = new_action
            fields["state"] = np.zeros((n, STATE_DIM), dtype=np.float32)

            if args.dry_run:
                print(f"  would write {task}/{name}: "
                      f"gripper {sorted(set(np.round(new_action[:, 6], 3).tolist()))}")
            else:
                np.savez_compressed(path, **fields)
            done += 1
        except Exception as exc:
            print(f"  FAIL {path}: {exc!r}")
            failed += 1

        if (i + 1) % 200 == 0:
            print(f"  ... {i + 1}/{len(files)}")

    print()
    print(f"rewritten {done}   already converted {already}   "
          f"skipped {skipped}   failed {failed}")

    if args.dry_run:
        return

    print()
    print("verification")
    for kind in ("replay", "rollout"):
        sample = sorted(glob.glob(f"{args.dataset_root}/task_*/{kind}_*.npz"))[:2]
        for path in sample:
            with np.load(path, allow_pickle=True) as data:
                gripper = sorted(set(np.round(data["action"][:, 6], 3).tolist()))
                print(f"  {kind:8} {os.path.basename(os.path.dirname(path))}  "
                      f"gripper {gripper}  state {data['state'].shape}")


if __name__ == "__main__":
    main()
