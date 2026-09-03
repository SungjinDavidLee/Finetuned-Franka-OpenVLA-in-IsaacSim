"""RLDS dataset of Isaac Sim observations paired with LIBERO-Spatial actions.

The schema mirrors `libero_spatial_no_noops`, which the OpenVLA repo already
registers, so the existing `libero_dataset_transform` can be reused unchanged:
same robot, same 7-D end-effector action, same 224x224 input.

Two differences from the original LIBERO datasets:

  wrist_image   Not produced. The Isaac capture has one agentview camera, and
                the OXE config declares `"wrist": None` for this dataset, which
                makes the loader substitute a padding image. OpenVLA conditions
                on a single view regardless.

  state         Written as zeros. The config declares `state_obs_keys` and the
                transform slices `observation["state"]`, so the field has to be
                present and at least 8 wide, but the training loader sets
                `load_proprio=False` and never reads it.

Episodes come from two collection modes, recorded in the `source` field:

  replay        A recorded LIBERO trajectory played back through Isaac. Actions
                are the human demonstration's.
  rollout       The policy drove the episode and succeeded. Actions are the
                policy's own. This is the only source covering task 6, whose
                replays all end on an IK failure during the approach.

Build with:
    cd <this directory>
    tfds build
"""

import glob
import os
from typing import Any, Iterator

import numpy as np
import tensorflow_datasets as tfds

DATASET_ROOT = os.environ.get(
    "ISAAC_LIBERO_NPZ_ROOT",
    "/home/user/LIBERO/experiments/finetune_dataset",
)

IMAGE_SIZE = 224
ACTION_DIM = 7
STATE_DIM = 8


class IsaacLiberoSpatial(tfds.core.GeneratorBasedBuilder):
    """Isaac Sim renders of LIBERO-Spatial, for closing the sim-to-sim gap."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": "591 episodes, 53294 steps: 494 replayed demonstrations plus "
                 "97 successful policy rollouts covering task 6.",
    }

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(
                            shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
                            dtype=np.uint8,
                            encoding_format="png",
                            doc="Isaac RTX agentview, preprocessed exactly as "
                                "the policy server does at inference: square "
                                "crop, centre crop to sqrt(0.35) per side, "
                                "resize to 224 with BILINEAR.",
                        ),
                        "state": tfds.features.Tensor(
                            shape=(STATE_DIM,),
                            dtype=np.float32,
                            doc="Zeros. Declared for schema compatibility; the "
                                "training loader runs with load_proprio=False.",
                        ),
                    }),
                    "action": tfds.features.Tensor(
                        shape=(ACTION_DIM,),
                        dtype=np.float32,
                        doc="Normalised end-effector delta [dx, dy, dz, "
                            "droll, dpitch, dyaw, gripper]. The gripper "
                            "channel uses LIBERO's -1 = open, +1 = close, "
                            "which libero_dataset_transform converts to the "
                            "0 = close, 1 = open form OpenVLA emits.",
                    ),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(),
                    "task_id": tfds.features.Scalar(dtype=np.int32),
                    "source": tfds.features.Text(
                        doc="replay or rollout; see the module docstring.",
                    ),
                }),
            })
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        paths = sorted(glob.glob(f"{DATASET_ROOT}/task_*/*.npz"))
        if not paths:
            raise FileNotFoundError(f"no npz under {DATASET_ROOT}")
        return {"train": self._generate_examples(paths)}

    def _generate_examples(self, paths: list[str]) -> Iterator[tuple[str, Any]]:
        for path in paths:
            try:
                with np.load(path, allow_pickle=True) as data:
                    images = np.asarray(data["image"], dtype=np.uint8)
                    actions = np.asarray(data["action"], dtype=np.float32)
                    state = np.asarray(data["state"], dtype=np.float32)
                    instruction = str(data["instruction"])
                    task_id = int(np.asarray(data["task_id"]).reshape(-1)[0])
                    source = str(data["source"]) if "source" in data.files else ""
            except Exception as exc:
                print(f"skip {path}: {exc!r}")
                continue

            n = min(len(images), len(actions), len(state))
            if n < 2:
                continue

            steps = []
            for i in range(n):
                steps.append({
                    "observation": {
                        "image": images[i],
                        "state": state[i],
                    },
                    "action": actions[i],
                    "discount": np.float32(1.0),
                    # Every episode kept here ended in a successful grasp or a
                    # completed placement, so the final step carries the reward.
                    "reward": np.float32(1.0 if i == n - 1 else 0.0),
                    "is_first": bool(i == 0),
                    "is_last": bool(i == n - 1),
                    "is_terminal": bool(i == n - 1),
                    "language_instruction": instruction,
                })

            key = os.path.relpath(path, DATASET_ROOT)
            yield key, {
                "steps": steps,
                "episode_metadata": {
                    "file_path": path,
                    "task_id": np.int32(task_id),
                    "source": source,
                },
            }
