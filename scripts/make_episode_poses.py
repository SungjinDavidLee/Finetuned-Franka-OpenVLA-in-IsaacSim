import glob, json, os
import numpy as np

TEMPLATE = ("/home/user/isaacsim/IsaacSimplerEnv/openvla_isaac_bridge/"
            "libero_spatial_task_poses.json")
SRC = "/home/user/LIBERO/experiments/replay_src"
DST = "/home/user/LIBERO/experiments/replay_poses"

SLOTS = (
    ("akita_black_bowl_1_main", 10),
    ("akita_black_bowl_2_main", 17),
    ("cookies_1_main", 24),
    ("glazed_rim_porcelain_ramekin_1_main", 31),
    ("plate_1_main", 38),
)


def quat_to_matrix(w, x, y, z):
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def build(template, task_id, state):
    key = str(task_id)
    entry = json.loads(json.dumps(template["tasks"][key]))
    for name, start in SLOTS:
        block = [float(v) for v in state[start:start + 7]]
        pose = entry["poses"][name]
        pose["position_xyz"] = block[0:3]
        pose["orientation_wxyz"] = block[3:7]
        if "rotation_matrix" in pose:
            pose["rotation_matrix"] = quat_to_matrix(*block[3:7])
    return {
        "benchmark": template.get("benchmark", "libero_spatial"),
        "coordinate_convention": template.get("coordinate_convention", ""),
        "init_state_id": "per_episode",
        "tasks": {key: entry},
    }


def main():
    template = json.load(open(TEMPLATE))
    files = sorted(glob.glob(SRC + "/task_*/*.npz"))
    print("found", len(files), "npz")
    written = failed = 0
    for i, path in enumerate(files):
        try:
            data = np.load(path, allow_pickle=True)
            task_id = int(data["task_id"][0])
            state = np.asarray(data["initial_state"], dtype=float)
            out = build(template, task_id, state)
            name = os.path.splitext(os.path.basename(path))[0]
            out_dir = "%s/task_%02d" % (DST, task_id)
            os.makedirs(out_dir, exist_ok=True)
            json.dump(out, open("%s/%s.json" % (out_dir, name), "w"), indent=2)
            written += 1
        except Exception as exc:
            print("  FAIL", path, repr(exc))
            failed += 1
        if (i + 1) % 200 == 0:
            print("  ...", i + 1, "/", len(files), " written =", written)
    on_disk = len(glob.glob(DST + "/task_*/*.json"))
    print()
    print("written", written, " failed", failed, " on disk", on_disk)

    probe = sorted(glob.glob(SRC + "/task_00/*.npz"))
    if probe:
        data = np.load(probe[0], allow_pickle=True)
        gen = build(template, 0, np.asarray(data["initial_state"], dtype=float))
        ship = template["tasks"]["0"]["poses"]
        print()
        print("cross-check vs template, task 0,", os.path.basename(probe[0]))
        for name, _ in SLOTS:
            a = gen["tasks"]["0"]["poses"][name]["position_xyz"]
            b = ship[name]["position_xyz"]
            d = max(abs(x - y) for x, y in zip(a, b))
            print("  %-38s %s" % (name, "match" if d < 1e-4 else "differs %.5f" % d))


main()
