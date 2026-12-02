"""Load a claw-machine scene, report where every task object settled, and save both camera views.

    python tools/check_claw_scene.py --scene_file ./configs/og_scene_file_claw_basic.json

Uses ReKepOGEnv exactly as main.py does (load -> settle -> reset, which also moves the arm aside),
then for each object in the scene spec prints its resting position, AABB, horizontal distance from
the arm base, and whether it drifted during 60 extra physics steps. cam_0 (the one the VLM sees) and
cam_1 (the video camera) are saved as PNGs next to each other under --out.

Checks it answers: did anything fall off the table or tip into the box, is everything inside the
workspace bounds and within the arm's reach, and does the VLM camera actually see every object.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, ".")

STRUCTURE = ("ceilings", "floors", "walls")


def main():
    import omnigibson as og

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="./configs/config_widowxai.yaml")
    p.add_argument("--scene_file", required=True)
    p.add_argument("--out", default="./scene_checks")
    p.add_argument("--max_reach", type=float, default=0.48,
                   help="flag objects farther than this (m, horizontal) from the arm base")
    args = p.parse_args()

    from PIL import Image

    from environment import ReKepOGEnv
    from robots.widowxai import WidowXAI  # noqa: F401  -- registers the robot class
    from utils import get_config

    cfg = get_config(config_path=args.config)
    env = ReKepOGEnv(cfg["env"], args.scene_file, verbose=False)
    env.reset()

    def to_np(x):
        return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

    base = to_np(env.robot.get_position_orientation()[0])
    bmin = np.array(cfg["main"]["bounds_min"])
    bmax = np.array(cfg["main"]["bounds_max"])
    table = env.og_env.scene.object_registry("name", "table_1")
    table_top = to_np(table.aabb[1])[2]
    print(f"\nrobot base {np.round(base, 3).tolist()}  table top z={table_top:.4f}  "
          f"bounds {bmin.tolist()} .. {bmax.tolist()}")

    objs = [o for o in env.og_env.scene.objects
            if o.name not in ("table_1",) and not o.name.startswith(STRUCTURE)
            and o is not env.robot]

    def snapshot():
        return {o.name: to_np(o.get_position_orientation()[0]) for o in objs}

    before = snapshot()
    for _ in range(60):
        og.sim.step()
    after = snapshot()

    print(f"\n{'object':14s} {'category':12s} {'pos (x, y, z)':26s} {'size (cm)':16s} "
          f"{'reach':>6s} {'drift':>7s} {'mass kg':>8s}  notes")
    problems = 0
    for o in objs:
        lo, hi = to_np(o.aabb[0]), to_np(o.aabb[1])
        pos = after[o.name]
        reach = float(np.linalg.norm(pos[:2] - base[:2]))
        drift = float(np.linalg.norm(after[o.name] - before[o.name]))
        notes = []
        if lo[2] < table_top - 0.02:
            notes.append("BELOW TABLE TOP (fell off?)")
        if np.any(lo[:2] < bmin[:2]) or np.any(hi[:2] > bmax[:2]):
            notes.append("outside workspace bounds")
        if reach > args.max_reach:
            notes.append(f"farther than {args.max_reach} m")
        if drift > 0.005:
            notes.append("still moving")
        problems += bool(notes)
        size = "x".join(f"{d * 100:.1f}" for d in hi - lo)
        print(f"{o.name:14s} {o.category:12s} {str(np.round(pos, 3).tolist()):26s} {size:16s} "
              f"{reach:6.3f} {drift:7.4f} {float(o.mass):8.3f}  {'; '.join(notes) or 'ok'}")

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.scene_file))[0]
    obs = env.get_cam_obs()
    tiles = [Image.fromarray(np.asarray(obs[c]["rgb"], dtype=np.uint8)) for c in sorted(obs)]
    sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    path = os.path.join(args.out, f"{stem}_cams.png")
    sheet.save(path)
    print(f"\ncameras {sorted(obs)} (left to right) -> {path}")
    print(f"{problems} object(s) with problems")

    og.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
