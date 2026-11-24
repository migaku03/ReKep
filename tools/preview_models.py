"""Line up BEHAVIOR-1K models on the table and photograph them from the side, labelled.

    python tools/preview_models.py --out scene_checks/mugs.png mug/kewbyf mug/lgxhsc ...
    python tools/preview_models.py --out scene_checks/glass.png water_glass/igyuko@1,1,0.7

The scene cameras (cam_0 straight down, cam_1 far away) cannot show a cup's profile, which is what
picking a model by shape needs. This puts up to ~8 models in a row across the table (x = -0.25),
adds a camera at table height on the far side looking back at them, and writes one labelled image.
`@sx,sy,sz` after a model scales it (e.g. a shorter glass). The robot is left where it loads.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "./tools")

ROW_X = -0.25
TARGET = np.array([ROW_X, 0.0, 0.76])
CAM_POS = np.array([-0.80, 0.0, 0.92])
WIDTH, HEIGHT, FOCAL, APERTURE = 1280, 520, 11.0, 20.955


def look_at_quat(pos, target):
    """xyzw quaternion for a USD camera (looks down its -z, +y up) at pos looking at target."""
    from scipy.spatial.transform import Rotation
    f = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return Rotation.from_matrix(np.stack([right, up, -f], axis=1)).as_quat(), (right, up, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="category/model[@sx,sy,sz]")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="./configs/config_widowxai.yaml")
    p.add_argument("--spacing", type=float, default=0.13)
    p.add_argument("--distance", type=float, default=0.55,
                   help="camera distance (m, horizontal) from the row; smaller = closer-up")
    args = p.parse_args()

    global CAM_POS
    CAM_POS = np.array([ROW_X - args.distance, 0.0, 0.76 + 0.29 * args.distance])

    import make_claw_scene as mcs
    from scipy.spatial.transform import Rotation

    objects = []
    n = len(args.models)
    for i, spec in enumerate(args.models):
        spec, _, tint_part = spec.partition("=")      # =r,g,b or =white:r,g,b: recolour
        spec, _, yaw_part = spec.partition("~")       # ~deg: yaw about the vertical
        name_part, _, scale_part = spec.partition("@")  # @sx,sy,sz: scale
        cat, model = name_part.split("/")
        y = (i - (n - 1) / 2) * args.spacing
        o = {"name": f"m{i}_{cat}_{model}", "category": cat, "model": model, "xy": [ROW_X, y]}
        if scale_part:
            o["scale"] = [float(s) for s in scale_part.split(",")]
        if yaw_part:
            o["yaw"] = float(yaw_part)
            o["ori"] = Rotation.from_euler("z", o["yaw"], degrees=True).as_quat().tolist()
        if tint_part:
            if tint_part.startswith("white:"):
                o["texture"] = "white"
                tint_part = tint_part[len("white:"):]
            o["tint"] = [float(c) for c in tint_part.split(",")]
        objects.append(o)
    with open(mcs.BASE_SCENE) as f:
        base = json.load(f)
    scene = mcs.build(base, {"table_top_z": 0.705, "drop_clearance": 0.01},
                      {"objects": objects}, mcs.dataset_objects_dir())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    scene_path = os.path.splitext(args.out)[0] + "_scene.json"
    with open(scene_path, "w") as f:
        json.dump(scene, f)

    import omnigibson as og
    from PIL import Image, ImageDraw

    from environment import ReKepOGEnv
    from og_utils import insert_camera
    from robots.widowxai import WidowXAI  # noqa: F401
    from utils import get_config

    cfg = get_config(config_path=args.config)
    env = ReKepOGEnv(cfg["env"], scene_path, verbose=False)
    cam = insert_camera("preview_cam", env.og_env, width=WIDTH, height=HEIGHT)
    quat, (right, up, fwd) = look_at_quat(CAM_POS, TARGET)
    cam.set_position_orientation(CAM_POS, quat)
    cam.focal_length = FOCAL
    cam.horizontal_aperture = APERTURE
    # A freshly inserted sensor sometimes returns all-black frames for a while (4 of 7 runs in a
    # row did with a fixed 30 renders), so keep rendering until the image has content.
    for attempt in range(20):
        for _ in range(30):
            og.sim.render()
        rgb = cam.get_obs()[0]["rgb"]
        rgb = np.asarray(rgb.cpu() if hasattr(rgb, "cpu") else rgb)[:, :, :3].astype(np.uint8)
        if rgb.mean() > 5:
            break
    else:
        print("WARNING: camera still black after 600 renders")

    # label each object under its own projected position
    img = Image.new("RGB", (WIDTH, HEIGHT + 48), "white")
    img.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(img)
    fx = WIDTH * FOCAL / APERTURE
    for o in objects:
        obj = env.og_env.scene.object_registry("name", o["name"])
        pos = obj.get_position_orientation()[0]
        pos = np.asarray(pos.cpu() if hasattr(pos, "cpu") else pos, dtype=float)
        lo, hi = [np.asarray(v.cpu() if hasattr(v, "cpu") else v, dtype=float) for v in obj.aabb]
        d = pos - CAM_POS
        u = WIDTH / 2 + fx * np.dot(d, right) / np.dot(d, fwd)
        label = f"{o['category']}/{o['model']}"
        dims = "x".join(f"{v * 100:.0f}" for v in hi - lo) + "cm"
        draw.text((u - 45, HEIGHT + 4), label[:22], fill="black")
        extra = (" scaled" if "scale" in o else "") + (f" yaw{o['yaw']:.0f}" if "yaw" in o else "")
        draw.text((u - 45, HEIGHT + 20), dims + extra, fill="black")
    img.save(args.out)
    print(f"-> {args.out}")
    og.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
