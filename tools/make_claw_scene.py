"""Write OmniGibson scene files for the claw-machine task from configs/claw_scenes.yaml.

    python tools/make_claw_scene.py [--scene NAME] [--spec configs/claw_scenes.yaml]

Starts from configs/og_scene_file_pen_widowxai.json (room, real-size table, a robot placement that
already works), removes pen_1 and pencil_holder_1, and adds the objects listed in the spec. Spawn
height is the table top plus half the model's bbox height (from the dataset's metadata.json) plus a
small clearance; the object then settles under physics when the scene loads. No simulator needed.
"""
import argparse
import copy
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_SCENE = os.path.join(ROOT, "configs", "og_scene_file_pen_widowxai.json")
REMOVE = ("pen_1", "pencil_holder_1")


def dataset_objects_dir():
    import omnigibson.macros as macros  # only for the dataset path; does not start Isaac Sim
    return os.path.join(macros.gm.DATA_PATH, "behavior-1k-assets", "objects")


def bbox_size(objects_dir, category, model):
    path = os.path.join(objects_dir, category, model, "misc", "metadata.json")
    with open(path) as f:
        return json.load(f)["bbox_size"]


def build(base, spec, scene, objects_dir):
    out = copy.deepcopy(base)
    init_info = out["objects_info"]["init_info"]
    registry = out["state"]["registry"]["object_registry"]
    for name in REMOVE:
        init_info.pop(name, None)
        registry.pop(name, None)
    # read by environment.py (ReKepOGEnv) and applied before the first render
    overrides = out["appearance_overrides"] = {}

    for obj in scene["objects"]:
        name = obj["name"]
        if name in init_info:
            raise ValueError(f"duplicate object name {name!r}")
        scale = [float(s) for s in obj.get("scale", [1.0, 1.0, 1.0])]
        size = [d * s for d, s in zip(bbox_size(objects_dir, obj["category"], obj["model"]), scale)]
        z = spec["table_top_z"] + size[2] / 2 + spec["drop_clearance"]
        init_info[name] = {
            "class_module": "omnigibson.objects.dataset_object",
            "class_name": "DatasetObject",
            "args": {
                "name": name,
                "prim_path": f"/World/{name}",
                "category": obj["category"],
                "model": obj["model"],
                "scale": scale,
            },
        }
        registry[name] = {
            "root_link": {
                "pos": [float(obj["xy"][0]), float(obj["xy"][1]), float(z)],
                "ori": obj.get("ori", [0.0, 0.0, 0.0, 1.0]),
                "lin_vel": [0.0, 0.0, 0.0],
                "ang_vel": [0.0, 0.0, 0.0],
            },
            "joints": {},
            "non_kin": {},
        }
        if "tint" in obj or "texture" in obj:
            # the tint multiplies the texture colour: a white model takes the tint as its colour.
            # texture: white swaps the model's own texture for a plain white one first, so a
            # coloured model (e.g. a red mug) can be recoloured too.
            overrides[name] = {"diffuse_tint": [float(c) for c in obj.get("tint", [1, 1, 1])],
                               "matte": bool(obj.get("matte", False))}
            if obj.get("texture") == "white":
                overrides[name]["diffuse_texture"] = "assets/white.png"
        print(f"  {name:14s} {obj['category']}/{obj['model']}  xy={obj['xy']}  "
              f"bbox={[round(s * 100, 1) for s in size]} cm  spawn z={z:.3f}"
              f"{'  tint=' + str(obj['tint']) if 'tint' in obj else ''}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default=os.path.join(ROOT, "configs", "claw_scenes.yaml"))
    p.add_argument("--scene", default=None, help="build only this scene (default: all)")
    args = p.parse_args()

    with open(args.spec, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    with open(BASE_SCENE) as f:
        base = json.load(f)
    objects_dir = dataset_objects_dir()

    names = [args.scene] if args.scene else list(spec["scenes"])
    for name in names:
        print(f"scene {name}:")
        out = build(base, spec, spec["scenes"][name], objects_dir)
        path = os.path.join(ROOT, "configs", f"og_scene_file_claw_{name}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=4)
        print(f"  -> {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
