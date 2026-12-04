"""Keypoint proposal over several MeanShift bandwidths and seeds, from one sim boot. No API call.

    python tools/sweep_keypoints.py --scene_file ./configs/og_scene_file_claw_cups.json \
        --config ./configs/config_widowxai.yaml --out keypoint_sweeps/cups \
        [--bandwidths 0.04,0.035,0.03] [--seeds 0,1,2]

For each (bandwidth, seed) it writes <out>/bw<mm>_s<seed>.png (the image the VLM would see) and
one line of keypoints per object; summary.json has every keypoint with its object and its distance
from that object's surface. Use it to check a new scene before spending a VLM query: every object
the task names should carry keypoints, and none should sit centimetres off its object.

The bandwidth decides how many keypoints survive (it is a distance in metres, independent of the
camera); the camera decides only whether their number tags can be read. See
docs/keypoint_proposal_2026-12-04.md.
"""
import argparse
import collections
import json
import os
import sys

REKEP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REKEP_DIR)
sys.path.insert(0, os.path.join(REKEP_DIR, 'tools'))
os.chdir(REKEP_DIR)

import cv2
import numpy as np
import torch

from environment import ReKepOGEnv
from keypoint_proposal import KeypointProposer
from robots.widowxai import WidowXAI  # noqa: F401  (registers the robot class)
from utils import get_config
from propose_keypoints import describe_keypoints


def main(args):
    cfg = get_config(config_path=args.config)
    seed = cfg['main']['seed']
    kp_cfg = cfg['keypoint_proposer']
    cam_id = cfg['main']['vlm_camera']
    bandwidths = [float(x) for x in args.bandwidths.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]
    os.makedirs(args.out, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    proposer = KeypointProposer(kp_cfg)
    env = ReKepOGEnv(cfg['env'], args.scene_file, verbose=False)
    env.reset()
    obs = env.get_cam_obs()[cam_id]
    mask, ignore = env.get_proposal_mask(obs, kp_cfg)
    labels = obs.get('seg_instance_labels') or {}
    for uid in np.unique(mask):
        print(f"[sweep] segment {int(uid):>4} {labels.get(int(uid), '?'):<24} "
              f"{np.mean(mask == uid) * 100:5.1f}% of image{'  (ignored)' if uid in ignore else ''}",
              flush=True)

    bounds_min, bounds_max = np.array(kp_cfg['bounds_min']), np.array(kp_cfg['bounds_max'])
    summary = []
    for bw in bandwidths:
        for sd in seeds:
            np.random.seed(seed + sd)
            torch.manual_seed(seed + sd)
            proposer.mean_shift.set_params(bandwidth=bw)
            kps, projected = proposer.get_keypoints(obs['rgb'], obs['points'], mask, ignore)
            kps = np.asarray(kps)
            rows = describe_keypoints(env, kps, bounds_min, bounds_max)
            per_obj = dict(collections.Counter(r['object'] for r in rows))
            off = [r['idx'] for r in rows if r['snap_cm'] > 2.0]
            tag = f'bw{int(round(bw * 1000)):03d}_s{sd}'
            cv2.imwrite(os.path.join(args.out, tag + '.png'), np.asarray(projected)[..., ::-1])
            summary.append(dict(bandwidth=bw, seed=sd, n=len(kps), per_object=per_obj,
                                off_surface_over_2cm=off, keypoints=rows))
            print(f"[sweep] {tag}  n={len(kps):>2}  off>2cm={off}  {per_obj}", flush=True)

    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(scene_file=args.scene_file, config=args.config,
                       camera={k: cfg['env']['camera'][cam_id][k]
                               for k in ('position', 'orientation', 'resolution')},
                       runs=summary), f, indent=1)
    print(f"[sweep] wrote {args.out}", flush=True)
    # og.shutdown() can hang on Windows; everything is on disk (see propose_keypoints.py)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--scene_file', default='./configs/og_scene_file_claw_cups.json')
    parser.add_argument('--config', default='./configs/config_widowxai.yaml')
    parser.add_argument('--out', default='keypoint_sweeps/latest')
    parser.add_argument('--bandwidths', default='0.04,0.035,0.03')
    parser.add_argument('--seeds', default='0,1,2', help='offsets added to main.seed')
    main(parser.parse_args())
