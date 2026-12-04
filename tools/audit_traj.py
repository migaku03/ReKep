"""Per-run audit of a ReKep trajectory CSV (REKEP_TRAJ_LOG): violent motion, pressing, and contacts,
even in runs that ended in SUCCESS. Criteria fixed 2026-12-04 before the final Z runs
(docs/experiments_2026-12-04.md). Usage: python tools/audit_traj.py traj.csv [...]"""
import sys
import numpy as np

EFF_LIM = None  # filled from data: report max |effort| per joint, and steps within 3% of it


def load(path):
    with open(path) as f:
        hdr = f.readline().strip().split(',')
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    return {h: a[:, i] for i, h in enumerate(hdr)}


def segs(mask):
    """runs of True as (start, end) index pairs"""
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


for path in sys.argv[1:]:
    d = load(path)
    step = d['step'].astype(int)
    q = np.stack([d[f'q{i}'] for i in range(6)], 1)
    qc = np.stack([d[f'qcmd{i}'] for i in range(6)], 1)
    eff = np.stack([d[f'eff{i}'] for i in range(6)], 1)
    ee = np.stack([d['ee_x'], d['ee_y'], d['ee_z']], 1)
    held = d['held']
    gap = np.abs(q - qc)
    gap[np.isnan(gap)] = 0
    dq = np.abs(np.diff(q, axis=0)) * 20          # rad/s (20 steps/s)
    dqc = np.abs(np.diff(qc, axis=0))              # rad per step of the command
    dqc[np.isnan(dqc)] = 0
    v_ee = np.linalg.norm(np.diff(ee, axis=0), axis=1) * 20
    effmax = np.abs(eff).max(0)
    name = path.replace('\\', '/').split('/')[-1].replace('_traj.csv', '')
    print(f"===== {name}  ({len(step)} steps)")
    print(f"  max|eff| per joint {np.round(effmax, 1).tolist()}")
    sat = np.abs(eff) >= 26.5                      # the 27 Nm-ish ceiling seen in V2/V3 logs
    for j in range(6):
        for s, e in segs(sat[:, j]):
            print(f"  effort at ceiling j{j}: steps {step[s]}-{step[e]} ({e - s + 1} st), gap max {gap[s:e + 1, j].max():.2f} rad")
    big = gap.max(1) > 0.1
    for s, e in segs(big):
        if e - s + 1 >= 2:
            j = int(np.argmax(gap[s:e + 1].max(0)))
            print(f"  tracking gap >0.1 rad: steps {step[s]}-{step[e]} ({e - s + 1} st), worst j{j} {gap[s:e + 1, j].max():.2f} rad")
    fast = np.where(dq.max(1) > 2.0)[0]
    if len(fast):
        for s, e in segs(dq.max(1) > 2.0):
            j = int(np.argmax(dq[s:e + 1].max(0)))
            print(f"  joint speed >2 rad/s: steps {step[s + 1]}-{step[e + 1]}, worst j{j} {dq[s:e + 1, j].max():.1f} rad/s")
    for s, e in segs(dqc.max(1) > 0.3):
        j = int(np.argmax(dqc[s:e + 1].max(0)))
        print(f"  command jump >0.3 rad/step: steps {step[s + 1]}-{step[e + 1]}, worst j{j} {dqc[s:e + 1, j].max():.2f} rad")
    for s, e in segs(v_ee > 0.4):
        print(f"  eef speed >0.4 m/s: steps {step[s + 1]}-{step[e + 1]}, max {v_ee[s:e + 1].max():.2f} m/s")
    # held flag: grasp -> release should be one segment
    hs = segs(held > 0.5)
    print(f"  held segments: {[(int(step[s]), int(step[e])) for s, e in hs]}")
    fa = np.abs(d['finger0'] - d['finger1'])
    if np.any(held > 0.5):
        h = held > 0.5
        print(f"  while held: fingers left {np.round(np.median(d['finger0'][h]), 4)} right {np.round(np.median(d['finger1'][h]), 4)}"
              f"  |asym| median {np.median(fa[h]):.4f}")
    print(f"  eef z min {ee[:, 2].min():.3f}  max {ee[:, 2].max():.3f}")
    # one-line verdict: effort ceilings read off the logs (j0-j2 27, j3-j5 7)
    lim = np.array([27, 27, 27, 7, 7, 7], float)
    ratio = np.abs(eff) / lim
    # Amendment fixed before the final runs (2026-12-04, after Y1): the efforts read on the step
    # of a grasp-filter sim restart (dump_state -> stop -> play -> load_state) are not motion
    # (Y1 step 156: 42x the wrist limit, eef moved 0.2 mm). Drop those rows from effort checks.
    import os, re
    logp = path.replace('_traj.csv', '.log')
    rs_steps = set()
    if os.path.exists(logp):
        txt = open(logp, errors='ignore').read()
        if re.search(r'filter_restart_sim = True', txt):
            rs_steps = {int(s) for s in re.findall(r'\[GRASP FILTER\] step (\d+): collisions', txt)}
    if rs_steps:
        ratio[np.isin(step, list(rs_steps))] = 0.0
    sat_steps = int((ratio >= 0.97).any(1).sum())
    over = float(ratio.max())
    vmax = float(v_ee.max()) if len(v_ee) else 0.0
    # pre-registered 2026-12-04: violent = eef > 0.4 m/s, tracking gap > 0.3 rad, or effort > 1.05 x limit.
    # Effort at the ceiling without those is counted separately as pressing.
    violent = vmax > 0.4 or gap.max() > 0.3 or over > 1.05
    print(f"  VERDICT {'VIOLENT' if violent else 'CALM'}: eef vmax {vmax:.2f} m/s, max tracking gap {gap.max():.2f} rad, "
          f"max effort/limit {over:.2f} | PRESS steps at effort ceiling {sat_steps}")
    if 'n_finger_obj' in d:
        h = held > 0.5
        nfo = d['n_finger_obj']
        nft = d['n_gripper_table'] if 'n_gripper_table' in d else d['n_finger_table']
        print(f"  CONTACT while held: rows with finger<->object contact {int((nfo[h] > 0).sum())}/{int(h.sum())}, "
              f"impulse sum {d['imp_finger_obj'][h].sum():.3f}; while not held: rows with finger<->object/container "
              f"{int((nfo[~h] > 0).sum())}; gripper<->table contact rows (whole run) {int((nft > 0).sum())}; "
              f"finger min z {d['finger_min_z'].min():.4f}"
              + (f"; restart steps excluded {sorted(rs_steps)}" if rs_steps else ""))
