"""Summarise how the arm moved in one main.py run, stage by stage -- not just whether it ended well.

    REKEP_TRAJ_LOG=runs/x_traj.csv python main.py ... > runs/x.log   # record (environment.py)
    python tools/analyze_run.py runs/x.log [--plot runs/x.png]        # summarise

Inputs: the run's stdout log and the per-step CSV environment.py writes when REKEP_TRAJ_LOG is
set (<log stem>_traj.csv next to the log unless --traj is given). Stage boundaries come from the
"[STEP TIMING] ... entering stage N" lines, whose "sim n=" is the step count at that moment.

Per stage it reports:
  dur        seconds of sim time (20 Hz control steps)
  path       length of the eef path (m) -- a 4 cm lift that takes 11 m of path is a flail
  vmax       peak eef speed (m/s); the paper's execution commands at most 0.1 m/s (5 mm/step)
  zmax       highest eef z (m); table top 0.697
  fast       steps with eef speed > FAST m/s
  gap        largest |commanded - actual| arm joint angle (rad) and on which joint: the arm
             leaving its command means something other than the controller is moving it
  sat        steps on which some arm joint's |effort| >= 98% of its URDF limit
  over       largest |effort| / limit; > 1 is force the motors cannot produce (contact/constraint)
  finger     mean |force| of the two finger joints while something is held (N)
  cmdjump    largest one-step change of the commanded joints (rad)
Plus the outcome line, the [DIVERGE] reports (who was touching what when the arm left its
command), solver cost terms of the first plan of each stage, and the paper-IK step counts.
"""
import argparse
import os
import re
import sys

import numpy as np

EFFORT_LIMIT = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])   # assets/widowxai/wxai_follower.urdf
TABLE_Z = 0.697
FAST = 1.0
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def stage_bounds(log):
    pat = re.compile(r"entering stage (\d) ----\n\[STEP TIMING\] sim budget[^\n]*\n"
                     r"\[STEP TIMING\] sim  n=\s*(\d+)")
    return [(int(s), int(n)) for s, n in pat.findall(log)]


def summarise(log_path, traj_path, plot_path=None):
    log = ANSI.sub("", open(log_path, encoding="utf-8", errors="replace").read())
    d = np.genfromtxt(traj_path, delimiter=",", names=True)
    step = d["step"].astype(int)
    ee = np.stack([d["ee_x"], d["ee_y"], d["ee_z"]], 1)
    spd = np.r_[0.0, np.linalg.norm(np.diff(ee, axis=0), axis=1) * 20.0]
    q = np.stack([d[f"q{i}"] for i in range(6)], 1)
    qc = np.stack([d[f"qcmd{i}"] for i in range(6)], 1)
    has_eff = "eff0" in d.dtype.names
    eff = np.stack([d[f"eff{i}"] for i in range(6)], 1) if has_eff else None
    held = d["held"] > 0.5 if "held" in d.dtype.names else np.zeros(len(d), bool)
    fing = np.abs(np.stack([d["finger_eff0"], d["finger_eff1"]], 1)) if has_eff else None

    bounds = stage_bounds(log)
    print(f"\n===== {os.path.basename(log_path)}  ({len(d)} steps, {len(d) / 20:.1f} s)")
    out = re.findall(r"\[OUTCOME\] (SUCCESS|FAILURE)", log)
    miss = re.findall(r"miss from \w+ centre: ([0-9.]+) cm", log)
    print(f"outcome: {out[-1] if out else 'none (timeout / crash)'}"
          f"{'  miss ' + miss[-1] + ' cm' if miss else ''}")
    # stage segments; a stage can be entered several times (backtracking)
    starts = [(s, n) for s, n in bounds] + [(None, int(step[-1]) + 1)]
    hdr = (f"{'stage':>5} {'from':>5} {'dur':>5} {'path':>6} {'vmax':>5} {'zmax':>5} {'fast':>5} "
           f"{'gap(rad)':>12} {'sat':>4} {'over':>5} {'finger':>7} {'cmdjump':>7}")
    print(hdr)
    for (s, a), (_, b) in zip(starts[:-1], starts[1:]):
        m = (step >= a) & (step < b)
        if not m.any():
            continue
        dq = np.abs(qc[m] - q[m])
        gap = np.nanmax(dq) if np.isfinite(dq).any() else 0.0
        gj = int(np.nanargmax(np.nanmax(dq, 0))) if np.isfinite(dq).any() else -1
        cj = np.abs(np.diff(qc[m], axis=0))
        cmdjump = np.nanmax(cj) if cj.size and np.isfinite(cj).any() else 0.0
        if has_eff:
            ratio = np.abs(eff[m]) / EFFORT_LIMIT
            sat = int((ratio.max(1) >= 0.98).sum())
            over = float(ratio.max())
            hm = m & held
            finger = float(fing[hm].mean()) if hm.any() else 0.0
        else:
            sat, over, finger = -1, float("nan"), float("nan")
        print(f"{s:>5} {a:>5} {m.sum() / 20:5.1f} {spd[m].sum() / 20:6.2f} {spd[m].max():5.2f} "
              f"{ee[m, 2].max():5.2f} {int((spd[m] > FAST).sum()):5d} {gap:6.2f}(j{gj})  "
              f"{sat:4d} {over:5.2f} {finger:7.1f} {cmdjump:7.2f}")
    # solver cost terms of each plan (first plan per stage)
    blocks = re.findall(r"# Optimization debug info:\n(.*?)########", log, re.S)
    seen = set()
    for blk in blocks:
        kv = dict(re.findall(r"# (\w+)\s*:\s*([^\n]+)", blk))
        key = (kv.get("type"), kv.get("stage", "path"))
        if kv.get("type") != "subgoal_solver" or key in seen:
            continue
        seen.add(key)
        terms = {k: v for k, v in kv.items() if k.endswith("_cost") or k == "subgoal_violation"}
        print(f"  subgoal stage {float(kv.get('stage', 0)):.0f}: " +
              ", ".join(f"{k.replace('_cost', '')}={v.strip()}" for k, v in terms.items()))
    paper = len(re.findall(r"\[PAPER IK\]", log))
    notreach = len(re.findall(r"pose not reached", log))
    backtr = len(re.findall(r"backtrack to stage", log))
    print(f"  paper-IK jumps>0.5rad: {paper}   pose not reached: {notreach}   backtracks: {backtr}")
    div = re.findall(r"\[DIVERGE step (\d+)\] gap=(\[[^\]]*\]).*?contacts\[robot\]=(\[[^\]]*\])", log)
    if div:
        s0, g0, c0 = div[0]
        print(f"  first DIVERGE at step {s0}: gap {g0}; robot contacts {c0}")
    grasp = re.findall(r"\[GRASP\] (advance target[^\n]*|fingers=[^\n]*|contacts=[^\n]*)", log)
    for g in grasp[:3]:
        print(f"  [GRASP] {g}")

    if plot_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["MS Gothic", "Yu Gothic", "Meiryo", "DejaVu Sans"]
        n = 4 if has_eff else 3
        fig, ax = plt.subplots(n, 1, figsize=(12, 2.6 * n), sharex=True)
        t = step
        ax[0].plot(t, ee[:, 2], label="手先 z")
        ax[0].plot(t, ee[:, 0], label="手先 x")
        ax[0].plot(t, ee[:, 1], label="手先 y")
        ax[0].axhline(TABLE_Z, color="k", ls=":", lw=0.8)
        ax[0].set_ylabel("[m]")
        ax[0].legend(ncol=3, loc="upper right")
        ax[1].plot(t, spd)
        ax[1].set_ylabel("手先速度 [m/s]")
        for i in range(6):
            ax[2].plot(t, np.abs(qc[:, i] - q[:, i]), label=f"j{i}")
        ax[2].set_ylabel("|指令-実際| [rad]")
        ax[2].legend(ncol=6, loc="upper right")
        if has_eff:
            for i in range(6):
                ax[3].plot(t, np.abs(eff[:, i]) / EFFORT_LIMIT[i], label=f"j{i}")
            ax[3].axhline(1.0, color="r", ls=":")
            ax[3].set_ylabel("|トルク|/上限")
            ax[3].legend(ncol=6, loc="upper right")
        for a in ax:
            for s, nb in bounds:
                a.axvline(nb, color="r", ls="--", lw=0.8)
        for s, nb in bounds:
            ax[0].text(nb, ax[0].get_ylim()[1], f" 段階{s}", color="r", va="top")
        ax[-1].set_xlabel("ステップ（20Hz）")
        fig.suptitle(os.path.basename(log_path))
        fig.tight_layout()
        fig.savefig(plot_path, dpi=80)
        print(f"  plot -> {plot_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--traj", default=None, help="CSV (default: <log stem>_traj.csv)")
    p.add_argument("--plot", action="store_true", help="write <log stem>.png next to the log")
    args = p.parse_args()
    for lp in args.logs:
        tp = args.traj or os.path.splitext(lp)[0] + "_traj.csv"
        if not os.path.exists(tp):
            print(f"\n===== {lp}: no trajectory CSV ({tp}); run with REKEP_TRAJ_LOG set")
            continue
        summarise(lp, tp, os.path.splitext(lp)[0] + ".png" if args.plot else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
