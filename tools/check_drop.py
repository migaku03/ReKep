"""Drop an object into the target container (or onto the table) with no robot involved, and report
whether it comes to rest or is thrown.

    python tools/check_drop.py --scene_file ./configs/og_scene_file_claw_cups.json --obj red_cup --target box

Every ReKep run after 2026-12-03 G1 that released the red cup over the box ended with the cup thrown
off the table (H1 91 cm, I1 52 cm, J1 187 cm) and the box shoved, even once the finger<->cup
collision filter really took effect (J1: no finger contact, the cup bounced on landing). This takes
the arm out of the picture: teleport the object above the container at rest, step physics, and
watch its speed, where it ends up and how far the container moved. Also prints the masses and
the physics-scene settings that decide how hard PhysX pushes overlapping bodies apart.
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, ".")


def main():
    import omnigibson as og
    import torch as th

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="./configs/config_widowxai.yaml")
    p.add_argument("--scene_file", required=True)
    p.add_argument("--obj", default="red_cup")
    p.add_argument("--target", default="box")
    p.add_argument("--steps", type=int, default=60, help="env steps (og.sim.step) per drop")
    p.add_argument("--restart_at", default="-1",
                   help="comma list; repeat each drop with one dump_state -> stop -> play -> load_state "
                        "after this many steps (-1: none). Grasp-filter restores do this mid-fall.")
    p.add_argument("--only", type=int, default=-1, help="run only this case index")
    p.add_argument("--sweep", action="store_true",
                   help="many drops (tilt x axis x height x offset); count bounces / pass-throughs")
    p.add_argument("--tilts", type=lambda s: [int(v) for v in s.split(",")], default=[0, 30, 45, 60])
    p.add_argument("--replay", nargs="*", default=None,
                   help="run logs with a [RELEASE POSE] line: drop the object from exactly that state")
    p.add_argument("--target_mass", type=float, default=None, help="kg; set the container's base_link mass")
    p.add_argument("--penetrate", type=str, default=None,
                   help="comma list of max depenetration velocities (m/s, -1 = leave as is): start the object "
                        "1.5 cm sunk into the table and set the value live (no restart); report the ejection")
    p.add_argument("--physics_hz", type=float, default=None, help="override env.og_sim.physics_frequency")
    p.add_argument("--ccd", action="store_true", help="enable PhysX CCD on the scene and the dropped object")
    p.add_argument("--restart", action="store_true",
                   help="do one dump_state -> stop -> play -> load_state before the drops")
    p.add_argument("--measure", action="store_true",
                   help="raycast the table and the container's collision surfaces under the container, "
                        "list container<->table contacts, and watch the container for 100 idle steps")
    p.add_argument("--reseat", type=float, default=None, metavar="GAP_M",
                   help="before the drops, lift the container so its bottom is GAP_M above the table's "
                        "collision surface (raycast), zero its velocity and let it settle")
    args = p.parse_args()

    from environment import ReKepOGEnv
    from robots.widowxai import WidowXAI  # noqa: F401
    from utils import get_config
    import transform_utils as T

    cfg = get_config(config_path=args.config)
    if args.physics_hz:
        cfg["env"]["og_sim"]["physics_frequency"] = args.physics_hz
    env = ReKepOGEnv(cfg["env"], args.scene_file, verbose=False)
    env.reset()
    scene = env.og_env.scene
    obj = scene.object_registry("name", args.obj)
    tgt = scene.object_registry("name", args.target)
    tn = lambda x: np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

    # --- what decides how violently overlaps are resolved --------------------------------
    print(f"[DROP] physics dt={og.sim.get_physics_dt():.5f} rendering dt={og.sim.get_rendering_dt():.5f}")
    for o in (obj, tgt):
        for name, link in o.links.items():
            try:
                mass = float(link.mass)
            except Exception as e:  # noqa: BLE001
                mass = f"? ({e})"
            colls = list(link.collision_meshes.values()) if hasattr(link, "collision_meshes") else []
            approx = sorted({str(c.prim.GetAttribute("physics:approximation").Get()) for c in colls})
            print(f"[DROP] {o.name}/{name}: mass={mass} n_collision_meshes={len(colls)} approx={approx}")
            try:
                import omnigibson.lazy as lazy
                rb = lazy.pxr.PhysxSchema.PhysxRigidBodyAPI(link.prim)
                for a in ("maxDepenetrationVelocity", "solverPositionIterationCount",
                          "solverVelocityIterationCount", "enableCCD", "sleepThreshold"):
                    attr = rb.GetPrim().GetAttribute(f"physxRigidBody:{a}")
                    print(f"[DROP]    {a} = {attr.Get() if attr and attr.IsValid() else 'unset'}")
            except Exception as e:  # noqa: BLE001
                print(f"[DROP]    physx attrs: {e}")
            for c in colls[:1]:
                for a in ("physxCollision:contactOffset", "physxCollision:restOffset"):
                    attr = c.prim.GetAttribute(a)
                    print(f"[DROP]    {c.prim.GetName()} {a} = {attr.Get() if attr and attr.IsValid() else 'unset'}")

    import omnigibson.lazy as lazy
    # thickness of the container's collision pieces: a thin floor is what a fast edge can cross
    cache = lazy.pxr.UsdGeom.BBoxCache(lazy.pxr.Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"])
    for link in tgt.links.values():
        for c in link.collision_meshes.values():
            r = cache.ComputeWorldBound(c.prim).ComputeAlignedRange()
            lo_, hi_ = np.array(r.GetMin()), np.array(r.GetMax())
            print(f"[DROP] {tgt.name} hull {c.prim.GetName()}: lo={np.round(lo_, 3).tolist()} "
                  f"size(cm)={np.round((hi_ - lo_) * 100, 1).tolist()}")
    if args.target_mass:
        tgt.root_link.mass = args.target_mass
        print(f"[DROP] {tgt.name} mass set to {float(tgt.root_link.mass):.3f} kg")
    if args.ccd:
        phys_scene = [pr for pr in og.sim.stage.Traverse() if pr.GetTypeName() == "PhysicsScene"]
        for pr in phys_scene:
            lazy.pxr.PhysxSchema.PhysxSceneAPI.Apply(pr).CreateEnableCCDAttr().Set(True)
        for link in obj.links.values():
            lazy.pxr.PhysxSchema.PhysxRigidBodyAPI.Apply(link.prim).CreateEnableCCDAttr().Set(True)
        args.restart = True  # PhysX picks these up when the simulation restarts
        print(f"[DROP] CCD enabled on {len(phys_scene)} physics scene(s) and {obj.name}")
    if args.restart:
        state = og.sim.dump_state()
        og.sim.stop()
        og.sim.play()
        og.sim.load_state(state)
        print("[DROP] did one stop/play restart")

    if args.measure or args.reseat is not None:
        surf = measure(og, th, tn, scene, tgt, idle=args.measure)
        if args.reseat is not None:
            lo = tn(tgt.aabb[0])
            p0 = tn(tgt.get_position_orientation()[0])
            p1 = p0.copy(); p1[2] += (surf + args.reseat) - lo[2]
            tgt.set_position_orientation(position=th.tensor(p1, dtype=th.float32))
            tgt.set_linear_velocity(th.zeros(3)); tgt.set_angular_velocity(th.zeros(3))
            for _ in range(40):
                og.sim.step()
            print(f"[RESEAT] {tgt.name} lifted {(p1[2] - p0[2]) * 100:+.2f} cm, after 40 steps: "
                  f"pos {np.round(tn(tgt.get_position_orientation()[0]), 4).tolist()} "
                  f"bottom {float(tn(tgt.aabb[0])[2]):.4f}", flush=True)
            measure(og, th, tn, scene, tgt, idle=False)

    state0 = og.sim.dump_state()
    if args.penetrate:
        return penetrate(og, th, T, tn, scene, obj, state0, args)
    if args.replay:
        return replay(og, th, T, tn, scene, obj, tgt, state0, args)
    if args.sweep:
        return sweep(og, th, T, tn, scene, obj, tgt, state0, args)
    t_lo, t_hi = (tn(v) for v in tgt.aabb)
    o_lo, o_hi = (tn(v) for v in obj.aabb)
    pos0, quat0 = (tn(v) for v in obj.get_position_orientation())
    bottom_off = pos0[2] - o_lo[2]  # object origin height above its lowest point, upright
    centre = (t_lo + t_hi) / 2
    table_top = tn(scene.object_registry("name", "table_1").aabb[1])[2]
    print(f"[DROP] {tgt.name} aabb lo={np.round(t_lo, 3).tolist()} hi={np.round(t_hi, 3).tolist()}  "
          f"table top {table_top:.4f}")

    def tilt(deg):
        q = T.euler2quat(np.array([np.deg2rad(deg), 0.0, 0.0]))
        return T.quat_multiply(q, quat0)

    cases = []
    for h in (0.01, 0.05, 0.10):
        cases.append((f"into {tgt.name} upright, bottom {h * 100:.0f} cm above rim",
                      [centre[0], centre[1], t_hi[2] + h + bottom_off], quat0))
    cases.append((f"into {tgt.name} tilted 30deg, 5 cm above rim",
                  [centre[0], centre[1], t_hi[2] + 0.05 + bottom_off + 0.03], tilt(30)))
    cases.append((f"into {tgt.name} upright, 5 cm above rim, 6 cm off centre",
                  [centre[0] + 0.06, centre[1], t_hi[2] + 0.05 + bottom_off], quat0))
    cases.append(("onto table beside it, upright, 5 cm",
                  [pos0[0], pos0[1], table_top + 0.05 + bottom_off], quat0))

    runs = [(f"{label} [restart@{r}]", pos, quat, int(r))
            for i, (label, pos, quat) in enumerate(cases) if args.only in (-1, i)
            for r in args.restart_at.split(",")]
    for label, pos, quat, restart_at in runs:
        og.sim.load_state(state0)
        obj.set_position_orientation(position=th.tensor(pos, dtype=th.float32),
                                     orientation=th.tensor(quat, dtype=th.float32))
        obj.set_linear_velocity(th.zeros(3))
        obj.set_angular_velocity(th.zeros(3))
        tgt_p0 = tn(tgt.get_position_orientation()[0])
        vmax, trace = 0.0, []
        for k in range(args.steps):
            if k == restart_at:
                st = og.sim.dump_state()
                og.sim.stop()
                og.sim.play()
                og.sim.load_state(st)
                trace.append("R")
            og.sim.step()
            v = float(np.linalg.norm(tn(obj.get_linear_velocity())))
            vmax = max(vmax, v)
            if k < 12:
                trace.append(f"{v:.2f}")
        p_end = tn(obj.get_position_orientation()[0])
        lo, hi = (tn(x) for x in obj.aabb)
        moved_t = float(np.linalg.norm(tn(tgt.get_position_orientation()[0]) - tgt_p0))
        inside = bool(np.all(p_end[:2] >= t_lo[:2]) and np.all(p_end[:2] <= t_hi[:2]))
        print(f"[DROP] {label}: vmax {vmax:.2f} m/s  speeds/step {trace}  end z=[{lo[2]:.3f},{hi[2]:.3f}] "
              f"xy={np.round(p_end[:2], 3).tolist()} inside={inside}  {tgt.name} moved {moved_t * 100:.1f} cm",
              flush=True)

    og.shutdown()


def penetrate(og, th, T, tn, scene, obj, state0, args):
    """Is physxRigidBody:maxDepenetrationVelocity live-updatable, and does a low value turn an
    overlap into a gentle push instead of an ejection? Object starts 1.5 cm inside the table top."""
    import omnigibson.lazy as lazy
    table_top = tn(scene.object_registry("name", "table_1").aabb[1])[2]
    pos0, quat0 = (tn(v) for v in obj.get_position_orientation())
    for val in [float(v) for v in args.penetrate.split(",")]:
        og.sim.load_state(state0)
        for link in obj.links.values():
            attr = lazy.pxr.PhysxSchema.PhysxRigidBodyAPI(link.prim).GetMaxDepenetrationVelocityAttr()
            attr.Set(3.0 if val < 0 else val)
        lo, _ = (tn(v) for v in obj.aabb)
        p = pos0.copy(); p[2] += (table_top - 0.015) - lo[2]
        obj.set_position_orientation(position=th.tensor(p, dtype=th.float32), orientation=th.tensor(quat0, dtype=th.float32))
        obj.set_linear_velocity(th.zeros(3)); obj.set_angular_velocity(th.zeros(3))
        vmax, zs = 0.0, []
        for k in range(args.steps):
            og.sim.step()
            vmax = max(vmax, float(np.linalg.norm(tn(obj.get_linear_velocity()))))
            if k < 10:
                zs.append(f"{(float(tn(obj.aabb[0])[2]) - table_top) * 100:+.1f}")
        print(f"[PENETRATE] maxDepenetrationVelocity={'3.0 (default)' if val < 0 else val}: vmax {vmax:.2f} m/s "
              f"bottom-tabletop(cm)/step {zs} end {(float(tn(obj.aabb[0])[2]) - table_top) * 100:+.1f} cm", flush=True)
    og.shutdown()


def measure(og, th, tn, scene, tgt, idle):
    """Where are the table's and the container's collision surfaces under the container? Casts
    rays straight down on a 5x5 grid over the container footprint and records every hit, so the
    table top is found even where the container covers it. Returns the highest table hit."""
    table = scene.object_registry("name", "table_1")
    lo, hi = (tn(v) for v in tgt.aabb)
    t_path, b_path = table.prim_path, tgt.prim_path
    t_hits, b_hits = [], []
    for fx in np.linspace(0.1, 0.9, 5):
        for fy in np.linspace(0.1, 0.9, 5):
            x, y = lo[0] + fx * (hi[0] - lo[0]), lo[1] + fy * (hi[1] - lo[1])
            hits = []

            def cb(h):
                hits.append((str(h.rigid_body), float(h.position[2])))
                return True
            og.sim.psqi.raycast_all([float(x), float(y), 1.2], [0.0, 0.0, -1.0], 1.0, cb)
            tz = [z for b, z in hits if b.startswith(t_path)]
            bz = [z for b, z in hits if b.startswith(b_path)]
            if tz:
                t_hits.append(max(tz))
            if bz:
                b_hits.append(min(bz))
    t_hits, b_hits = np.array(t_hits), np.array(b_hits)
    print(f"[MEASURE] {tgt.name} aabb z=[{lo[2]:.4f}, {hi[2]:.4f}]  table_1 aabb top "
          f"{float(tn(table.aabb[1])[2]):.4f}", flush=True)
    if len(t_hits):
        print(f"[MEASURE] table collision surface under {tgt.name} (raycast, {len(t_hits)}/25 rays): "
              f"min {t_hits.min():.4f} median {np.median(t_hits):.4f} max {t_hits.max():.4f}", flush=True)
    if len(b_hits):
        print(f"[MEASURE] {tgt.name} floor top (first hit from above, {len(b_hits)}/25 rays): "
              f"min {b_hits.min():.4f} median {np.median(b_hits):.4f} max {b_hits.max():.4f}", flush=True)
    if len(t_hits):
        print(f"[MEASURE] {tgt.name} bottom - table surface = {(lo[2] - np.median(t_hits)) * 100:+.2f} cm "
              f"(negative = sunk into the table)", flush=True)
    n_c = sum(1 for link in tgt.links.values() for c in link.contact_list()
              if t_path in str(c.body0) or t_path in str(c.body1))
    print(f"[MEASURE] {tgt.name}<->table_1 contacts now: {n_c}", flush=True)
    if idle:
        p0 = tn(tgt.get_position_orientation()[0])
        vmax = 0.0
        for _ in range(100):
            og.sim.step()
            vmax = max(vmax, float(np.linalg.norm(tn(tgt.get_linear_velocity()))))
        p1 = tn(tgt.get_position_orientation()[0])
        print(f"[MEASURE] 100 idle steps: {tgt.name} moved {np.linalg.norm(p1 - p0) * 100:.3f} cm "
              f"(dz {(p1[2] - p0[2]) * 100:+.3f} cm), max |v| {vmax:.4f} m/s", flush=True)
    return float(np.median(t_hits)) if len(t_hits) else float(tn(table.aabb[1])[2])


def replay(og, th, T, tn, scene, obj, tgt, state0, args):
    """Re-drop the object from the state logged at release in ReKep runs, robot left where reset
    put it. If these bounce like the runs did, the cause is the drop itself, not the robot."""
    import re
    t_lo, t_hi = (tn(v) for v in tgt.aabb)
    for path in args.replay:
        txt = open(path, encoding="utf-8", errors="ignore").read()
        m = re.search(r"\[RELEASE POSE\] step (\d+) (\S+) pos=(\[[^]]*\]) quat=(\[[^]]*\]) v=(\[[^]]*\]) w=(\[[^]]*\])", txt)
        if not m:
            print(f"[REPLAY] {path}: no [RELEASE POSE] line"); continue
        pos, quat, v, w = (np.array(eval(m.group(i))) for i in range(3, 7))
        for variant in ("as logged", "zero velocity"):
            og.sim.load_state(state0)
            obj.set_position_orientation(position=th.tensor(pos, dtype=th.float32), orientation=th.tensor(quat, dtype=th.float32))
            vv, ww = (v, w) if variant == "as logged" else (np.zeros(3), np.zeros(3))
            obj.set_linear_velocity(th.tensor(vv, dtype=th.float32)); obj.set_angular_velocity(th.tensor(ww, dtype=th.float32))
            tg0 = tn(tgt.get_position_orientation()[0])
            zmin, rise, trace = 9.0, 0.0, []
            for k in range(args.steps):
                og.sim.step()
                z = float(tn(obj.aabb[0])[2]); zmin = min(zmin, z); rise = max(rise, z - zmin)
                if k < 8:
                    vz = float(tn(obj.get_linear_velocity())[2]); trace.append(f"{vz:+.2f}")
            pe = tn(obj.get_position_orientation()[0])
            inside = bool(np.all(pe[:2] >= t_lo[:2]) and np.all(pe[:2] <= t_hi[:2]))
            moved = float(np.linalg.norm(tn(tgt.get_position_orientation()[0]) - tg0))
            print(f"[REPLAY] {path.split('/')[-1]} ({variant}): vz/step {trace} rise {rise * 100:.1f} cm "
                  f"inside {inside} {tgt.name} moved {moved * 100:.1f} cm "
                  f"{'BAD' if rise > 0.02 or not inside or moved > 0.01 else 'ok'}", flush=True)
    og.shutdown()


def sweep(og, th, T, tn, scene, obj, tgt, state0, args):
    """Drops from the poses a release can produce: tilted 0-60 deg about x or y, bottom 2 or 6 cm
    above the rim, at the centre or 5 cm off it. A drop is BAD when the object touches the table
    through the container floor, rises more than 2 cm after its lowest point, ends outside the
    footprint, or the container moves more than 1 cm."""
    table = scene.object_registry("name", "table_1")
    t_lo, t_hi = (tn(v) for v in tgt.aabb)
    centre = (t_lo + t_hi) / 2
    pos0, quat0 = (tn(v) for v in obj.get_position_orientation())
    n_bad, n = 0, 0
    for tilt in args.tilts:
        for axis in ((0,) if tilt == 0 else (0, 1)):
            for h in (0.06,):
                for off in ((0, 0), (0.05, 0), (0, -0.05), (-0.05, 0.05)):
                    og.sim.load_state(state0)
                    e = np.zeros(3); e[axis] = np.deg2rad(tilt)
                    quat = T.quat_multiply(T.euler2quat(e), quat0)
                    obj.set_position_orientation(position=th.tensor([centre[0] + off[0], centre[1] + off[1], 0.0], dtype=th.float32),
                                                 orientation=th.tensor(quat, dtype=th.float32))
                    lo, _ = (tn(v) for v in obj.aabb)
                    p = tn(obj.get_position_orientation()[0])
                    p[2] += t_hi[2] + h - lo[2]
                    obj.set_position_orientation(position=th.tensor(p, dtype=th.float32))
                    obj.set_linear_velocity(th.zeros(3)); obj.set_angular_velocity(th.zeros(3))
                    tg0 = tn(tgt.get_position_orientation()[0])
                    zmin, rise, table_hit = 9.0, 0.0, False
                    for k in range(args.steps):
                        og.sim.step()
                        z = float(tn(obj.aabb[0])[2])
                        zmin = min(zmin, z)
                        rise = max(rise, z - zmin)
                        for link in obj.links.values():
                            for c in link.contact_list():
                                if table.prim_path in str(c.body0) or table.prim_path in str(c.body1):
                                    table_hit = True
                    pe = tn(obj.get_position_orientation()[0])
                    inside = bool(np.all(pe[:2] >= t_lo[:2]) and np.all(pe[:2] <= t_hi[:2]))
                    moved = float(np.linalg.norm(tn(tgt.get_position_orientation()[0]) - tg0))
                    bad = table_hit or rise > 0.02 or not inside or moved > 0.01
                    n += 1; n_bad += bad
                    print(f"[SWEEP] tilt {tilt:2d} axis {'xy'[axis]} h {h * 100:.0f}cm off {off}: "
                          f"rise {rise * 100:5.1f} cm table_hit {table_hit!s:5s} inside {inside!s:5s} "
                          f"box moved {moved * 100:4.1f} cm {'BAD' if bad else 'ok'}", flush=True)
    print(f"[SWEEP] physics_hz={args.physics_hz or 'config'} ccd={args.ccd}: {n_bad}/{n} bad", flush=True)
    og.shutdown()


if __name__ == "__main__":
    main()
