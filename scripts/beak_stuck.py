"""Where a vision student's unfinished episodes stand after 30 s: one line per env (mode, time in it, where
the block lies, how far the bill tip is from it, when it was last in view, drops, posture), grouped by mode.

    uv run python scripts/beak_stuck.py logs/rsl_rl/beak_student/<run>/student_final.pt 1 512
arguments: student, share of wide episodes, envs, [chance of a knock, as beak_knock_eval.py]
"""
import math
import sys
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import make_cfg, student_act

from mjlab_microduck.beak_student import BeakStudent

path, wide_prob, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
dev, seed = "cuda:0", 1
net = BeakStudent.load(path, dev).eval()
cfg = make_cfg("wide_turn", True, n, seed, wide_prob=wide_prob)
knock = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
if knock > 0:  # blocks knocked out of the beak, as in training
    from mjlab.managers import EventTermCfg

    from mjlab_microduck.tasks import mdp

    cfg.events["knock_block"] = EventTermCfg(func=mdp.knock_beak_block, mode="interval", interval_range_s=(1.0, 4.0),
                                             params={"prob": knock})
env = ManagerBasedRlEnv(cfg, device=dev)
act = student_act(net, n, dev)
obs, _ = env.reset(seed=seed)
cmd = env.command_manager.get_term("beak")
names = ("approach", "pick", "held", "carry", "place", "done")
over, done = torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)
success, fell = torch.zeros_like(over), torch.zeros_like(over)
in_mode = torch.zeros(n, 6, device=dev)  # steps per mode
last_change = torch.zeros(n, device=dev)  # steps since the mode last changed
prev = cmd.mode.clone()
snap = {}
with torch.no_grad():
    for k in range(env.max_episode_length):
        obs, _, terminated, timeout, _ = env.step(act(env, obs, done))
        done = terminated | timeout
        fell |= terminated & ~over
        if k == env.max_episode_length - 2:  # the last step before the time-out resets everything
            snap = {
                "mode": cmd.mode.clone(), "searching": cmd.searching.clone(), "block_xy": cmd.block_xy.clone(),
                "block_z": cmd.block_z.clone(), "up": cmd.block_up_base.clone(), "tip": cmd.block_tip.clone(),
                "touch": cmd.touch.clone(), "look_angle": cmd.look_angle.clone(), "unseen": cmd.unseen.clone(),
                "drops": cmd.metrics["drops"].clone(), "grasped": cmd.metrics["grasped"].clone(),
                "last_change": last_change.clone(), "in_mode": in_mode.clone(), "over": over.clone(),
                "done_time": cmd.done_time.clone(), "in_box": cmd.in_box.clone(), "box_xy": cmd.box_xy.clone(),
                "gravity": env.scene["robot"].data.projected_gravity_b.clone(), "feet_xy": cmd.feet_xy.clone(),
                "yaw4": cmd.block_yaw4.clone(), "wide": cmd.wide_start.clone()}
        over |= done
        success |= (cmd.metrics["success"] > 0) & ~over
        live = ~over
        in_mode[torch.arange(n, device=dev)[live], cmd.mode[live]] += 1
        last_change = torch.where(cmd.mode != prev, 0.0, last_change + 1)
        prev = cmd.mode.clone()
s = snap
left = ~s["over"] & ~success
print(f"SUMMARY success {100 * success.float().mean():.1f}% fell {100 * fell.float().mean():.1f}% unfinished {int(left.sum())} of {n}")
dt = env.step_dt
for m, name in enumerate(names):
    for search in (False, True):
        ids = (left & (s["mode"] == m) & (s["searching"] == search)).nonzero().flatten().tolist()
        if not ids:
            continue
        print(f"== {name}{' searching' if search else ''}: {len(ids)}")
        for i in ids[:40]:
            bx, by = s["block_xy"][i].tolist()
            up = s["up"][i]
            yaw = math.degrees(math.atan2(s["yaw4"][i, 1].item(), s["yaw4"][i, 0].item())) / 4
            print(f"  env {i}: in this mode {s['last_change'][i] * dt:5.1f} s | block {100 * math.hypot(bx, by):5.1f} cm at "
                  f"{math.degrees(math.atan2(by, bx)):6.1f} deg, z {1000 * s['block_z'][i]:5.1f} mm, up_z "
                  f"{up[2]:5.2f}, yaw {yaw:5.1f} | from feet x {100 * s['feet_xy'][i, 0]:5.1f} y {100 * s['feet_xy'][i, 1]:5.1f} cm | "
                  f"tip {[round(1000 * v) for v in s['tip'][i].tolist()]} mm touch {s['touch'][i].int().tolist()} | "
                  f"look {math.degrees(s['look_angle'][i]):5.1f} deg unseen {int(s['unseen'][i])} | drops "
                  f"{int(s['drops'][i])} grasped {int(s['grasped'][i])} | s per mode "
                  f"{[round(v * dt, 1) for v in s['in_mode'][i].tolist()]} | tilt "
                  f"{math.degrees(math.acos(max(-1.0, min(1.0, -s['gravity'][i, 2].item())))):4.1f} deg"
                  + (f" | in_box {bool(s['in_box'][i])} done_time {s['done_time'][i]:.2f}" if name == "done" else ""))
