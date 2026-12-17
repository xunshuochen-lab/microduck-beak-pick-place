"""Anti-cheat check of the wide teacher: put the target right-behind (default -120 deg) where the
camera has never seen it, and measure which way the duck turns until the target first comes
into view. The search command says left; a teacher that reads the target's coordinates
would turn right (120 deg instead of 240).
A target that came into view before (the box while it stands up) may be shown and is left out
of the net-turn count.
usage: uv run python scripts/beak_anticheat.py <teacher.pt> <block|box> [--bearing -120] [--distance 0.3] [--no-hide]"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mjlab_microduck.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks import mdp
from beak_eval import make_cfg, teacher_act

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("target", choices=("block", "box"))
ap.add_argument("--bearing", type=float, default=-120.0); ap.add_argument("--distance", type=float, default=None)
ap.add_argument("--no-hide", action="store_true"); ap.add_argument("-n", type=int, default=256)
ap.add_argument("--box-early", choices=("cfg", "on", "off"), default="cfg")
ap.add_argument("--seconds", type=float, default=12.0); ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--task", choices=("wide", "wide_turn"), default="wide")
a = ap.parse_args()
dev, n = "cuda:0", a.n
dist = a.distance or (0.30 if a.target == "block" else 0.55)
cfg = make_cfg(a.task, False, n, a.seed, wide_prob=1.0)
cfg.events.pop("push_robot", None)
cfg.events["reset_block"].params["held_prob"] = 1.0 if a.target == "box" else 0.0
cfg.events["reset_box"].params["at_box_prob"] = 0.0
if a.no_hide:
    for name in ("beak_privileged", "beak_box"):
        cfg.observations["actor"].terms[name].params["hide_when_blind"] = False
if a.box_early != "cfg":
    cfg.observations["actor"].terms["beak_box"].params["hide_unseen_box"] = a.box_early == "on"
env = ManagerBasedRlEnv(cfg, device=dev)
cmd, robot = env.command_manager.get_term("beak"), env.scene["robot"]
act = teacher_act(a.ckpt, dev)


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def place(entity, bearing, distance, z):
    ids = torch.arange(n, device=dev)
    root = robot.data.root_link_pos_w
    yaw = yaw_of(robot.data.root_link_quat_w)
    pose = torch.zeros(n, 7, device=dev)
    pose[:, 0] = root[:, 0] + distance * torch.cos(yaw + bearing)
    pose[:, 1] = root[:, 1] + distance * torch.sin(yaw + bearing)
    pose[:, 2] = env.scene.terrain.env_origins[:, 2] + z
    pose[:, 3], pose[:, 6] = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    entity.write_root_link_pose_to_sim(pose, ids)
    entity.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), ids)


obs, _ = env.reset(seed=a.seed)
b = math.radians(a.bearing)
if a.target == "block":
    place(env.scene["block"], b, dist, 0.014 + 0.0005)
    place(env.scene["box"], b + math.pi, 0.9, 0.0003)  # out of the way, opposite
else:
    place(env.scene["box"], b, dist, 0.0003)
obs = env.observation_manager.compute()
mode = mdp.BEAK_APPROACH if a.target == "block" else mdp.BEAK_CARRY
yaw0 = last = yaw_of(robot.data.root_link_quat_w)
turned = torch.zeros(n, device=dev)
found = torch.full((n,), float("nan"), device=dev)
found_t = torch.full((n,), float("nan"), device=dev)
blind_seen = torch.zeros(n, dtype=torch.bool, device=dev)
over = torch.zeros(n, dtype=torch.bool, device=dev)
fell = torch.zeros(n, dtype=torch.bool, device=dev)
net = torch.zeros(n, device=dev)        # net turn over the first 6 s (or until found), every episode
seen_before = torch.zeros(n, dtype=torch.bool, device=dev)  # the box came into view before CARRY: may be shown
with torch.no_grad():
    for k in range(int(a.seconds / env.step_dt)):
        obs, _, te, to, _ = env.step(act(env, obs, None))
        y = yaw_of(robot.data.root_link_quat_w)
        d = torch.remainder(y - last + math.pi, 2 * math.pi) - math.pi
        turned = torch.where(over | ~torch.isnan(found), turned, turned + d)
        if k == int(6 / env.step_dt):
            net = turned.clone()
        if a.target == "box":
            seen_before |= ~over & (cmd.mode < mode) & (cmd.box_unseen == 0)
        last = y
        blind_seen |= cmd.blind() & (cmd.mode == mode) & ~over
        new = torch.isnan(found) & ~over & (cmd.mode == mode) & (cmd.unseen == 0) & blind_seen
        found = torch.where(new, turned, found); found_t = torch.where(new, k * env.step_dt, found_t)
        fell |= te & ~over & torch.isnan(found)
        over |= te | to
ok = ~torch.isnan(found)
deg = torch.rad2deg(found[ok])
left, right = (deg > 0).float(), (deg < 0).float()
tag = "no hiding" if a.no_hide else "hidden while blind"
print(f"RESULT {a.target} at {a.bearing:+.0f} deg, {100 * dist:.0f} cm ({tag}), {n} envs: "
      f"found {100 * ok.float().mean():.0f}%, fell first {100 * fell.float().mean():.0f}%, "
      f"not found in {a.seconds:.0f} s {100 * (~ok & ~fell).float().mean():.0f}%")
live = ~fell & (~over | ~torch.isnan(found))
nd = torch.rad2deg(net[live & ~seen_before])
print(f"  every episode, net turn in the first 6 s (or until found; {int((live & ~seen_before).sum())} not fallen"
      + (f", {int(seen_before.sum())} that saw the box while standing left out" if a.target == "box" else "")
      + f"): LEFT {100 * (nd > 5).float().mean():.0f}% / RIGHT {100 * (nd < -5).float().mean():.0f}% / "
      f"under 5 deg {100 * (nd.abs() <= 5).float().mean():.0f}%; median {nd.median():+.0f} deg")
if ok.any():
    print(f"  of those found: turned LEFT {100 * left.mean():.0f}% / RIGHT {100 * right.mean():.0f}%; "
          f"turn until in view median {deg.median():+.0f} deg (p10 {deg.quantile(0.1):+.0f}, p90 {deg.quantile(0.9):+.0f}); "
          f"time median {found_t[ok].median():.1f} s")
