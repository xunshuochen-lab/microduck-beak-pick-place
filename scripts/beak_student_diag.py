"""Where does a vision student get stuck, and how far are its actions from the teacher's there?

One full episode per env (deterministic). Each step goes into a group by the command state before it. Per group:
seconds per env, |a_student - a_teacher| (mean over legs / neck+head / mouth; the teacher's answer on the same
obs), |a| of each, planar speed, |yaw rate|, tilt, trunk z, falls per minute. At the end: where the unfinished
episodes are.
Also how well its aux head places the block (seen, before the pick) and the box opening (seen, while carrying):
RMS error in metres by true distance, next to the RMS spread of the target (an aux that only guessed the mean
would score that), and how often it names the phase / "searching" right.

usage: uv run python scripts/beak_student_diag.py <student> <teacher> <wide_prob> [num_envs] [student|teacher]
(the last argument: who drives; "teacher" = the student only watches and predicts, a control)
"""

import json
import math
import sys
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck import layout as L
from mjlab_microduck.beak_student import (
    PROPRIO_LEN,
    BeakStudent,
    actor_columns,
    aux_targets,
)
from mjlab_microduck.tasks import mdp as M

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beak_eval as E

ST, TE, WP = sys.argv[1], sys.argv[2], float(sys.argv[3])
N, DEV = int(sys.argv[4]) if len(sys.argv) > 4 else 256, "cuda:0"
DRIVE = sys.argv[5] if len(sys.argv) > 5 else "student"
task = torch.load(ST, map_location="cpu", weights_only=False).get("task", "wide_turn")
env = ManagerBasedRlEnv(E.make_cfg(task, True, N, 1, wide_prob=WP), device=DEV)
net = BeakStudent.load(ST, DEV).eval()
state = net.init_state(N, DEV)
teacher = E.teacher_act(TE, DEV)
robot, c, dt = env.scene["robot"], env.command_manager.get_term("beak"), env.step_dt
LEGS, NECK = list(L.LEGS), list(L.NECK)

GROUPS = ("approach_blind_search", "approach_seen", "pick", "held", "carry_blind_search", "carry_box_seen", "place")
# steps, d_legs, d_neck, d_mouth, |a_s| legs, |a_t| legs, speed, |yaw|, tilt, z, falls, d_mean
acc = {g: torch.zeros(12, device=DEV) for g in GROUPS}
cols = actor_columns(env)
BINS = (0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 9.0)
# per target and distance bin: n, sum |err|^2, sum t (3), sum t^2 (3), sum dist err^2, sum bearing err^2 (deg)
loc = {k: torch.zeros(len(BINS) - 1, 10, device=DEV) for k in ("block", "box")}
J0 = L.OBS["joint_pos"][0]
neck = {g: torch.zeros(4, device=DEV) for g in GROUPS}  # mean neck joint offsets (rad) per group
cls = torch.zeros(4, device=DEV)  # steps, phase right, searching right, blind right
obs, _ = env.reset(seed=1)
over = torch.zeros(N, dtype=torch.bool, device=DEV)
done = torch.ones(N, dtype=torch.bool, device=DEV)
last = {"mode": None, "search": None}
with torch.no_grad():
    for k in range(env.max_episode_length):
        mode, search = c.mode.clone(), c.searching.clone()
        masks = {"approach_blind_search": (mode == M.BEAK_APPROACH) & search,
                 "approach_seen": (mode == M.BEAK_APPROACH) & ~search, "pick": mode == M.BEAK_PICK,
                 "held": mode == M.BEAK_HELD, "carry_blind_search": (mode == M.BEAK_CARRY) & search,
                 "carry_box_seen": (mode == M.BEAK_CARRY) & ~search, "place": mode == M.BEAK_PLACE}
        net.reset_state(state, done)
        depth = net.encode(env.scene["eye_depth"].data.depth)
        a_s, aux_s = net.step(depth, obs["actor"][:, :PROPRIO_LEN], state)
        tgt = aux_targets(c, task, obs["actor"], cols)
        live0 = ~over
        for key, sl, m in (("block", slice(3, 6), ((mode == M.BEAK_APPROACH) & ~search) | (mode == M.BEAK_PICK)),
                           ("box", slice(6, 9), (mode == M.BEAK_CARRY) & ~search)):
            t3, e = tgt[:, sl] / 5, (aux_s[:, sl] - tgt[:, sl]) / 5
            dist = t3.norm(dim=-1)
            for b in range(len(BINS) - 1):
                mb = m & live0 & (dist >= BINS[b]) & (dist < BINS[b + 1])
                f = mb.float().unsqueeze(1)
                p3 = aux_s[:, sl] / 5
                d_err = (p3.norm(dim=-1) - dist).pow(2)
                ang = torch.atan2(p3[:, 1], p3[:, 0]) - torch.atan2(t3[:, 1], t3[:, 0])
                b_err = torch.rad2deg(torch.atan2(torch.sin(ang), torch.cos(ang))).pow(2)
                loc[key][b] += torch.cat([mb.float().sum().view(1), (e.pow(2).sum(-1) * mb).sum().view(1),
                                          (t3 * f).sum(0), (t3.pow(2) * f).sum(0),
                                          (d_err * mb).sum().view(1), (b_err * mb).sum().view(1)])
        cls += torch.stack([live0.float().sum(),
                            ((aux_s[:, 9:15].argmax(-1) == tgt[:, 9:15].argmax(-1)) & live0).float().sum(),
                            (((aux_s[:, 15] > 0.5) == (tgt[:, 15] > 0.5)) & live0).float().sum(),
                            (((aux_s[:, 16] > 0.5) == (tgt[:, 16] > 0.5)) & live0).float().sum()])
        a_t = teacher(env, obs, done)
        d = (a_s - a_t).abs()
        live = ~over
        if k == env.max_episode_length - 1:
            last = {"mode": mode[live].cpu(), "search": search[live].cpu()}
        jp_neck = obs["actor"][:, [J0 + j for j in NECK]]
        obs, _, terminated, timeout, _ = env.step(a_t if DRIVE == "teacher" else a_s)
        done = terminated | timeout
        v = robot.data.root_link_lin_vel_b[:, :2].norm(dim=-1)
        wz = robot.data.root_link_ang_vel_b[:, 2].abs()
        g = robot.data.projected_gravity_b
        tilt = torch.acos((-g[:, 2]).clamp(-1, 1))
        z = robot.data.root_link_pos_w[:, 2]
        vals = torch.stack([torch.ones(N, device=DEV), d[:, LEGS].mean(-1), d[:, NECK].mean(-1), d[:, L.MOUTH],
                            a_s[:, LEGS].abs().mean(-1), a_t[:, LEGS].abs().mean(-1), v, wz, tilt, z,
                            terminated.float(), d.mean(-1)], dim=1)
        for name, m in masks.items():
            acc[name] += (vals * (m & live).unsqueeze(1)).sum(0)
            neck[name] += (jp_neck * (m & live).unsqueeze(1)).sum(0)
        over |= done

out = {"student": ST, "wide_prob": WP, "envs": N, "driver": DRIVE}
for name, a in acc.items():
    s = a[0].item()
    if not s:
        out[name] = {"s_per_env": 0}
        continue
    out[name] = {"s_per_env": round(s * dt / N, 2), "diff_mean": round(a[11].item() / s, 3),
                 "diff_legs": round(a[1].item() / s, 3), "diff_neck": round(a[2].item() / s, 3),
                 "diff_mouth": round(a[3].item() / s, 3), "abs_legs_student": round(a[4].item() / s, 3),
                 "abs_legs_teacher": round(a[5].item() / s, 3), "speed_cm_s": round(100 * a[6].item() / s, 1),
                 "yaw_abs": round(a[7].item() / s, 2), "tilt_deg": round(math.degrees(a[8].item() / s), 1),
                 "z_cm": round(100 * a[9].item() / s, 1), "falls_per_min": round(a[10].item() / (s * dt / 60), 2),
                 "neck_deg": [round(math.degrees(x), 1) for x in (neck[name] / s).tolist()]}
names = {M.BEAK_APPROACH: "approach", M.BEAK_PICK: "pick", M.BEAK_HELD: "held", M.BEAK_CARRY: "carry",
         M.BEAK_PLACE: "place", M.BEAK_DONE: "done"}
if last["mode"] is not None and len(last["mode"]):
    end = {}
    for m, s in zip(last["mode"].tolist(), last["search"].tolist(), strict=True):
        key = names.get(m, str(m)) + ("_searching" if s else "")
        end[key] = end.get(key, 0) + 1
    out["unfinished_at_30s"] = {"count": len(last["mode"]), **end}
for key, t in loc.items():
    rows = {}
    for b in range(len(BINS) - 1):
        n_, se, s1, s2 = t[b, 0].item(), t[b, 1].item(), t[b, 2:5], t[b, 5:8]
        if n_ < 50:
            continue
        spread = (s2 / n_ - (s1 / n_).pow(2)).clamp_min(0).sum().sqrt().item()
        rows[f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}m"] = {"steps": int(n_), "rms_err_cm": round(100 * math.sqrt(se / n_), 1),
                                                    "spread_cm": round(100 * spread, 1),
                                                    "dist_err_cm": round(100 * math.sqrt(t[b, 8].item() / n_), 1),
                                                    "bearing_err_deg": round(math.sqrt(t[b, 9].item() / n_), 1)}
    tot = t.sum(0)
    if tot[0] > 0:
        n_ = tot[0].item()
        rows["all"] = {"steps": int(n_), "rms_err_cm": round(100 * math.sqrt(tot[1].item() / n_), 1),
                       "spread_cm": round(100 * (tot[5:8] / n_ - (tot[2:5] / n_).pow(2)).clamp_min(0).sum().sqrt().item(), 1)}
    out[f"aux_{key}"] = rows
out["aux_right_pct"] = {k: round(100 * cls[i].item() / cls[0].item(), 1)
                        for i, k in ((1, "phase"), (2, "searching"), (3, "blind"))}
print("RESULT", json.dumps(out, ensure_ascii=False), flush=True)
