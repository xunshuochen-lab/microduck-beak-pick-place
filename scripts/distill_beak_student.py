"""Distil a beak teacher into the vision student (beak_student.py), DAgger style.

The student drives (after a short warm-up in which the teacher does part of the envs),
the teacher labels every state the student gets into, and the student is regressed onto
those labels over whole sequences, so its temporal convolution learns what to remember.

    uv run python scripts/distill_beak_student.py --teacher logs/rsl_rl/beak_pick/<run>/model_1499.pt
    uv run python scripts/distill_beak_student.py --task place --teacher logs/rsl_rl/beak_place/<run>/model_1499.pt
Ablations: --no-memory (single frames), --blind (no camera).

Round 2 (wide teacher, 2026-12-16), after round 1 (place_s1) failed: its own data was 90% walking,
and the teacher labels badly where the student drifts (takeover tests). So:
  --bc-iterations N   the teacher drives every env for the first N iterations (imitation warm-up);
  --gate 0.2,0.35,0.5,off   then the student drives and the teacher takes over an env for
                      --gate-hold steps whenever their actions differ by more than the threshold
                      (mean over the joints); the thresholds are equal stages of the rest, "off" =
                      the student alone. The student's memory runs on in either case;
  --held P            share of episodes starting with the block in the beak (more carrying data).
    uv run python scripts/distill_beak_student.py --task wide_turn --teacher logs/rsl_rl/beak_place/<run>/model_2998.pt \
        --bc-iterations 100 --gate 0.2,0.35,0.5,off --held 0.2 --batches 18 --iterations 600 --name wide_s2
Wide tasks keep depth to 1.2 m as float16 (StudentCfg.depth "f16"): 2 bytes per pixel in the history.

Round 2 collapsed once the student drove alone ("off"): it drifted into a search pose the teacher labels
badly, at an LR already annealed to 1/7. The continuation (round 2b) adds:
  --lr-hold F         constant LR for the first share F of training, then cosine to --lr-min;
  --teacher-envs P    with --gate: share of the envs whose episodes the teacher always drives whole, to
                      the end (clean demonstrations; not counted as the student's, logged as
                      teacher_demo/*). Fixed envs, not a share of new episodes: the teacher's episodes
                      end in 5-7 s and a stuck student's last 20, so a share of episodes would be ~10%
                      of the steps;
  --save-every N      checkpoints to compare afterwards.
loss/action_student_drove is the label error on the steps the student itself drove: the number to watch.
    uv run python scripts/distill_beak_student.py --task wide_turn --teacher logs/rsl_rl/beak_place/<run>/model_2998.pt \
        --init logs/rsl_rl/beak_student/<wide_s2>/student_250.pt --gate 0.6,0.8,1.2,off --gate-hold 20 \
        --teacher-envs 0.25 --lr 3e-4 --lr-hold 0.7 --lr-min 2.5e-5 --episode-seconds 20 --held 0.2 \
        --batches 18 --iterations 600 --save-every 100 --name wide_s2b
"""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import make_cfg

from mjlab_microduck.beak_student import (
    MAX_DEPTH,
    N_AUX,
    PROPRIO_LEN,
    WIDE_MAX_DEPTH,
    WIDE_TASKS,
    BeakStudent,
    StudentCfg,
    Teacher,
    actor_columns,
    aux_targets,
    takeover,
)


def gate_stages(spec: str | None, start: int, iterations: int) -> list[tuple[int, float]]:
    """Thresholds "0.2,0.35,off" -> [(first iteration, threshold), ...], equal stages from `start` on."""
    if not spec:
        return []
    values = [float("inf") if v.strip() == "off" else float(v) for v in spec.split(",")]
    span = (iterations - start) / len(values)
    return [(start + round(i * span), v) for i, v in enumerate(values)]


def lr_factor(it: int, iterations: int, hold: float, floor: float) -> float:
    """LR multiplier after `it` updates: 1 for the first share `hold` of training, then a cosine down to
    `floor` at the end. hold = 0 is torch's CosineAnnealingLR(iterations, eta_min=floor * lr)."""
    start = round(hold * iterations)
    if it < start:
        return 1.0
    x = min(1.0, (it - start) / max(1, iterations - start))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * x))


def who_drives(student: torch.Tensor, teacher: torch.Tensor, hold: torch.Tensor, driven: torch.Tensor,
               threshold: float, hold_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """With --gate: the teacher drives everywhere in the warm-up (threshold 0), else its whole demonstration
    episodes (`driven`) and the takeovers. Returns (teacher drives, new takeover hold)."""
    if threshold == 0.0:
        return torch.ones_like(driven), torch.zeros_like(hold)
    by, hold = takeover(student, teacher, hold, threshold, hold_steps)
    return by | driven, hold


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=("pick", "place", *WIDE_TASKS), default="pick")
    p.add_argument("--teacher", required=True)
    p.add_argument("--episode-seconds", type=float, default=None,
                   help="shorter episodes waste fewer steps standing after success (default: 8 s with the box; "
                        "the wide tasks end 2 s after success anyway)")
    p.add_argument("--name", default="student")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--steps", type=int, default=24, help="env steps per iteration")
    p.add_argument("--window", type=int, default=240, help="steps of history kept per env")
    p.add_argument("--batch-envs", type=int, default=48, help="sequences per minibatch")
    p.add_argument("--batches", type=int, default=6, help="minibatches per iteration")
    p.add_argument("--chunk-envs", type=int, default=16, help="sequences per backward pass (memory)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-hold", type=float, default=0.0, help="share of training at constant LR before the cosine")
    p.add_argument("--lr-min", type=float, default=None, help="LR at the end (default: lr / 20)")
    p.add_argument("--teacher-until", type=float, default=0.15,
                   help="share of training with teacher-driven envs (round 1 schedule; ignored with --gate)")
    p.add_argument("--bc-iterations", type=int, default=0, help="the teacher drives every env (with --gate)")
    p.add_argument("--gate", default=None, help='takeover thresholds after the warm-up, e.g. "0.2,0.35,0.5,off"')
    p.add_argument("--gate-hold", type=int, default=50, help="steps the teacher drives after a takeover")
    p.add_argument("--teacher-envs", type=float, default=0.0,
                   help="with --gate, after the warm-up: share of envs whose episodes the teacher drives whole")
    p.add_argument("--held", type=float, default=0.0, help="share of episodes starting with the block in the beak")
    p.add_argument("--wide-prob", type=float, default=None, help="wide tasks: share of wide episodes (default: as trained)")
    p.add_argument("--noise", type=float, default=0.05, help="action noise while collecting [rad]")
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20, help="iterations per printed line")
    p.add_argument("--init", default=None, help="start from this student's weights (same network; new optimizer)")
    p.add_argument("--save-every", type=int, default=250, help="iterations per checkpoint")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev, n, win = "cuda:0", a.num_envs, a.window
    wide = a.task in WIDE_TASKS
    gates = gate_stages(a.gate, a.bc_iterations, a.iterations)
    assert gates or not a.teacher_envs, "--teacher-envs needs --gate (round 1 has --teacher-until)"

    def teacher_share_at(it: int) -> float:  # round 1: share of new episodes the teacher drives whole
        return max(0.0, 1.0 - it / max(1.0, a.teacher_until * a.iterations))

    cfg = make_cfg(a.task, not a.blind, n, a.seed, near_prob=0.2, wide_prob=a.wide_prob)
    cfg.events["reset_block"].params["held_prob"] = a.held
    seconds = a.episode_seconds or (8.0 if a.task == "place" else None)
    if seconds:
        cfg.episode_length_s = seconds
    env = ManagerBasedRlEnv(cfg, device=dev)
    teacher = Teacher(a.teacher, dev)
    net = BeakStudent(StudentCfg(vision=not a.blind, n_aux=N_AUX[a.task],
                                 depth="f16" if wide else "u8", max_depth=WIDE_MAX_DEPTH if wide else MAX_DEPTH,
                                 **({"dilations": ()} if a.no_memory else {}))).to(dev)
    net.proprio_mean.copy_(teacher.mean[0, :PROPRIO_LEN])
    net.proprio_std.copy_(teacher.std[0, :PROPRIO_LEN] + 1e-2)
    if a.init:
        src = BeakStudent.load(a.init, dev)
        assert src.cfg == net.cfg, f"--init is another network: {src.cfg} != {net.cfg}"
        net.load_state_dict(src.state_dict())
        print("weights from", a.init, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    floor = (a.lr_min if a.lr_min is not None else a.lr * 0.05) / a.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, a.iterations, a.lr_hold, floor))
    print(f"student: {sum(x.numel() for x in net.parameters()) / 1e6:.2f} M parameters, "
          f"memory {net.receptive_field * env.step_dt:.2f} s, depth {net.cfg.depth} to {net.cfg.max_depth} m, "
          f"episodes {cfg.episode_length_s:g} s, lr {a.lr:g} constant for {round(a.lr_hold * a.iterations)} its, "
          f"then cosine to {a.lr * floor:.2g}"
          + (f", imitation {a.bc_iterations} its, then takeover thresholds {gates} (hold {a.gate_hold} steps), "
             f"the teacher drives {round(a.teacher_envs * n)} of {n} envs" if gates else ""), flush=True)

    out = Path("logs/rsl_rl/beak_student") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{a.name}"
    out.mkdir(parents=True)
    log = SummaryWriter(str(out))

    # History ring, shared write position. Depth 1024 envs x 240 steps = 1 GB as uint8, 2 GB as float16.
    depth_dtype = torch.float16 if net.cfg.depth == "f16" else torch.uint8
    depth_h = None if a.blind else torch.zeros(n, win, 64, 64, dtype=depth_dtype, device=dev)
    prop_h = torch.zeros(n, win, PROPRIO_LEN, device=dev)
    label_h = torch.zeros(n, win, net.cfg.n_actions, device=dev)
    aux_h = torch.zeros(n, win, net.cfg.n_aux, device=dev)
    age_h = torch.zeros(n, win, dtype=torch.long, device=dev)
    by_h = torch.zeros(n, win, dtype=torch.bool, device=dev)  # the teacher drove that step
    pos = filled = 0

    obs, _ = env.reset(seed=a.seed)
    assert teacher.mean.shape[1] == obs["actor"].shape[1], f"the teacher does not fit --task {a.task}"
    cmd = env.command_manager.get_term("beak")
    cols = actor_columns(env) if wide else None
    age = torch.zeros(n, dtype=torch.long, device=dev)
    state = net.init_state(n, dev)
    demo = torch.arange(n, device=dev) < round(a.teacher_envs * n)  # --teacher-envs: always the teacher's

    def next_driven(it: int) -> torch.Tensor:  # who drives the episodes that start now, for the whole episode
        if gates:
            return torch.ones_like(demo) if it < a.bc_iterations else demo
        return torch.rand(n, device=dev) < teacher_share_at(it)

    driven = next_driven(0)  # by the teacher, for a whole episode
    hold = torch.zeros(n, dtype=torch.long, device=dev)    # takeover countdown (--gate)
    helped = driven.clone()  # the teacher drove at least once this episode
    stages = ("grasped", "carried") if a.task != "pick" else ("grasped",)
    keys = ("success", *stages, "fell", "episodes")
    tags = {"own": "student", "helped": "student_helped", "teacher": "teacher_demo"}
    stats = {who: dict.fromkeys(keys, 0.0) for who in tags}
    steps_by = dict.fromkeys(("teacher", "all", "takeover", "student_envs"), 0.0)
    t0, t_train = time.time(), 0.0
    for it in range(a.iterations):
        threshold = None
        if gates:
            threshold = 0.0 if it < a.bc_iterations else [v for s, v in gates if it >= s][-1]
        teacher_share = teacher_share_at(it)
        net.eval()
        with torch.no_grad():
            for _ in range(a.steps):
                priv, prop = obs["actor"], obs["actor"][:, :PROPRIO_LEN]
                depth = None if a.blind else net.encode(env.scene["eye_depth"].data.depth)
                label = teacher(priv)
                action, _ = net.step(depth, prop, state)
                k = pos % win
                if depth is not None:
                    depth_h[:, k] = depth
                prop_h[:, k], label_h[:, k], age_h[:, k] = prop, label, age
                aux_h[:, k] = aux_targets(cmd, a.task, priv, cols)
                pos, filled = pos + 1, min(filled + 1, win)
                if threshold is not None:
                    by_teacher, hold = who_drives(action, label, hold, driven, threshold, a.gate_hold)
                else:
                    by_teacher = driven
                by_h[:, k] = by_teacher
                helped |= by_teacher
                steps_by["teacher"] += by_teacher.sum().item()
                steps_by["all"] += n
                steps_by["takeover"] += (by_teacher & ~driven).sum().item()
                steps_by["student_envs"] += (~driven).sum().item()
                action = torch.where(by_teacher.unsqueeze(-1), label, action)
                reached = {k: cmd.metrics[k].clone() for k in ("success", *stages)}
                obs, _, terminated, timeout, _ = env.step(action + a.noise * torch.randn_like(action))
                done = terminated | timeout
                groups = (("own", done & ~helped), ("helped", done & helped & ~driven), ("teacher", done & driven))
                for who, mask in groups:
                    if threshold == 0.0 and who == "helped":
                        continue  # warm-up episodes are the teacher's, not the student's
                    for key, v in reached.items():
                        stats[who][key] += v[mask].sum().item()
                    stats[who]["fell"] += (terminated & mask).sum().item()
                    stats[who]["episodes"] += mask.sum().item()
                age = torch.where(done, 0, age + 1)
                net.reset_state(state, done)
                hold = torch.where(done, 0, hold)
                helped &= ~done
                driven = torch.where(done, next_driven(it), driven)
                helped |= driven

        torch.cuda.synchronize()
        t1 = time.time()
        net.train()
        order = (torch.arange(filled, device=dev) + pos - filled) % win  # oldest -> newest
        losses = []
        split = torch.zeros(2, 2, device=dev)  # action loss on steps [the student, the teacher] drove: [sum, count]
        t = torch.arange(filled, device=dev)

        def pick(h, rows, order=order):
            return h[rows][:, order]

        for _ in range(a.batches):
            ids = torch.randint(0, n, (a.batch_envs,), device=dev)
            # A step counts when its whole memory is in the window (or its episode began in it).
            ok_all = ((t >= net.receptive_field - 1) | (pick(age_h, ids) <= t)).float()
            denom = ok_all.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            act_sum = aux_sum = 0.0
            # Gradients of a few sequences at a time, summed: the same step, a third of the memory.
            for rows, ok in zip(ids.split(a.chunk_envs), ok_all.split(a.chunk_envs), strict=True):
                pred, aux = net(None if a.blind else pick(depth_h, rows), pick(prop_h, rows), pick(age_h, rows))
                err = torch.nn.functional.smooth_l1_loss(pred, pick(label_h, rows), beta=0.1, reduction="none").sum(-1)
                aux_err = torch.nn.functional.smooth_l1_loss(aux, pick(aux_h, rows), reduction="none").mean(-1)
                act_loss, aux_loss = (err * ok).sum() / denom, (aux_err * ok).sum() / denom
                (act_loss + aux_loss).backward()
                act_sum, aux_sum = act_sum + act_loss.item(), aux_sum + aux_loss.item()
                with torch.no_grad():
                    by = pick(by_h, rows).float()
                    for j, w in enumerate((ok * (1.0 - by), ok * by)):
                        split[j, 0] += (err * w).sum()
                        split[j, 1] += w.sum()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append((act_sum, aux_sum))
        sched.step()
        torch.cuda.synchronize()
        t_train += time.time() - t1

        al, xl = (sum(x[i] for x in losses) / len(losses) for i in (0, 1))
        own_l, teach_l = (split[:, 0] / split[:, 1].clamp_min(1.0)).tolist()
        log.add_scalar("loss/action", al, it)
        log.add_scalar("loss/aux", xl, it)
        log.add_scalar("loss/action_student_drove", own_l, it)
        log.add_scalar("loss/action_teacher_drove", teach_l, it)
        log.add_scalar("lr", sched.get_last_lr()[0], it)
        if (it + 1) % a.log_every == 0:
            parts = []
            for who, s in stats.items():
                log.add_scalar(f"episodes/{who}", s["episodes"], it)
                if not s["episodes"]:
                    continue
                rates = {k: 100 * s[k] / s["episodes"] for k in ("success", *stages, "fell")}
                for k, v in rates.items():
                    log.add_scalar(f"{tags[who]}/{k}", v, it)
                parts.append(f"{who} {int(s['episodes'])}: " + " ".join(f"{k} {v:.0f}%" for k, v in rates.items()))
            share = steps_by["teacher"] / max(steps_by["all"], 1.0)
            took = steps_by["takeover"] / max(steps_by["student_envs"], 1.0)
            log.add_scalar("teacher/steps_driven", share, it)
            log.add_scalar("teacher/takeover_share", took, it)
            if threshold is not None:
                log.add_scalar("teacher/threshold", min(threshold, 9.0), it)
            el = time.time() - t0
            if threshold is None:
                mode = f"teacher share {teacher_share:.2f}"
            else:
                mode = "imitation" if threshold == 0.0 else \
                    "student alone" if threshold == float("inf") else f"takeover above {threshold:g}"
            print(f"it {it + 1}/{a.iterations} action loss {al:.4f} (student drove {own_l:.4f}, teacher "
                  f"{teach_l:.4f}) aux {xl:.4f} lr {sched.get_last_lr()[0]:.2g} | " + " | ".join(parts) + " | "
                  f"{mode}, teacher drove {100 * share:.0f}% of steps ({100 * took:.0f}% takeovers in "
                  f"the student's episodes) | {el / (it + 1):.2f} s/it "
                  f"({t_train / el:.0%} updating), torch peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
                  f"ETA {el / (it + 1) * (a.iterations - it - 1) / 60:.0f} min", flush=True)
            stats = {who: dict.fromkeys(keys, 0.0) for who in stats}
            steps_by = dict.fromkeys(steps_by, 0.0)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iterations:
            net.save(out / ("student_final.pt" if it + 1 == a.iterations else f"student_{it + 1}.pt"),
                     teacher=a.teacher, task=a.task, iteration=it + 1)
    print("saved", out / "student_final.pt", flush=True)


if __name__ == "__main__":
    main()
