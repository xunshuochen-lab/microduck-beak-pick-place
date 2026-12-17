"""Fine-tune a distilled vision student with PPO, on the teacher's own task reward (2026-12-16).

DAgger flattened out (wide_s2c: wide 84%, old 90%; the teacher 91.5 / 99): what was left went wrong after the
grasp (slow picking, dropped blocks), in states where the teacher's labels for the student are poor. A reward
does not need the teacher to be right there.

    uv run python scripts/finetune_beak_student.py --student logs/rsl_rl/beak_student/<run>/student_final.pt \
        --teacher logs/rsl_rl/beak_place/<run>/model_2998.pt --name wide_rl1

  - The student acts alone, from its camera and proprioception as before, with Gaussian noise of a fixed size
    (--std) on its actions. Reward, terminations and randomization are the teacher's task, unchanged.
  - Trained: the student's memory and heads (temporal convolutions, action and aux head; 0.46 of 0.60 M
    parameters). Its per-frame encoder (depth CNN, proprioception) is frozen, so the frame features are
    computed once while collecting and kept (150 steps x 128 numbers per env) instead of the depth images: an
    update costs a fraction of a DAgger update and every env is in every epoch.
  - The critic is the teacher's (privileged observations, the same reward), from --teacher, and trains alone
    for --critic-iterations before the student changes: the student is not the teacher and acts with less noise.
  - The teacher still labels every step. --bc weighs the DAgger loss as a leash on the student (to --bc-end by
    the last iteration); the aux loss stays (--aux).
  - PPO as rsl_rl's (clipped surrogate, GAE, time-outs bootstrapped, LR adapted to --desired-kl), over
    sequences: the means are recomputed by the temporal convolutions over each env's last 126 + --steps frames
    and only the --steps new ones count. After an update the rollout's memory is rebuilt with the new weights
    (BeakStudent.refresh_state). `replay error` (printed) is how far the recomputed means of the first
    minibatch are from the ones acted on: it has to be ~0.
  - --knock: now and then a held block is taken out of the beak and falls in front of the duck
    (mdp.knock_beak_block). A student that rarely drops the block rarely practises picking it up a second
    time, and that is what it does worst: of the 21 episodes in 512 that wide_rl1 left unfinished, 18 came after a drop.
  - --relook-steps: while training, a PICK that has not seen the block for that long goes back to APPROACH
    (BeakPickCommandCfg.pick_blind_steps): the teacher's label and the reward then say "stand up and look
    again", which a student can follow; "reach for it" (the teacher knows where it is) it cannot. The
    evaluation (beak_eval.py) keeps the task as it was.
A continued run: --student <run>/student_N.pt --critic <run>/critic_N.pt --critic-iterations 0.
"""

import argparse
import math
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import make_cfg

from mjlab_microduck.beak_student import (
    PROPRIO_LEN,
    WIDE_TASKS,
    BeakStudent,
    Critic,
    FrameRing,
    Teacher,
    actor_columns,
    aux_targets,
    gae,
    gaussian_log_prob,
)
from mjlab_microduck.tasks import mdp


def ramp(start: float, end: float | None, it: int, first: int, last: int) -> float:
    """`start` until iteration `first`, then linear to `end` at `last` (end None: constant)."""
    if end is None or it <= first:
        return start
    return start + (end - start) * min(1.0, (it - first) / max(1, last - first))


def adapt_lr(lr: float, kl: float, desired: float, low: float, high: float) -> float:
    """rsl_rl's adaptive schedule: the step shrinks when an update moved the policy too far."""
    if desired <= 0.0:
        return lr
    if kl > 2.0 * desired:
        return max(low, lr / 1.5)
    if kl < 0.5 * desired:
        return min(high, lr * 1.5)
    return lr


def ppo_losses(mean: torch.Tensor, action: torch.Tensor, old_mean: torch.Tensor, adv: torch.Tensor,
               std: float, clip: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clipped surrogate (to minimize), KL(old || new) and the clipped share, for a Gaussian of fixed std."""
    ratio = (gaussian_log_prob(action, mean, std) - gaussian_log_prob(action, old_mean, std)).exp()
    surrogate = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
    kl = 0.5 * (((mean - old_mean) / std) ** 2).sum(-1).mean()
    return surrogate, kl, ((ratio - 1.0).abs() > clip).float().mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True, help="the distilled student to start from")
    p.add_argument("--teacher", required=True, help="its teacher: labels, and the critic to start from")
    p.add_argument("--critic", default=None, help="critic_N.pt of an earlier fine-tuning run (default: the teacher's)")
    p.add_argument("--name", default="student_rl")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--steps", type=int, default=24, help="env steps per iteration")
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--wide-prob", type=float, default=0.7, help="share of wide episodes")
    p.add_argument("--held", type=float, default=0.1, help="share of episodes starting with the block in the beak")
    p.add_argument("--knock", type=float, default=0.0,
                   help="chance that a held block is knocked out of the beak, each time an env is asked")
    p.add_argument("--knock-seconds", type=float, nargs=2, default=(1.0, 4.0), help="... every so many seconds")
    p.add_argument("--relook-steps", type=int, default=0,
                   help="PICK goes back to APPROACH when the block was out of view for so many steps (50 a second; 0: never)")
    p.add_argument("--std", type=float, default=0.1, help="action noise [rad]")
    p.add_argument("--std-end", type=float, default=None, help="action noise by the last iteration (default: --std)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-6, help="the student's first LR")
    p.add_argument("--lr-min", type=float, default=1e-7)
    p.add_argument("--lr-max", type=float, default=1e-4)
    p.add_argument("--desired-kl", type=float, default=0.01, help="0: the LR stays --lr")
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--critic-iterations", type=int, default=30, help="iterations of critic training before the student's")
    p.add_argument("--bc", type=float, default=0.1, help="weight of the teacher's labels (DAgger loss)")
    p.add_argument("--bc-end", type=float, default=None, help="its weight by the last iteration (default: --bc)")
    p.add_argument("--aux", type=float, default=1.0, help="weight of the aux loss")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=100)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev, n, T = "cuda:0", a.num_envs, a.steps

    task = torch.load(a.student, map_location="cpu", weights_only=False).get("task", "wide_turn")
    net = BeakStudent.load(a.student, dev).eval()
    assert net.cfg.vision and net.cfg.dilations, "a student with a camera and a memory"
    cfg = make_cfg(task, True, n, a.seed, near_prob=0.2, wide_prob=a.wide_prob if task in WIDE_TASKS else None)
    cfg.events["reset_block"].params["held_prob"] = a.held
    cfg.episode_length_s = a.episode_seconds
    if a.knock > 0:
        cfg.events["knock_block"] = EventTermCfg(func=mdp.knock_beak_block, mode="interval",
                                                 interval_range_s=tuple(a.knock_seconds), params={"prob": a.knock})
    if a.relook_steps > 0:
        cfg.commands["beak"] = replace(cfg.commands["beak"], pick_blind_steps=a.relook_steps)
    env = ManagerBasedRlEnv(cfg, device=dev)
    teacher, critic = Teacher(a.teacher, dev), Critic(a.critic or a.teacher, dev)

    net.requires_grad_(False)
    params = net.memory_parameters()
    for x in params:
        x.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=a.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    lr = a.lr

    W = net.receptive_field - 1 + T  # frames a minibatch needs per env: the memory of the first new step
    ring = FrameRing(n, W, net.cfg.channels, dev)

    obs, _ = env.reset(seed=a.seed)
    assert teacher.mean.shape[1] == obs["actor"].shape[1], f"the teacher does not fit the student's task ({task})"
    assert critic.mean.shape[1] == obs["critic"].shape[1], "the critic does not fit the task"
    cmd = env.command_manager.get_term("beak")
    cols = actor_columns(env) if task in WIDE_TASKS else None
    wide = task in WIDE_TASKS
    age = torch.zeros(n, dtype=torch.long, device=dev)
    state = net.init_state(n, dev)
    print(f"student {a.student}: {sum(x.numel() for x in params) / 1e6:.2f} M of "
          f"{sum(x.numel() for x in net.parameters()) / 1e6:.2f} M parameters trained, {n} envs x {T} steps, "
          f"window {W}, noise {a.std:g} -> {a.std if a.std_end is None else a.std_end:g}, "
          f"bc {a.bc:g} -> {a.bc if a.bc_end is None else a.bc_end:g}, critic alone for {a.critic_iterations} its, "
          + (f"a held block knocked out with chance {a.knock:g} every {a.knock_seconds[0]:g}-{a.knock_seconds[1]:g} s, "
             if a.knock > 0 else "") + (f"look again after {a.relook_steps} blind steps of PICK, " if a.relook_steps else "")
          + f"episodes {cfg.episode_length_s:g} s", flush=True)

    out = Path("logs/rsl_rl/beak_student") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{a.name}"
    out.mkdir(parents=True)
    log = SummaryWriter(str(out))

    def mean_action() -> torch.Tensor:
        """The student's action for `obs`; its frame goes into the ring."""
        h = net.frames(net.encode(env.scene["eye_depth"].data.depth), obs["actor"][:, :PROPRIO_LEN])
        ring.push(h, age)
        return net.step_frames(h, state)[0]

    def after_step(done: torch.Tensor) -> None:
        nonlocal age
        age = torch.where(done, 0, age + 1)
        net.reset_state(state, done)

    with torch.no_grad():  # the first update needs a full memory behind its first step
        for _ in range(W - T):
            action = mean_action()
            obs, _, terminated, timeout, _ = env.step(action + a.std * torch.randn_like(action))
            after_step(terminated | timeout)

    actions = torch.zeros(T, n, net.cfg.n_actions, device=dev)
    means, labels = torch.zeros_like(actions), torch.zeros_like(actions)
    aux_t = torch.zeros(T, n, net.cfg.n_aux, device=dev)
    critic_obs = torch.zeros(T, n, obs["critic"].shape[1], device=dev)
    rewards, values = torch.zeros(T, n, device=dev), torch.zeros(T, n, device=dev)
    dones = torch.zeros(T, n, dtype=torch.bool, device=dev)

    stages = ("grasped", "carried") if "carried" in cmd.metrics else ("grasped",)
    keys = ("success", *stages, "fell", "drops", "return", "seconds", "episodes")
    mode_names = ("approach", "pick", "held", "carry", "place", "done")[:3 + 3 * ("carried" in cmd.metrics)]
    mode_steps = torch.zeros(len(mode_names), device=dev)
    groups = ("all", "wide", "old", "held") if wide else ("all",)
    stats = {g: dict.fromkeys(keys, 0.0) for g in groups}
    run = dict.fromkeys(("reward", "value_loss", "explained", "surrogate", "kl", "clipped", "bc", "aux", "diff",
                         "replay", "updates", "student_updates", "its"), 0.0)
    ep_return = torch.zeros(n, device=dev)
    t0 = time.time()
    for it in range(a.iterations):
        std = ramp(a.std, a.std_end, it, a.critic_iterations, a.iterations - 1)
        bc_w = ramp(a.bc, a.bc_end, it, a.critic_iterations, a.iterations - 1)
        with torch.no_grad():
            for t in range(T):
                mean = mean_action()
                action = mean + std * torch.randn_like(mean)
                value = critic(obs["critic"])
                actions[t], means[t], values[t], critic_obs[t] = action, mean, value, obs["critic"]
                labels[t] = teacher(obs["actor"])
                aux_t[t] = aux_targets(cmd, task, obs["actor"], cols)
                reached = {k: cmd.metrics[k].clone() for k in ("success", *stages, "drops")}
                mode_steps += torch.bincount(cmd.mode, minlength=len(mode_names))
                seconds = env.episode_length_buf.float() * env.step_dt
                if wide:
                    held0, wide0 = cmd.held_start.clone(), cmd.wide_start.clone()
                obs, reward, terminated, timeout, _ = env.step(action)
                reward = torch.nan_to_num(reward)
                done = terminated | timeout
                ep_return += reward
                rewards[t] = reward + a.gamma * value * timeout  # a time-out is not the end of the task
                dones[t] = done
                masks = {"all": done}
                if wide:
                    masks |= {"wide": done & wide0 & ~held0, "old": done & ~wide0 & ~held0, "held": done & held0}
                for g, m in masks.items():
                    s = stats[g]
                    for k, v in reached.items():
                        s[k] += v[m].sum().item()
                    s["fell"] += (terminated & m).sum().item()
                    s["return"] += ep_return[m].sum().item()
                    s["seconds"] += seconds[m].sum().item()
                    s["episodes"] += m.sum().item()
                ep_return = torch.where(done, 0.0, ep_return)
                after_step(done)
            returns, adv = gae(rewards, values, critic(obs["critic"]), dones, a.gamma, a.lam)
            run["explained"] += (1.0 - (returns - values).var() / returns.var().clamp_min(1e-8)).item()
            run["reward"] += (rewards.sum() / (T * n)).item()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            # (n, T, ...) as the ring's sequences are; their last T frames are this rollout's
            b_act, b_mean, b_label, b_aux = (x.transpose(0, 1) for x in (actions, means, labels, aux_t))
            b_cobs, b_ret, b_adv = (x.transpose(0, 1) for x in (critic_obs, returns, adv))
            run["diff"] += (b_mean - b_label).abs().mean().item()

        train_student = it >= a.critic_iterations
        fresh = True  # nothing has changed since the rollout: the first minibatch replays it
        for _ in range(a.epochs):
            for rows in torch.randperm(n, device=dev).split(math.ceil(n / a.minibatches)):
                value_loss = ((critic(b_cobs[rows]) - b_ret[rows]) ** 2).mean()
                critic_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                run["value_loss"] += value_loss.item()
                run["updates"] += 1
                if not (train_student or fresh):
                    continue
                with torch.set_grad_enabled(train_student):
                    mean, aux = (x[:, -T:] for x in net.memory(*ring.sequences(rows)))
                if fresh:
                    run["replay"] = max(run["replay"], (mean - b_mean[rows]).abs().max().item())
                if train_student:
                    surrogate, kl, clipped = ppo_losses(mean, b_act[rows], b_mean[rows], b_adv[rows], std, a.clip)
                    bc = torch.nn.functional.smooth_l1_loss(mean, b_label[rows], beta=0.1, reduction="none").sum(-1).mean()
                    aux_loss = torch.nn.functional.smooth_l1_loss(aux, b_aux[rows])
                    if not fresh:  # the first minibatch has moved nothing yet
                        lr = adapt_lr(lr, kl.item(), a.desired_kl, a.lr_min, a.lr_max)
                    for group in opt.param_groups:
                        group["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    (surrogate + bc_w * bc + a.aux * aux_loss).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    for k, v in (("surrogate", surrogate), ("kl", kl), ("clipped", clipped), ("bc", bc), ("aux", aux_loss)):
                        run[k] += v.item()
                    run["student_updates"] += 1
                fresh = False
        if train_student:  # the rollout goes on with the new weights: so must its memory of the last frames
            net.refresh_state(state, *ring.sequences(torch.arange(n, device=dev)), age)
        run["its"] += 1

        if (it + 1) % a.log_every == 0:
            its, ups = run["its"], max(1.0, run["updates"])
            student_ups = max(1.0, run["student_updates"])
            scalars = {
                "rl/reward_per_step": run["reward"] / its, "rl/explained_variance": run["explained"] / its,
                "rl/value_loss": run["value_loss"] / ups, "rl/surrogate": run["surrogate"] / student_ups,
                "rl/kl": run["kl"] / student_ups, "rl/clipped": run["clipped"] / student_ups, "rl/lr": lr,
                "rl/std": std, "rl/bc_weight": bc_w, "rl/replay_error": run["replay"],
                "loss/bc": run["bc"] / student_ups, "loss/aux": run["aux"] / student_ups,
                "loss/action_diff": run["diff"] / its,
            }
            parts = []
            for g, s in stats.items():
                tag = "student" if g == "all" else f"student_{g}"
                scalars[f"episodes/{g}"] = s["episodes"]
                if not s["episodes"]:
                    continue
                rates = {k: 100 * s[k] / s["episodes"] for k in ("success", *stages, "fell")}
                for k, v in rates.items():
                    scalars[f"{tag}/{k}"] = v
                for k in ("drops", "return", "seconds"):
                    scalars[f"{tag}/{k}"] = s[k] / s["episodes"]
                if g == "all":
                    parts.append(f"{int(s['episodes'])} episodes: " + " ".join(f"{k} {v:.0f}%" for k, v in rates.items())
                                 + f" drops {s['drops'] / s['episodes']:.2f} return {s['return'] / s['episodes']:.0f} "
                                 f"{s['seconds'] / s['episodes']:.1f} s")
                else:
                    parts.append(f"{g} {rates['success']:.0f}%")
            scalars["student/knocks"] = getattr(env, "_beak_knocks", 0) / max(1.0, stats["all"]["episodes"])
            env._beak_knocks = 0
            scalars["student/relooks"] = getattr(cmd, "relooks", 0) / max(1.0, stats["all"]["episodes"])
            cmd.relooks = 0
            share = (100 * mode_steps / mode_steps.sum().clamp_min(1.0)).tolist()
            scalars |= {f"modes/{k}": v for k, v in zip(mode_names, share, strict=True)}
            parts.append("time " + " ".join(f"{k} {v:.0f}%" for k, v in zip(mode_names, share, strict=True)))
            mode_steps.zero_()
            for k, v in scalars.items():
                log.add_scalar(k, v, it)
            el = time.time() - t0
            print(f"it {it + 1}/{a.iterations} {'student' if train_student else 'critic only'} | "
                  f"reward {scalars['rl/reward_per_step']:.3f} value loss {scalars['rl/value_loss']:.2f} "
                  f"explained {scalars['rl/explained_variance']:.2f} | kl {scalars['rl/kl']:.4f} "
                  f"clipped {100 * scalars['rl/clipped']:.0f}% lr {lr:.2g} bc {scalars['loss/bc']:.3f} "
                  f"aux {scalars['loss/aux']:.4f} diff {scalars['loss/action_diff']:.3f} "
                  f"replay error {run['replay']:.1e} | " + " | ".join(parts) + f" | {el / (it + 1):.2f} s/it, "
                  f"torch peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
                  f"ETA {el / (it + 1) * (a.iterations - it - 1) / 60:.0f} min"
                  + (f", knocked {scalars['student/knocks']:.2f} per episode" if a.knock > 0 else "")
                  + (f", told to look again {scalars['student/relooks']:.2f}" if a.relook_steps > 0 else ""), flush=True)
            stats = {g: dict.fromkeys(keys, 0.0) for g in groups}
            run = dict.fromkeys(run, 0.0)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iterations:
            tag = "final" if it + 1 == a.iterations else str(it + 1)
            net.save(out / f"student_{tag}.pt", teacher=a.teacher, task=task, iteration=it + 1, finetuned_from=a.student)
            critic.save(out / f"critic_{tag}.pt", iteration=it + 1)
    print("saved", out / "student_final.pt", flush=True)


if __name__ == "__main__":
    main()
