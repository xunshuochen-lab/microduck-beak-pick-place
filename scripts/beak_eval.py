"""Success rate of a beak teacher or student, one full episode per env.

    uv run python scripts/beak_eval.py --teacher logs/rsl_rl/beak_pick/<run>/model_1499.pt
    uv run python scripts/beak_eval.py --task place --teacher logs/rsl_rl/beak_place/<run>/model_1000.pt
    uv run python scripts/beak_eval.py --task wide --wide-prob 1 --teacher logs/rsl_rl/beak_place/<run>/model_2499.pt
    uv run python scripts/beak_eval.py --student logs/rsl_rl/beak_student/<run>/student_final.pt
"""

import argparse
import json

import torch
from mjlab.envs import ManagerBasedRlEnv

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.beak_student import PROPRIO_LEN, BeakStudent, Teacher
from mjlab_microduck.tasks.microduck_beak_pick_env_cfg import (
    BLOCK_STAGES,
    make_microduck_beak_pick_env_cfg,
)
from mjlab_microduck.tasks.microduck_beak_place_env_cfg import (
    BOX_STAGES,
    make_microduck_beak_place_env_cfg,
    make_microduck_beak_place_wide_env_cfg,
    make_microduck_beak_place_wide_turn_env_cfg,
)

TASKS = ("pick", "place", "wide", "wide_turn")


def final_placement(cfg, near_prob: float) -> None:
    """The last curriculum stage from the first step on, the whole chain from the start."""
    _, _, distance, bearing, yaw = BLOCK_STAGES[-1]
    cfg.events["reset_block"].params.update(
        near_prob=near_prob, distance=distance, max_bearing=bearing, max_yaw=yaw, held_prob=0.0)
    cfg.curriculum.pop("block_placement", None)
    if "reset_box" in cfg.events:
        _, _, _, distance, bearing, yaw = BOX_STAGES[-1]
        cfg.events["reset_box"].params.update(
            at_box_prob=0.0, distance=distance, max_bearing=bearing, max_yaw=yaw)
        cfg.curriculum.pop("box_placement", None)


def make_cfg(task: str, vision: bool, n: int, seed: int, near_prob: float = 0.0, wide_prob: float | None = None):
    """`wide`: the share of wide episodes (block anywhere around, box anywhere), None = as trained."""
    make = {"pick": make_microduck_beak_pick_env_cfg, "place": make_microduck_beak_place_env_cfg,
            "wide": make_microduck_beak_place_wide_env_cfg, "wide_turn": make_microduck_beak_place_wide_turn_env_cfg}[task]
    cfg = make(vision=vision)
    cfg.scene.num_envs, cfg.seed = n, seed
    final_placement(cfg, near_prob)
    if wide_prob is not None:
        cfg.events["reset_block"].params["wide_prob"] = wide_prob
    return cfg


def evaluate(act, vision: bool, n: int = 512, seed: int = 1, device: str = "cuda:0", env=None,
             task: str = "pick", wide_prob: float | None = None) -> dict:
    """`act(env, obs, done)` -> actions. Every env runs exactly one episode."""
    if env is None:
        env = ManagerBasedRlEnv(make_cfg(task, vision, n, seed, wide_prob=wide_prob), device=device)
    obs, _ = env.reset(seed=seed)
    cmd = env.command_manager.get_term("beak")
    start = cmd.block_xy.clone()
    flags = {k: torch.zeros(n, dtype=torch.bool, device=device) for k in ("reached", "grasped", "success", "fell")}
    t_success = torch.full((n,), float("nan"), device=device)
    over, done = torch.zeros(n, dtype=torch.bool, device=device), torch.ones(n, dtype=torch.bool, device=device)
    drops = torch.zeros(n, device=device)
    for k in range(env.max_episode_length):
        obs, _, terminated, timeout, _ = env.step(act(env, obs, done))
        done = terminated | timeout
        flags["fell"] |= terminated & ~over
        over |= done
        for f in ("reached", "grasped", "success"):
            flags[f] |= (cmd.metrics[f] > 0) & ~over
        drops = torch.where(over, drops, cmd.metrics["drops"])
        t_success = torch.where(flags["success"] & t_success.isnan(), (k + 1) * env.step_dt, t_success)
    out = {k: round(100 * v.float().mean().item(), 1) for k, v in flags.items()}
    out["seconds_to_success_median"] = round(t_success.nanmedian().item(), 2)
    out["drops_per_episode"] = round(drops.mean().item(), 2)
    out["success_without_a_drop"] = round(100 * (flags["success"] & (drops == 0)).float().mean().item(), 1)
    dist = start.norm(dim=-1)
    for lo, hi in ((0.15, 0.22), (0.22, 0.28), (0.28, 0.35)):
        m = (dist >= lo) & (dist < hi)
        out[f"success_{int(100 * lo)}-{int(100 * hi)}cm"] = round(100 * flags["success"][m].float().mean().item(), 1)
    return out


def teacher_act(path, device):
    net = Teacher(path, device)
    return lambda env, obs, done: net(obs["actor"])


def student_act(net: BeakStudent, n: int, device):
    state = net.init_state(n, device)

    def act(env, obs, done):
        net.reset_state(state, done)
        depth = net.encode(env.scene["eye_depth"].data.depth) if net.cfg.vision else None
        return net.step(depth, obs["actor"][:, :PROPRIO_LEN], state)[0]

    return act


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="pick")
    p.add_argument("--teacher")
    p.add_argument("--student")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wide-prob", type=float, help="--task wide: share of wide episodes (default: as trained)")
    a = p.parse_args()
    dev = "cuda:0"
    if a.teacher:
        act, vision = teacher_act(a.teacher, dev), False
    else:
        net = BeakStudent.load(a.student, dev).eval()
        a.task = torch.load(a.student, map_location="cpu", weights_only=False).get("task", a.task)
        act, vision = student_act(net, a.num_envs, dev), net.cfg.vision
    with torch.no_grad():
        print("RESULT", json.dumps(evaluate(act, vision, a.num_envs, a.seed, dev, task=a.task, wide_prob=a.wide_prob)),
              flush=True)


if __name__ == "__main__":
    main()
