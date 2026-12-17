"""Can the student see what its teacher acts on? Run this before distilling from a teacher.

The teacher reads the block's position from the simulator, so it can succeed without ever
looking (long1, 2026-12-14: 97% success, block in view for 0% of the walk). This plays it
with the student's depth camera and prints, per phase, for how long the block and the box
were visible, and how long ago when it started to bend down.

    uv run python scripts/beak_visibility.py --task place --teacher logs/rsl_rl/beak_place/<run>/model_1000.pt
"""

import argparse
import math
import sys
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import TASKS, make_cfg, teacher_act

from mjlab_microduck.beak_student import MAX_DEPTH
from mjlab_microduck.robot.microduck_constants import BOX_HEIGHT, BOX_INNER_HALF
from mjlab_microduck.tasks.mdp import BEAK_PICK, BEAK_PLACE

NAMES = ("walk", "pick", "hold", "carry", "place", "done")
SIZE = 64


class Eye:
    """Points of the world in the depth picture of the head camera."""

    def __init__(self, env, max_depth: float = MAX_DEPTH):
        model = env.sim.mj_model
        self.env, self.max_depth = env, max_depth
        self.cam = next(i for i in range(model.ncam) if model.camera(i).name.endswith("eye"))
        self.focal = 0.5 * SIZE / math.tan(0.5 * math.radians(model.cam_fovy[self.cam]))

    def sees(self, point: torch.Tensor, tolerance: float = 0.03) -> torch.Tensor:
        """In the picture, nearer than the student's depth range, and the depth measured there
        is the point's own: nothing in front."""
        data, n = self.env.sim.data, len(point)
        rot = data.cam_xmat[:, self.cam].reshape(n, 3, 3)
        v = torch.einsum("nji,nj->ni", rot, point - data.cam_xpos[:, self.cam])
        z = -v[:, 2]
        col = 0.5 * SIZE + self.focal * v[:, 0] / z.clamp_min(1e-3)
        row = 0.5 * SIZE - self.focal * v[:, 1] / z.clamp_min(1e-3)
        inside = (z > 0.02) & (z < self.max_depth) & (col >= 0) & (col < SIZE) & (row >= 0) & (row < SIZE)
        depth = self.env.scene["eye_depth"].data.depth[..., 0]
        rows, cols, env_ids = row.long(), col.long(), torch.arange(n, device=point.device)
        near = torch.stack([
            (depth[env_ids, (rows + i).clamp(0, SIZE - 1), (cols + j).clamp(0, SIZE - 1)] - z).abs() < tolerance
            for i in (-1, 0, 1) for j in (-1, 0, 1)]).any(0)
        return inside & near


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="pick")
    p.add_argument("--teacher", required=True)
    p.add_argument("--max-depth", type=float, default=MAX_DEPTH, help="farthest point the depth picture shows [m]")
    p.add_argument("--wide-prob", type=float, help="--task wide: share of wide episodes (default: as trained)")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--seed", type=int, default=5)
    a = p.parse_args()
    dev, n = "cuda:0", a.num_envs
    env = ManagerBasedRlEnv(make_cfg(a.task, True, n, a.seed, wide_prob=a.wide_prob), device=dev)
    act, cmd, eye = teacher_act(a.teacher, dev), env.command_manager.get_term("beak"), Eye(env, a.max_depth)
    targets = {"block": (BEAK_PICK, "bending down to the block")}
    if a.task != "pick":
        targets["box"] = (BEAK_PLACE, "bending over the box")
        wall = BOX_INNER_HALF + 0.002
        marks = [(0.0, 0.0, 0.004), *((x, y, BOX_HEIGHT) for x, y in ((wall, 0.0), (-wall, 0.0), (0.0, wall), (0.0, -wall)))]

    def visible(name: str) -> torch.Tensor:
        if name == "block":
            return eye.sees(env.scene["block"].data.root_link_pos_w)
        box = env.scene["box"].data  # its floor or the middle of any rim
        return torch.stack([eye.sees(box.root_link_pos_w + quat_apply(
            box.root_link_quat_w, torch.tensor(m, device=dev).expand(n, 3))) for m in marks]).any(0)

    steps = torch.zeros(len(NAMES), device=dev)
    seen = {k: torch.zeros(len(NAMES), device=dev) for k in targets}
    since = {k: torch.zeros(n, device=dev) for k in targets}
    waits: dict[str, list[float]] = {k: [] for k in targets}
    over = torch.zeros(n, dtype=torch.bool, device=dev)
    obs, _ = env.reset(seed=a.seed)
    before = cmd.mode.clone()
    with torch.no_grad():
        for _ in range(env.max_episode_length - 1):
            obs, _, terminated, timeout, _ = env.step(act(env, obs, None))
            over |= terminated | timeout
            steps.index_add_(0, cmd.mode, (~over).float())
            for k, (mode, _) in targets.items():
                v = visible(k)
                seen[k].index_add_(0, cmd.mode, (v & ~over).float())
                since[k] = torch.where(v, 0.0, since[k] + env.step_dt)
                waits[k] += since[k][~over & (cmd.mode == mode) & (before != mode)].tolist()
            before = cmd.mode.clone()
    for m, name in enumerate(NAMES):
        if steps[m] > 0:
            share = "  ".join(f"{k} in view {100 * seen[k][m] / steps[m]:3.0f}%" for k in targets)
            print(f"{name:6s} {steps[m] * env.step_dt / n:5.2f} s per episode  {share}")
    for k, (_, what) in targets.items():
        w = torch.tensor(waits[k] or [float("nan")])
        print(f"{what}: last saw the {k} {w.median():.2f} s before (worst {w.max():.2f} s)")


if __name__ == "__main__":
    main()
