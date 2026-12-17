"""How a vision student does when its block is knocked out of the beak (mdp.knock_beak_block): the standard
evaluation (one 30 s episode per env, no action noise), with every env asked every 1-4 s while it holds the
block. Prints the share that still ends in the box, apart for the episodes with and without a drop.

    uv run python scripts/beak_knock_eval.py logs/rsl_rl/beak_student/<run>/student_final.pt 1 512 0.5
arguments: student, share of wide episodes, envs, chance of a knock each time an env is asked (0: none),
[seed], [steps of BeakPickCommandCfg.pick_blind_steps, 0 = the task as it is evaluated everywhere else]
A teacher (a file named model_*.pt) is tested the same way, for comparison: it sees where the block lies.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import make_cfg, student_act, teacher_act

from mjlab_microduck.beak_student import BeakStudent
from mjlab_microduck.tasks import mdp

path, wide_prob, n, knock = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
relook = int(sys.argv[6]) if len(sys.argv) > 6 else 0
dev = "cuda:0"
teacher = Path(path).name.startswith("model_")
cfg = make_cfg("wide_turn", not teacher, n, seed, wide_prob=wide_prob)
if relook > 0:
    cfg.commands["beak"] = replace(cfg.commands["beak"], pick_blind_steps=relook)
if knock > 0:
    cfg.events["knock_block"] = EventTermCfg(func=mdp.knock_beak_block, mode="interval", interval_range_s=(1.0, 4.0),
                                             params={"prob": knock})
env = ManagerBasedRlEnv(cfg, device=dev)
act = teacher_act(path, dev) if teacher else student_act(BeakStudent.load(path, dev).eval(), n, dev)
obs, _ = env.reset(seed=seed)
cmd = env.command_manager.get_term("beak")
names = ("approach", "pick", "held", "carry", "place", "done")
over, done = torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)
success, fell, dropped = torch.zeros_like(over), torch.zeros_like(over), torch.zeros_like(over)
drops = torch.zeros(n, device=dev)
last_mode = cmd.mode.clone()
with torch.no_grad():
    for _ in range(env.max_episode_length):
        live = ~over
        drops = torch.where(live, cmd.metrics["drops"], drops)  # before the step: a reset clears the metrics
        last_mode = torch.where(live, cmd.mode, last_mode)
        obs, _, terminated, timeout, _ = env.step(act(env, obs, done))
        done = terminated | timeout
        fell |= terminated & ~over
        over |= done
        success |= (cmd.metrics["success"] > 0) & ~over
dropped = drops > 0
pct = lambda m, of: round(100 * (m & of).sum().item() / max(1, of.sum().item()), 1)
everyone = torch.ones_like(over)
left = ~success & ~fell
out = {
    "episodes": n, "knock": knock, "relook_steps": relook, "told_to_look_again": int(getattr(cmd, "relooks", 0)), "knocked_blocks": int(getattr(env, "_beak_knocks", 0)),
    "success": pct(success, everyone), "fell": pct(fell, everyone),
    "with_a_drop": pct(dropped, everyone), "drops_per_episode": round(drops.mean().item(), 3),
    "success_after_a_drop": pct(success, dropped), "episodes_with_a_drop": int(dropped.sum()),
    "success_without_a_drop": pct(success, ~dropped), "fell_after_a_drop": pct(fell, dropped),
    "unfinished": int(left.sum()),
    "unfinished_in": {k: int((left & (last_mode == i)).sum()) for i, k in enumerate(names) if (left & (last_mode == i)).any()},
}
print("RESULT", json.dumps(out))
