"""Turn a walking checkpoint into a starting checkpoint for Mjlab-BeakPick-Flat-MicroDuck.

The beak task's actor / critic read the velocity task's observations plus extra columns
appended at the end. The new columns get zero first-layer weights and a neutral
normalizer, so the converted policy walks exactly like the original (checked below);
the block only matters through the commands until training says otherwise.

Given a beak checkpoint instead, it keeps the networks and only restarts the rest:
iteration, optimizer, and the action noise set to --action-std.

    uv run python scripts/beak_warm_start.py logs/rsl_rl/velocity/<run>/model_2999.pt
    MICRODUCK_WARM_START=1 uv run train Mjlab-BeakPick-Flat-MicroDuck --env.scene.num-envs 4096 \
        --agent.resume True --agent.load-run '^warmstart$' --agent.load-checkpoint model_0.pt
(load-run is a regex: without ^ and $ it also matches warmstart_other, and the last name wins.)
"""

import argparse
from pathlib import Path

import torch

from mjlab_microduck import layout, legacy_ckpt

N_PRIVILEGED = 16  # beak_privileged_obs, appended to actor and critic
N_CRITIC_ONLY = 6  # beak_critic_obs
N_BOX = 16         # beak_box_obs (BeakPlace), appended after those


def convert(ck: dict, action_std: float, normalizer_count: int, place: bool = False) -> dict:
    actor, critic = ck["actor_state_dict"], ck["critic_state_dict"]
    a_old, c_old = actor["mlp.0.weight"].shape[1], critic["mlp.0.weight"].shape[1]
    again = a_old == layout.OBS_LEN + N_PRIVILEGED
    if not again and a_old != layout.OBS_LEN:
        raise ValueError(f"expected a {layout.OBS_LEN}-D walking actor or a beak actor, got {a_old}")
    if place and not again:
        raise ValueError("--place starts from a BeakPick checkpoint")
    a_new, c_new = (a_old, c_old) if again else (a_old + N_PRIVILEGED, c_old + N_PRIVILEGED + N_CRITIC_ONLY)
    if place:
        a_new, c_new = a_new + N_BOX, c_new + N_BOX
    new = dict(ck)
    new["actor_state_dict"] = legacy_ckpt.extend_state_dict(actor, a_new, list(range(a_old)))
    new["critic_state_dict"] = legacy_ckpt.extend_state_dict(critic, c_new, list(range(c_old)))
    for old, k, n in ((actor, "actor_state_dict", a_old), (critic, "critic_state_dict", c_old)):
        err = legacy_ckpt.verify_extension(old, new[k], list(range(n)), None)
        if err > 1e-4:
            raise RuntimeError(f"{k}: conversion changed the network by {err}")
        # A long run's normalizer is frozen in practice; let it follow the new task.
        count = new[k]["obs_normalizer.count"]
        new[k]["obs_normalizer.count"] = torch.full_like(count, min(int(count), normalizer_count))
    # Walking ends with a small action noise; bending down has to be found again.
    std = new["actor_state_dict"]["distribution.std_param"]
    new["actor_state_dict"]["distribution.std_param"] = (
        torch.full_like(std, action_std) if again else std.clamp_min(action_std))
    # The walker's Adam moments belong to another loss (and another input width).
    new["optimizer_state_dict"] = {"state": {}, "param_groups": ck["optimizer_state_dict"]["param_groups"]}
    for g in new["optimizer_state_dict"]["param_groups"]:
        g["lr"] = 3.0e-4
    new["iter"] = 0
    return new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("logs/rsl_rl/beak_pick/warmstart/model_0.pt"))
    p.add_argument("--action-std", type=float, default=0.4)
    p.add_argument("--normalizer-count", type=int, default=5_000_000)
    p.add_argument("--place", action="store_true", help="BeakPick checkpoint -> start for Mjlab-BeakPlace-Flat-MicroDuck")
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    print("action std of the walker:", ck["actor_state_dict"]["distribution.std_param"].numpy().round(2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(convert(ck, a.action_std, a.normalizer_count, a.place), a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
