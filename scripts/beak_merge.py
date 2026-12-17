"""Merge two policies of the beak task into one starting checkpoint for PPO.

The walker keeps its eyes on the block but cannot pick it up; a pick-up teacher that never
had to look can do everything else. One network learns both by imitation (DAgger: it
drives, the expert of the current mode labels): `--walk` while walking, `--pick` in all
other modes. The critic is fitted to the merged policy's returns at the same time, so PPO
does not start from the values of a policy that behaved differently.

    uv run python scripts/beak_merge.py --walk <81-D walker .pt> --pick <BeakPick .pt> --out <dir>/model_0.pt
"""

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from mjlab_microduck.beak_student import Teacher
from mjlab_microduck.tasks.mdp import BEAK_APPROACH
from mjlab_microduck.tasks.microduck_beak_pick_env_cfg import make_microduck_beak_pick_env_cfg


class _Critic(Teacher):
    """Same network layout, read from the critic's weights."""

    def __init__(self, ck: dict, path: Path, device: str):
        tmp = path.with_suffix(".critic.tmp")
        torch.save({"actor_state_dict": ck["critic_state_dict"]}, tmp)
        super().__init__(tmp, device)
        tmp.unlink()

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self(obs).squeeze(-1)


def _store(net: Teacher, sd: dict) -> None:
    for k, v in net.net.state_dict().items():
        sd[f"mlp.{k}"] = v.detach().cpu().clone()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--walk", required=True, type=Path)
    p.add_argument("--pick", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--keep", type=int, default=12, help="rollouts kept for the imitation batches")
    p.add_argument("--batches", type=int, default=24)
    p.add_argument("--noise", type=float, default=0.3, help="action noise while driving = PPO's starting std")
    p.add_argument("--expert-until", type=int, default=60, help="iterations with part of the envs driven by the experts")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    a = p.parse_args()
    dev, n, T = "cuda:0", a.num_envs, a.steps
    torch.manual_seed(0)
    cfg = make_microduck_beak_pick_env_cfg()
    cfg.scene.num_envs, cfg.seed = n, 0
    env = ManagerBasedRlEnv(cfg, device=dev)
    beak = env.command_manager.get_term("beak")
    ck = torch.load(a.pick, map_location="cpu", weights_only=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    walk, pick, net = Teacher(a.walk, dev), Teacher(a.pick, dev), Teacher(a.pick, dev).requires_grad_(True)
    critic = _Critic(ck, a.out, dev).requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    opt_v = torch.optim.Adam(critic.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iterations, eta_min=5e-5)

    store: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    obs, _ = env.reset()
    env.episode_length_buf[:] = torch.randint(0, env.max_episode_length, (n,), device=dev)  # spread the resets
    for it in range(a.iterations):
        share = max(0.0, 1.0 - it / a.expert_until)
        driven = torch.rand(n, device=dev) < share
        o_h, l_h, w_h, c_h, r_h, d_h, v_h = ([] for _ in range(7))
        with torch.no_grad():
            for _ in range(T):
                o, co = obs["actor"], obs["critic"]
                walking = beak.mode == BEAK_APPROACH
                label = torch.where(walking.unsqueeze(-1), walk(o), pick(o))
                act = torch.where(driven.unsqueeze(-1), label, net(o))
                v = critic.value(co)
                obs, rew, term, out, _ = env.step(act + a.noise * torch.randn_like(act))
                for h, x in ((o_h, o), (l_h, label), (w_h, walking), (c_h, co), (v_h, v),
                             (r_h, rew + a.gamma * v * out), (d_h, (term | out).float())):
                    h.append(x.clone())
            last, adv = critic.value(obs["critic"]), torch.zeros(n, device=dev)
            ret = []
            for t in reversed(range(T)):
                nxt = last if t == T - 1 else v_h[t + 1]
                live = 1.0 - d_h[t]
                adv = r_h[t] + a.gamma * live * nxt - v_h[t] + a.gamma * a.lam * live * adv
                ret.append(adv + v_h[t])
            ret = torch.stack(ret[::-1]).flatten()
        store = [*store, (torch.cat(o_h), torch.cat(l_h), torch.cat(w_h))][-a.keep:]
        o_all, l_all, w_all = (torch.cat(x) for x in zip(*store, strict=True))
        co = torch.cat(c_h)
        for _ in range(a.batches):
            i = torch.randint(len(o_all), (8192,), device=dev)
            err = (net(o_all[i]) - l_all[i]).square().mean(-1)
            loss = err.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            j = torch.randint(len(co), (8192,), device=dev)
            loss_v = (critic.value(co[j]) - ret[j]).square().mean()
            opt_v.zero_grad()
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_v.step()
        sched.step()
        if it % 20 == 0 or it == a.iterations - 1:
            w = w_all[i]
            print(f"it {it:4d} rms error [rad]: walking {err[w].mean().sqrt():.3f} other {err[~w].mean().sqrt():.3f} | "
                  f"value error {loss_v.sqrt():.2f} of {ret.std():.2f} | walking {100 * w.float().mean():.0f}% of the steps",
                  flush=True)
    _store(net, ck["actor_state_dict"])
    _store(critic, ck["critic_state_dict"])
    std = ck["actor_state_dict"]["distribution.std_param"]
    ck["actor_state_dict"]["distribution.std_param"] = torch.full_like(std, a.noise)
    ck["optimizer_state_dict"] = {"state": {}, "param_groups": ck["optimizer_state_dict"]["param_groups"]}
    for g in ck["optimizer_state_dict"]["param_groups"]:
        g["lr"] = 3.0e-4
    ck["iter"] = 0
    torch.save(ck, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
