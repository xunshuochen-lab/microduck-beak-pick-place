"""Vision student of the beak pick-up and put-into-the-box tasks (simulation only).

Teacher: the PPO policy of Mjlab-BeakPick-Flat-MicroDuck or Mjlab-BeakPlace-Flat-MicroDuck,
which reads the true poses of the block (and box) and the scripted commands. Student: what
the duck itself has — the head depth camera (64 x 64) and its own joints / IMU / last
action (51 columns). It is told neither where the block (or box) is nor which phase it is
in; both have to come from its memory of the last seconds, because the block is out of
sight from the moment the beak is over it.

Memory = causal dilated 1-D convolutions over time. Kernel 3 with dilations 1, 2, 4, 8,
16, 32 reaches 126 steps (2.5 s) back. `forward` (training: whole sequences) and `step`
(rollout: one frame, with the past kept in ring buffers) compute the same function;
the past of an earlier episode is cut off in both (tests/test_beak_student.py).

Besides the actions the student predicts what it is not told (`aux_targets`): where the
block and the box are and which phase it is in. It never acts on these; they only shape
its features. In the wide tasks these are what the teacher was shown (a ghost ahead while
it searches blind), not the truth: the student cannot know where an unseen target is.

Depth: the first students (pick, place) saw 0.5 m, linear 8 bits ("u8"). In the wide tasks
the box is up to ~1.2 m away, so wide students keep metres as float16 ("f16", 1.2 m) and
the network sees sqrt(depth / max_depth): finer near the beak, still ~1 cm at the box.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from mjlab_microduck import layout

PROPRIO_LEN = 51    # layout columns before the command block
MAX_DEPTH = 0.5     # m, the first students' range (8 bits)
WIDE_MAX_DEPTH = 1.2  # m, the wide students' range (float16)
N_AUX = {"pick": 9, "place": 15, "wide": 17, "wide_turn": 17}
WIDE_TASKS = ("wide", "wide_turn")


def actor_columns(env, names=("beak_privileged", "beak_box")) -> dict[str, slice]:
    """Where the named terms sit in the concatenated actor observation."""
    om, cols, start = env.observation_manager, {}, 0
    for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"], strict=True):
        width = math.prod(dims)
        cols[name] = slice(start, start + width)
        start += width
    return {k: cols[k] for k in names}


def aux_targets(cmd, task: str, actor_obs: torch.Tensor | None = None,
                cols: dict[str, slice] | None = None) -> torch.Tensor:
    """Block in the beak frame (x10) and in the trunk frame (x5); with a box also the middle
    of its opening in the trunk frame (x5); then the phase, one-hot (3 or 6 phases).
    Wide tasks (17): the same columns as the teacher's actor saw them (beak_privileged, which
    shows the box in CARRY, and beak_box, both hidden while blind), the phase, and whether it
    searches and whether blindly (`actor_columns` gives `cols`)."""
    if task in WIDE_TASKS:
        priv, box = actor_obs[:, cols["beak_privileged"]], actor_obs[:, cols["beak_box"]]
        flags = torch.stack((cmd.searching, cmd.blind()), -1).float()
        cols_ = [priv[:, 3:6], priv[:, 0:3], box[:, 3:6], torch.nn.functional.one_hot(cmd.mode, 6).float(), flags]
        return torch.cat(cols_, -1).clamp(-5.0, 5.0)
    cols_ = [cmd.block_tip * 10.0, cmd.block_base * 5.0]
    if task == "place":
        cols_ += [cmd.box_base * 5.0, torch.nn.functional.one_hot(cmd.mode, 6).float()]
    else:
        cols_.append(torch.nn.functional.one_hot(cmd.mode, 3).float())
    return torch.cat(cols_, -1).clamp(-5.0, 5.0)


def encode_depth(depth: torch.Tensor, kind: str = "u8", max_depth: float = MAX_DEPTH) -> torch.Tensor:
    """(N, H, W, 1) metres -> (N, H, W). 0 = no hit, as a depth camera reports it; farther than
    `max_depth` = `max_depth`. "u8": uint8, linear (255 = max_depth). "f16": float16 metres."""
    d = torch.nan_to_num(depth[..., 0], nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if kind == "f16":
        return d.clamp_max(max_depth).to(torch.float16)
    return torch.where(d >= max_depth, 255.0, d / max_depth * 255.0).clamp(0, 255).to(torch.uint8)


def takeover(student: torch.Tensor, teacher: torch.Tensor, hold: torch.Tensor, threshold: float,
             hold_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated DAgger: the teacher drives an env for `hold_steps` from the last step on which the
    student's action differed from its own by more than `threshold` (mean |difference| over
    the joints). Returns (teacher drives, new hold). threshold = inf: the student always drives."""
    far = (student - teacher).abs().mean(-1) > threshold
    hold = torch.where(far, hold_steps, (hold - 1).clamp_min(0))
    return hold > 0, hold


@dataclass
class StudentCfg:
    vision: bool = True
    channels: int = 128
    kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)  # () = no memory (ablation)
    n_actions: int = layout.N_JOINTS
    n_aux: int = 9  # N_AUX[task], see aux_targets
    depth: str = "u8"  # see encode_depth; the defaults are the first students' (files without these keys)
    max_depth: float = MAX_DEPTH


class CausalBlock(nn.Module):
    """Residual causal convolution over time: y_t = x_t + f(x_t, x_{t-d}, x_{t-2d}, ...)."""

    def __init__(self, channels: int, kernel: int, dilation: int):
        super().__init__()
        self.kernel, self.dilation = kernel, dilation
        self.conv = nn.Linear(channels * kernel, channels)  # = Conv1d(kernel, dilation) written out per tap
        self.mix = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

    def _apply_taps(self, taps: list[torch.Tensor]) -> torch.Tensor:
        h = torch.nn.functional.elu(self.conv(torch.cat(taps, -1)))
        return self.norm(taps[0] + self.mix(h))

    def forward(self, x: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        """x: (N, T, C). age: (N, T) steps since the episode began; older taps are zero."""
        taps = [x]
        for k in range(1, self.kernel):
            lag = k * self.dilation
            past = torch.zeros_like(x)
            if lag < x.shape[1]:
                past[:, lag:] = x[:, :-lag]
            taps.append(past * (age >= lag).unsqueeze(-1))
        return self._apply_taps(taps)

    def step(self, x: torch.Tensor, buffer: torch.Tensor, pos: int) -> torch.Tensor:
        """x: (N, C). buffer: (N, (kernel - 1) * dilation, C) ring of past inputs."""
        size = buffer.shape[1]
        taps = [x] + [buffer[:, (pos - k * self.dilation) % size] for k in range(1, self.kernel)]
        y = self._apply_taps(taps)
        buffer[:, pos % size] = x
        return y


class BeakStudent(nn.Module):
    def __init__(self, cfg: StudentCfg | None = None):
        super().__init__()
        self.cfg = cfg = cfg or StudentCfg()
        c = cfg.channels
        self.register_buffer("proprio_mean", torch.zeros(PROPRIO_LEN))
        self.register_buffer("proprio_std", torch.ones(PROPRIO_LEN))
        self.proprio = nn.Sequential(nn.Linear(PROPRIO_LEN, c), nn.ELU())
        if cfg.vision:
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ELU(),   # 32
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),  # 16
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),  # 8
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),  # 4
                nn.Flatten(), nn.Linear(32 * 16, c), nn.ELU(),
            )
        self.fuse = nn.Linear(c * (2 if cfg.vision else 1), c)
        self.blocks = nn.ModuleList(CausalBlock(c, cfg.kernel, d) for d in cfg.dilations)
        self.head = nn.Sequential(nn.Linear(c, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, cfg.n_actions))
        self.aux = nn.Sequential(nn.Linear(c, 64), nn.ELU(), nn.Linear(64, cfg.n_aux))

    @property
    def receptive_field(self) -> int:
        return 1 + (self.cfg.kernel - 1) * sum(self.cfg.dilations)

    def encode(self, depth: torch.Tensor) -> torch.Tensor:
        """Camera depth (N, H, W, 1) in metres -> what this student keeps (encode_depth)."""
        return encode_depth(depth, self.cfg.depth, self.cfg.max_depth)

    def _frame(self, depth: torch.Tensor | None, proprio: torch.Tensor) -> torch.Tensor:
        """Features of single frames: depth (B, H, W) as `encode` gives it, proprio (B, 51)."""
        f = [self.proprio(((proprio - self.proprio_mean) / self.proprio_std).clamp(-10.0, 10.0))]
        if self.cfg.vision:
            if self.cfg.depth == "f16":
                x = (depth.float() / self.cfg.max_depth).clamp(0.0, 1.0).sqrt() - 0.5
            else:
                x = depth.float() / 255.0 - 0.5
            f.append(self.cnn(x.unsqueeze(1)))
        return torch.nn.functional.elu(self.fuse(torch.cat(f, -1)))

    def forward(self, depth, proprio, age) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequences (N, T, ...) -> actions (N, T, 15), aux (N, T, 9)."""
        n, t = proprio.shape[:2]
        h = self._frame(depth.flatten(0, 1) if self.cfg.vision else None, proprio.flatten(0, 1)).view(n, t, -1)
        return self.memory(h, age)

    def frames(self, depth: torch.Tensor | None, proprio: torch.Tensor) -> torch.Tensor:
        """Single frames -> their features (B, C): everything before the memory. `memory` (sequences) and
        `step_frames` (rollout) go on from them, so a run that leaves this part alone can keep the features
        instead of the images (scripts/finetune_beak_student.py)."""
        return self._frame(depth, proprio)

    def memory(self, h: torch.Tensor, age: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frame features (N, T, C) -> actions, aux: the temporal convolutions and the two heads."""
        for b in self.blocks:
            h = b(h, age)
        return self.head(h), self.aux(h)

    def memory_parameters(self) -> list[nn.Parameter]:
        """What `memory` computes with (not the frame encoder)."""
        return [*self.blocks.parameters(), *self.head.parameters(), *self.aux.parameters()]

    # -- rollout ---------------------------------------------------------------

    def init_state(self, n: int, device) -> dict:
        size = self.cfg.kernel - 1
        return {"pos": 0, "buf": [torch.zeros(n, size * d, self.cfg.channels, device=device) for d in self.cfg.dilations]}

    @staticmethod
    def reset_state(state: dict, done: torch.Tensor) -> None:
        for b in state["buf"]:
            b[done] = 0.0

    @torch.no_grad()
    def step(self, depth, proprio, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.step_frames(self._frame(depth, proprio), state)

    @torch.no_grad()
    def step_frames(self, h: torch.Tensor, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """`step` from the frame's features (`frames`)."""
        for b, buf in zip(self.blocks, state["buf"]):
            h = b.step(h, buf, state["pos"])
        state["pos"] += 1
        return self.head(h), self.aux(h)

    @torch.no_grad()
    def refresh_state(self, state: dict, h: torch.Tensor, age: torch.Tensor, steps: torch.Tensor) -> None:
        """After the weights changed in the middle of a rollout: rebuild its memory of the last frames with the
        new weights, or the next actions mix old and new ones (and are not what `memory` computes for them).
        `h`, `age`: each env's last frames, oldest -> newest (FrameRing.sequences; receptive_field - 1 or more);
        `steps` (N,): how many of them belong to the episode that is running now (0 right after a reset)."""
        pos, t = state["pos"], h.shape[1]
        assert t >= self.receptive_field - 1, "not enough frames to rebuild the memory from"
        for b, buf in zip(self.blocks, state["buf"]):
            back = torch.arange(buf.shape[1], device=h.device)  # 0 = the newest frame
            x = h[:, t - 1 - back] * (back < steps.unsqueeze(1)).unsqueeze(-1)
            buf[:, (pos - 1 - back) % buf.shape[1]] = x
            h = b(h, age)

    # -- files -------------------------------------------------------------------

    def save(self, path, **extra) -> None:
        torch.save({"cfg": asdict(self.cfg), "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> BeakStudent:
        d = torch.load(path, map_location=device, weights_only=False)
        m = cls(StudentCfg(**{**d["cfg"], "dilations": tuple(d["cfg"]["dilations"])})).to(device)
        m.load_state_dict(d["model"])
        return m


class FrameRing:
    """Each env's last `window` frame features and ages (steps since its episode began), for updates over
    sequences without keeping the depth images: `window` = receptive field - 1 + the steps of a rollout gives
    every new step its whole memory."""

    def __init__(self, n: int, window: int, channels: int, device):
        self.features = torch.zeros(n, window, channels, device=device)
        self.age = torch.zeros(n, window, dtype=torch.long, device=device)
        self.pos = 0

    def push(self, features: torch.Tensor, age: torch.Tensor) -> None:
        k = self.pos % self.features.shape[1]
        self.features[:, k], self.age[:, k] = features, age
        self.pos += 1

    def sequences(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(features, age) of the envs `rows`, oldest -> newest, for BeakStudent.memory."""
        w = self.features.shape[1]
        order = (torch.arange(w, device=self.features.device) + self.pos) % w
        return self.features[rows][:, order], self.age[rows][:, order]


class _RslRlMlp(nn.Module):
    """One network of an rsl_rl checkpoint: its observation normalizer (kept as saved) + ELU MLP."""

    def __init__(self, sd: dict):
        super().__init__()
        ids = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
        layers: list[nn.Module] = []
        for i in ids:
            w = sd[f"mlp.{i}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data, lin.bias.data = w.clone(), sd[f"mlp.{i}.bias"].clone()
            layers += [lin, nn.ELU()]
        self.net = nn.Sequential(*layers[:-1])
        self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("std", sd["obs_normalizer._std"].clone())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.mean) / (self.std + 1e-2))  # rsl_rl EmpiricalNormalization, eps 1e-2


class Teacher(_RslRlMlp):
    """The deterministic actor of an rsl_rl checkpoint."""

    def __init__(self, checkpoint, device="cpu"):
        super().__init__(torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"])
        self.to(device).requires_grad_(False)


class Critic(_RslRlMlp):
    """The value network of an rsl_rl checkpoint (privileged observations), trainable: where the critic of a
    student that is fine-tuned on the teacher's reward starts. A file written by `save` loads the same way."""

    def __init__(self, checkpoint, device="cpu"):
        super().__init__(torch.load(checkpoint, map_location="cpu", weights_only=False)["critic_state_dict"])
        self.to(device)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return super().forward(obs).squeeze(-1)

    def save(self, path, **extra) -> None:
        sd = {k.replace("net.", "mlp.", 1): v for k, v in self.state_dict().items() if k.startswith("net.")}
        sd["obs_normalizer._mean"], sd["obs_normalizer._std"] = self.mean, self.std
        torch.save({"critic_state_dict": sd, **extra}, path)


def gae(rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor, dones: torch.Tensor,
        gamma: float = 0.99, lam: float = 0.95) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns and advantages of a rollout, (T, N) each, as rsl_rl computes them: `values[t]` is the value of
    the state `rewards[t]` was earned from, `dones[t]` says the episode ended with that step (nothing after it
    counts), `last_value` is the value of the state after the last step. A time-out is not an end of the task:
    the caller adds gamma x value to its reward first."""
    adv, last = torch.zeros_like(rewards), torch.zeros_like(last_value)
    alive = 1.0 - dones.float()
    for t in reversed(range(len(rewards))):
        nxt = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * alive[t] * nxt - values[t]
        adv[t] = last = delta + gamma * lam * alive[t] * last
    return adv + values, adv


def gaussian_log_prob(action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor | float) -> torch.Tensor:
    """log N(action; mean, std^2), summed over the last axis (independent joints)."""
    std = torch.as_tensor(std, dtype=mean.dtype, device=mean.device).expand_as(mean)
    return (-0.5 * ((action - mean) / std) ** 2 - std.log() - 0.5 * math.log(2.0 * math.pi)).sum(-1)
