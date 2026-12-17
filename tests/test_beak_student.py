"""The vision student's temporal convolution: rollout == training, causal, blind to earlier episodes."""

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck import layout
from mjlab_microduck.beak_student import (
    MAX_DEPTH,
    N_AUX,
    PROPRIO_LEN,
    WIDE_MAX_DEPTH,
    BeakStudent,
    Critic,
    FrameRing,
    StudentCfg,
    Teacher,
    actor_columns,
    aux_targets,
    encode_depth,
    gae,
    gaussian_log_prob,
    takeover,
)


def test_proprio_is_the_layout_without_the_commands():
    assert layout.OBS["twist"][0] == PROPRIO_LEN


def test_depth_encoding():
    d = torch.tensor([0.0, MAX_DEPTH / 2, MAX_DEPTH, 5.0, float("inf")]).view(1, 1, 5, 1)
    assert encode_depth(d).tolist() == [[[0, 127, 255, 255, 0]]]


def test_wide_depth_keeps_metres_to_1_2_m():
    d = torch.tensor([0.0, 0.05, 0.5, 1.0, 5.0, float("inf"), float("nan"), -1.0]).view(1, 1, 8, 1)
    e = encode_depth(d, "f16", WIDE_MAX_DEPTH)
    assert e.dtype == torch.float16
    assert torch.allclose(e.float(), torch.tensor([[[0.0, 0.05, 0.5, 1.0, 1.2, 0.0, 0.0, 0.0]]]), atol=1e-3)
    # the first students' range would have lost the box: everything past 0.5 m is one value
    assert encode_depth(d[..., 2:5, :]).tolist() == [[[255, 255, 255]]]


def test_files_of_the_first_students_keep_their_depth(tmp_path):
    m = BeakStudent(StudentCfg(channels=16, dilations=(1,)))
    m.save(tmp_path / "s.pt")
    d = torch.load(tmp_path / "s.pt", weights_only=False)
    for key in ("depth", "max_depth"):  # files written before 2026-12-16 have neither key
        d["cfg"].pop(key)
    torch.save(d, tmp_path / "old.pt")
    old = BeakStudent.load(tmp_path / "old.pt")
    assert (old.cfg.depth, old.cfg.max_depth) == ("u8", MAX_DEPTH)
    assert old.encode(torch.full((1, 64, 64, 1), 0.25)).dtype == torch.uint8


def _depth(kind, n, t):
    if kind == "f16":
        return (torch.rand(n, t, 64, 64) * WIDE_MAX_DEPTH).to(torch.float16)
    return torch.randint(0, 255, (n, t, 64, 64), dtype=torch.uint8)


@pytest.mark.parametrize(("dilations", "kind"), [((1, 2, 4), "u8"), ((), "u8"), ((1, 2, 4), "f16")])
def test_rollout_matches_training_across_an_episode_boundary(dilations, kind):
    torch.manual_seed(0)
    m = BeakStudent(StudentCfg(channels=16, dilations=dilations, depth=kind,
                               max_depth=WIDE_MAX_DEPTH if kind == "f16" else MAX_DEPTH))
    n, t = 3, 40
    depth, prop = _depth(kind, n, t), torch.randn(n, t, PROPRIO_LEN)
    age = torch.arange(t).repeat(n, 1)
    age[1, 17:] = torch.arange(t - 17)  # env 1: a new episode starts at step 17
    with torch.no_grad():
        act, _ = m(depth, prop, age)
        state, out = m.init_state(n, "cpu"), []
        for k in range(t):
            m.reset_state(state, age[:, k] == 0)
            out.append(m.step(depth[:, k], prop[:, k], state)[0])
    assert torch.allclose(torch.stack(out, 1), act, atol=1e-5)
    # nothing from before the reset, nothing from the future
    with torch.no_grad():
        fresh, _ = m(depth[1:2, 17:], prop[1:2, 17:], age[1:2, 17:])
        prop2 = prop.clone(); prop2[:, 25:] += 1.0
        later, _ = m(depth, prop2, age)
    assert torch.allclose(fresh[0], act[1, 17:], atol=1e-5)
    assert torch.allclose(later[:, :25], act[:, :25], atol=1e-5)


@pytest.mark.parametrize("task", ["pick", "place"])
def test_aux_targets_fit_the_aux_head(task):
    class Cmd:
        block_tip, block_base, box_base = torch.randn(4, 3), torch.randn(4, 3), torch.full((4, 3), 9.0)
        mode = torch.tensor([0, 1, 2, 5 if task == "place" else 2])

    aux = aux_targets(Cmd, task)
    assert aux.shape == (4, N_AUX[task]) and aux.abs().max() <= 5.0
    phases = aux[:, -(6 if task == "place" else 3):]
    assert phases.argmax(-1).tolist() == Cmd.mode.tolist()
    _, pred = BeakStudent(StudentCfg(channels=16, dilations=(1,), n_aux=N_AUX[task]))(
        torch.zeros(4, 2, 64, 64, dtype=torch.uint8), torch.zeros(4, 2, PROPRIO_LEN), torch.zeros(4, 2, dtype=torch.long))
    assert pred.shape[-1] == aux.shape[-1]


def test_default_memory_covers_the_pick():
    assert BeakStudent().receptive_field * 0.02 > 2.5


def test_wide_aux_targets_are_what_the_teacher_saw():
    # actor obs: two other terms, then beak_privileged (16) and beak_box (16), as in the wide tasks
    env = SimpleNamespace(observation_manager=SimpleNamespace(
        active_terms={"actor": ["base_lin_vel", "joint_pos", "beak_privileged", "beak_box"]},
        group_obs_term_dim={"actor": [(3,), (15,), (16,), (16,)]}))
    cols = actor_columns(env)
    assert cols == {"beak_privileged": slice(18, 34), "beak_box": slice(34, 50)}
    obs = torch.rand(4, 50) * 4.0 - 2.0           # inside the +-5 clamp
    cmd = SimpleNamespace(mode=torch.tensor([0, 3, 3, 5]), searching=torch.tensor([True, True, False, False]),
                          blind=lambda: torch.tensor([True, False, False, False]))
    aux = aux_targets(cmd, "wide_turn", obs, cols)
    assert aux.shape == (4, N_AUX["wide_turn"]) == (4, 17)
    priv, box = obs[:, 18:34], obs[:, 34:50]
    assert torch.equal(aux[:, 0:3], priv[:, 3:6])   # tip x10, as the teacher saw it (ghost when blind)
    assert torch.equal(aux[:, 3:6], priv[:, 0:3])   # base x5
    assert torch.equal(aux[:, 6:9], box[:, 3:6])    # box opening x5
    assert aux[:, 9:15].argmax(-1).tolist() == cmd.mode.tolist()
    assert aux[:, 15:].tolist() == [[1, 1], [1, 0], [0, 0], [0, 0]]
    _, pred = BeakStudent(StudentCfg(channels=16, dilations=(1,), n_aux=17, depth="f16", max_depth=WIDE_MAX_DEPTH))(
        torch.zeros(4, 2, 64, 64, dtype=torch.float16), torch.zeros(4, 2, PROPRIO_LEN), torch.zeros(4, 2, dtype=torch.long))
    assert pred.shape[-1] == 17


def test_takeover_holds_the_teacher_for_a_second_after_the_last_disagreement():
    student, teacher = torch.zeros(2, 15), torch.zeros(2, 15)
    hold = torch.zeros(2, dtype=torch.long)
    far = teacher.clone()
    far[0] = 0.3                                  # env 0 disagrees by 0.3 on every joint
    by, hold = takeover(student, far, hold, 0.2, 50)
    assert by.tolist() == [True, False] and hold.tolist() == [50, 0]
    for _ in range(49):
        by, hold = takeover(student, teacher, hold, 0.2, 50)
    assert by.tolist() == [True, False]           # still driving 49 steps later
    by, hold = takeover(student, far, hold, 0.2, 50)
    assert hold.tolist() == [50, 0]               # disagreeing again restarts the second
    hold = torch.zeros(2, dtype=torch.long)
    by, _ = takeover(student, far * 100, hold, float("inf"), 50)
    assert not by.any()                           # "off": the student always drives


def test_gate_stages_split_the_rest_of_the_training():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from distill_beak_student import gate_stages

    assert gate_stages(None, 100, 600) == []
    assert gate_stages("0.2,0.35,0.5,off", 100, 600) == [(100, 0.2), (225, 0.35), (350, 0.5), (475, float("inf"))]


def _distill():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import distill_beak_student

    return distill_beak_student


def test_lr_holds_then_anneals_to_the_floor():
    lr_factor = _distill().lr_factor
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.05)
    for it in range(600):                         # hold 0 = the round-2 schedule
        assert lr_factor(it, 600, 0.0, 0.05) == pytest.approx(opt.param_groups[0]["lr"], abs=1e-9)
        opt.step()
        cosine.step()
    floor = 2.5e-5 / 3e-4
    assert all(lr_factor(it, 600, 0.7, floor) == 1.0 for it in range(420))  # constant for 70%
    tail = [lr_factor(it, 600, 0.7, floor) for it in range(420, 601)]
    assert all(x > y for x, y in itertools.pairwise(tail))         # then only down
    assert tail[-1] == pytest.approx(floor)


def test_teacher_demonstrations_stay_whole_episodes():
    who_drives = _distill().who_drives
    student, teacher = torch.zeros(3, 15), torch.zeros(3, 15)
    far = teacher.clone()
    far[2] = 0.3                                  # env 2: the student is off by 0.3
    driven = torch.tensor([True, False, False])   # env 0: a teacher episode
    hold = torch.zeros(3, dtype=torch.long)
    by, hold = who_drives(student, teacher, hold, driven, 0.0, 20)
    assert by.all() and not hold.any()            # warm-up: the teacher everywhere
    by, hold = who_drives(student, far, hold, driven, 0.6, 20)
    assert by.tolist() == [True, False, False]    # 0.3 < 0.6: only the demonstration
    by, hold = who_drives(student, far, hold, driven, 0.2, 20)
    assert by.tolist() == [True, False, True] and hold[2] == 20   # takeover of env 2 for 20 steps
    by, _ = who_drives(student, far * 100, hold * 0, driven, float("inf"), 20)
    assert by.tolist() == [True, False, False]    # "off" keeps the demonstrations


# -- PPO fine-tuning (scripts/finetune_beak_student.py) -------------------------------------------


def _finetune():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import finetune_beak_student

    return finetune_beak_student


def test_memory_from_kept_frames_is_the_student():
    torch.manual_seed(0)
    m = BeakStudent(StudentCfg(channels=16, dilations=(1, 2, 4), depth="f16", max_depth=WIDE_MAX_DEPTH))
    n, t = 2, 20
    depth, prop = _depth("f16", n, t), torch.randn(n, t, PROPRIO_LEN)
    age = torch.arange(t).repeat(n, 1)
    with torch.no_grad():
        act, aux = m(depth, prop, age)
        h = m.frames(depth.flatten(0, 1), prop.flatten(0, 1)).view(n, t, -1)
        act2, aux2 = m.memory(h, age)
        s1, s2 = m.init_state(n, "cpu"), m.init_state(n, "cpu")
        for k in range(t):
            assert torch.allclose(m.step(depth[:, k], prop[:, k], s1)[0], m.step_frames(h[:, k], s2)[0], atol=1e-5)
    assert torch.equal(act, act2) and torch.equal(aux, aux2)
    # what a fine-tuning run trains: everything `memory` uses, nothing of the frame encoder
    trained = {id(x) for x in m.memory_parameters()}
    frame = {id(x) for part in (m.proprio, m.cnn, m.fuse) for x in part.parameters()}
    assert trained.isdisjoint(frame) and trained | frame == {id(x) for x in m.parameters()}


def test_frame_ring_replays_the_last_rollout():
    """The PPO update recomputes the means of a rollout's steps from the ring: they have to be the ones the
    student acted on, across episode ends and once the ring has wrapped."""
    torch.manual_seed(0)
    m = BeakStudent(StudentCfg(channels=16, dilations=(1, 2, 4)))
    n, steps = 4, 6
    ring = FrameRing(n, m.receptive_field - 1 + steps, 16, "cpu")
    state, age = m.init_state(n, "cpu"), torch.zeros(n, dtype=torch.long)
    acted = []
    with torch.no_grad():
        for k in range(47):  # the ring holds 20
            h = torch.randn(n, 16)
            ring.push(h, age)
            acted.append(m.step_frames(h, state)[0])
            done = torch.rand(n) < 0.1
            done[0] = k == 43  # an episode of env 0 ends inside the last rollout
            age = torch.where(done, 0, age + 1)
            m.reset_state(state, done)
        rows = torch.tensor([2, 0, 3])
        mean, _ = m.memory(*ring.sequences(rows))
    assert torch.allclose(mean[:, -steps:], torch.stack(acted[-steps:], 1)[rows], atol=1e-5)
    assert not torch.allclose(mean[:, 0], acted[-20][rows], atol=1e-5)  # older frames lack their memory: unused


def test_refreshed_memory_is_the_rollout_with_the_new_weights():
    """PPO changes the weights between two rollouts of the same episodes. The memory rebuilt from the ring has
    to be the one a rollout with the new weights from each episode's start would have."""
    torch.manual_seed(0)
    m = BeakStudent(StudentCfg(channels=16, dilations=(1, 2, 4)))
    n, steps, before, after = 5, 6, 33, 12
    ring = FrameRing(n, m.receptive_field - 1 + steps, 16, "cpu")
    state, age = m.init_state(n, "cpu"), torch.zeros(n, dtype=torch.long)
    frames, ends = torch.randn(before + after, n, 16), torch.rand(before + after, n) < 0.08
    ends[before - 1, 0] = True          # env 0: its episode ends with the last step before the update
    ends[before - 4, 1] = True          # env 1: a new episode 3 steps before it
    ends[: before + after, 2] = False   # env 2: one long episode

    def roll(k: int) -> torch.Tensor:
        nonlocal age
        ring.push(frames[k], age)
        mean = m.step_frames(frames[k], state)[0]
        age = torch.where(ends[k], 0, age + 1)
        m.reset_state(state, ends[k])
        return mean

    with torch.no_grad():
        for k in range(before):
            roll(k)
        for x in m.memory_parameters():
            x += 0.1 * torch.randn_like(x)  # the update
        stale = [buf.clone() for buf in state["buf"]]
        m.refresh_state(state, *ring.sequences(torch.arange(n)), age)
        assert not torch.allclose(stale[-1], state["buf"][-1])
        acted = torch.stack([roll(k) for k in range(before, before + after)])
        # the same frames from the start, new weights all the way
        age, state = torch.zeros(n, dtype=torch.long), m.init_state(n, "cpu")
        want = torch.stack([roll(k) for k in range(before + after)])[before:]
    assert torch.allclose(acted, want, atol=1e-5)


def test_gae_cuts_at_episode_ends():
    gamma, lam = 0.9, 0.8
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [0.4], [0.3]])
    last = torch.tensor([0.2])
    returns, adv = gae(rewards, values, last, torch.zeros(3, 1, dtype=torch.bool), gamma, lam)
    d2 = 3.0 + gamma * 0.2 - 0.3
    d1 = 2.0 + gamma * 0.3 - 0.4
    d0 = 1.0 + gamma * 0.4 - 0.5
    want = [d0 + gamma * lam * (d1 + gamma * lam * d2), d1 + gamma * lam * d2, d2]
    assert adv[:, 0].tolist() == pytest.approx(want)
    assert torch.allclose(returns, adv + values)
    # the episode ends with step 1: nothing of step 2 or its value reaches steps 0 and 1
    _, adv = gae(rewards, values, last, torch.tensor([[False], [True], [False]]), gamma, lam)
    assert adv[:, 0].tolist() == pytest.approx([d0 + gamma * lam * (2.0 - 0.4), 2.0 - 0.4, d2])


def test_gaussian_log_prob_is_torchs():
    torch.manual_seed(0)
    a, mean = torch.randn(5, 15), torch.randn(5, 15)
    want = torch.distributions.Normal(mean, 0.1).log_prob(a).sum(-1)
    assert torch.allclose(gaussian_log_prob(a, mean, 0.1), want, atol=1e-4)


def test_ppo_loss_pulls_the_mean_to_the_better_actions():
    ft = _finetune()
    torch.manual_seed(0)
    old = torch.zeros(4096, 15)
    action = old + 0.1 * torch.randn(4096, 15)
    adv = torch.where(action[:, 0] > 0, 1.0, -1.0)  # joint 0 above the mean did better
    mean = old.clone().requires_grad_(True)
    surrogate, kl, clipped = ft.ppo_losses(mean, action, old, adv, 0.1, 0.2)
    assert surrogate.item() == pytest.approx(-adv.mean().item()) and kl.item() == 0.0 and clipped.item() == 0.0
    surrogate.backward()
    step = -mean.grad.mean(0)
    assert step[0] > 10 * step[1:].abs().max()  # gradient descent raises joint 0, and little else
    moved = old + 0.05
    _, kl, _ = ft.ppo_losses(moved, action, old, adv, 0.1, 0.2)
    assert kl.item() == pytest.approx(0.5 * 15 * 0.25)  # 15 joints, each half a std away


def test_finetune_schedules():
    ft = _finetune()
    assert [ft.ramp(0.1, None, it, 30, 99) for it in (0, 50, 99)] == [0.1, 0.1, 0.1]
    assert ft.ramp(0.1, 0.02, 30, 30, 99) == 0.1 and ft.ramp(0.1, 0.02, 99, 30, 99) == pytest.approx(0.02)
    assert ft.ramp(0.1, 0.02, 10, 30, 99) == 0.1  # nothing moves while only the critic trains
    assert ft.adapt_lr(1e-4, 0.03, 0.01, 1e-6, 3e-4) == pytest.approx(1e-4 / 1.5)
    assert ft.adapt_lr(1e-4, 0.004, 0.01, 1e-6, 3e-4) == pytest.approx(1.5e-4)
    assert ft.adapt_lr(1e-4, 0.01, 0.01, 1e-6, 3e-4) == 1e-4
    assert ft.adapt_lr(2.5e-4, 0.0, 0.01, 1e-6, 3e-4) == 3e-4 and ft.adapt_lr(1.2e-6, 1.0, 0.01, 1e-6, 3e-4) == 1e-6
    assert ft.adapt_lr(1e-4, 1.0, 0.0, 1e-6, 3e-4) == 1e-4  # desired 0: fixed


def test_critic_is_the_teachers_value_network(tmp_path):
    torch.manual_seed(0)
    def fake(n_in, n_out):
        sd = {"obs_normalizer._mean": torch.randn(1, n_in), "obs_normalizer._std": torch.rand(1, n_in) + 0.5}
        for i, (a, b) in zip((0, 2), ((n_in, 8), (8, n_out)), strict=True):
            sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"] = torch.randn(b, a), torch.randn(b)
        return sd
    ckpt = {"actor_state_dict": fake(7, 15), "critic_state_dict": fake(9, 1)}
    torch.save(ckpt, tmp_path / "model.pt")
    critic, teacher = Critic(tmp_path / "model.pt"), Teacher(tmp_path / "model.pt")
    obs = torch.randn(4, 9)
    sd = ckpt["critic_state_dict"]
    x = (obs - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    want = torch.nn.functional.elu(x @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]) @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    assert torch.allclose(critic(obs), want[:, 0], atol=1e-5) and critic(obs).shape == (4,)
    assert teacher(torch.randn(4, 7)).shape == (4, 15)
    assert all(x.requires_grad for x in critic.parameters()) and not any(x.requires_grad for x in teacher.parameters())
    assert not any("mean" in k or "std" in k for k, _ in critic.named_parameters())  # the normalizer stays
    with torch.no_grad():
        critic.net[0].weight += 1.0
    critic.save(tmp_path / "critic.pt", iteration=3)
    again = Critic(tmp_path / "critic.pt")
    assert torch.equal(again(obs), critic(obs))
