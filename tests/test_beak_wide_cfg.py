"""BeakPlaceWide: teacher two in more situations; the search for a target out of view (CPU)."""

import math
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_beak_place_env_cfg as place

TASK = "Mjlab-BeakPlaceWide-Flat-MicroDuck"


def test_cfg_continues_teacher_two():
    cfg, base = load_env_cfg(TASK), load_env_cfg("Mjlab-BeakPlace-Flat-MicroDuck")
    assert load_rl_cfg(TASK).experiment_name == "beak_place"  # --agent.load-run finds place3 there
    for g in ("actor", "critic"):                              # the same network inputs
        assert list(cfg.observations[g].terms) == list(base.observations[g].terms)
    beak = cfg.commands["beak"]
    assert beak.search and beak.look_range == place.WIDE_LOOK_RANGE and not base.commands["beak"].search
    assert cfg.episode_length_s == place.WIDE_EPISODE_LENGTH_S
    assert "block_placement" not in cfg.curriculum and "box_placement" not in cfg.curriculum
    final = place.ACTION_RATE_STAGES[-1][1]
    assert cfg.rewards["action_rate_l2"].weight == final
    assert cfg.curriculum["action_rate_weight"].params["weight_stages"] == [{"step": 0, "weight": final}]
    for name, term in cfg.rewards.items():  # otherwise teacher two's rewards
        if name != "action_rate_l2":
            assert term.weight == base.rewards[name].weight, name
    block, box = cfg.events["reset_block"].params, cfg.events["reset_box"].params
    assert block["wide_prob"] == place.WIDE_PROB and block["held_prob"] == place.BOX_STAGES[-1][1]
    assert box["at_box_prob"] == place.BOX_STAGES[-1][2] and box["between_prob"] == place.WIDE_BETWEEN_PROB
    assert block["wide_distance"][0] >= 0.11  # the feet end 8 cm from the trunk
    for name in ("beak_privileged", "beak_box"):  # only the actor is kept from the blind target
        assert cfg.observations["actor"].terms[name].params.get("hide_when_blind") is True
        assert not cfg.observations["critic"].terms[name].params.get("hide_when_blind", False)
        assert not base.observations["actor"].terms[name].params.get("hide_when_blind", False)
    assert cfg.observations["actor"].terms["beak_box"].params.get("hide_unseen_box") is True
    t = cfg.terminations
    assert t["finished"].time_out and not t["box_bad"].time_out
    assert t["block_bad"].params["max_distance"] == t["box_bad"].params["max_distance"] == place.WIDE_SCENE_DISTANCE
    # The box is never farther from where the block is picked up than the camera counts as in view.
    assert place.WIDE_MAX_FROM_STAND < place.WIDE_LOOK_RANGE


def test_finished_after_standing_with_the_block_in_the_box():
    c = NS(done_time=torch.tensor([0.0, 1.9, 2.0]))
    c.fresh = lambda: c
    env = NS(command_manager=NS(get_term=lambda name: c))
    assert mdp.beak_finished(env, after_s=2.0).tolist() == [False, False, True]


class _Search(mdp.BeakPlaceCommand):
    """The command term with search on and its geometry set by hand: block on the floor."""

    def __init__(self, x, y, **cfg):
        self.cfg = replace(mdp.BeakPlaceCommandCfg(), search=True, **cfg)
        self._env = NS(num_envs=1, device="cpu", step_dt=0.02, common_step_counter=0)
        self.metrics = {k: torch.zeros(1) for k in ("success", "grasped", "reached", "drops", "carried", "box_moved")}
        self.mode = torch.tensor([mdp.BEAK_APPROACH])
        self.twist, self.head, self.mouth = torch.zeros(1, 3), torch.zeros(1, 4), torch.zeros(1, 1)
        self.close_time, self.open_time = torch.full((1,), -1.0), torch.full((1,), -1.0)
        self.grip, self.lost, self.out, self.inside, self.away, self.look = (
            torch.zeros(1, dtype=torch.long) for _ in range(6))
        self.unseen = torch.full((1,), mdp._NEVER)  # as after a reset
        self.last_side, self.searching = torch.ones(1), torch.zeros(1, dtype=torch.bool)
        self.search_t, self._was_blind = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.bool)
        self.box_look_angle, self.box_look_dist = torch.full((1,), 2.0), torch.full((1,), 0.6)
        self.box_unseen = torch.full((1,), mdp._NEVER)
        self.look_angle, self.look_dist = torch.full((1,), 2.0), torch.full((1,), 0.4)
        self.high_time, self.done_time = torch.zeros(1), torch.zeros(1)
        self.robot = NS(data=NS(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]), root_link_ang_vel_b=torch.zeros(1, 3)))
        self._turn_s, self._turn_yaw, self._turn_drops, self._held_s = (torch.zeros(1) for _ in range(4))
        self.box = NS(data=NS(root_link_pos_w=torch.zeros(1, 3)))
        self.box_start = torch.zeros(1, 2)
        self.box_xy = self.box_feet_xy = torch.tensor([[0.6, 0.0]])
        self.touch = torch.zeros(1, 2, dtype=torch.bool)
        self.block_tip, self.block_z = torch.tensor([[0.2, 0.0, -0.2]]), torch.tensor([0.014])
        self.block_in_box, self.in_box = torch.tensor([[0.6, 0.0, 0.014]]), torch.zeros(1, dtype=torch.bool)
        self.put(x, y)

    num_envs = property(lambda self: 1)
    device = property(lambda self: "cpu")

    def put(self, x, y):
        self.block_xy = self.feet_xy = torch.tensor([[x, y]])

    def tick(self, n=1):
        for _ in range(n):
            self._update_mode()
            self._write_twist()
            self._write_head()


def _pitch(c):
    return (c.head[0, 1] - c.head[0, 0]).item()


@pytest.mark.parametrize("y", [0.1, -0.1])
def test_never_seen_look_at_the_feet_then_ahead_then_turn_left(y):
    """Wherever the block is (here behind, left or right): the same, from what the camera shows."""
    c = _Search(-0.3, y)
    c.tick(c.cfg.search_near_steps)
    assert c.searching[0] and (c.twist == 0).all() and c.head[0, 2] == 0
    assert _pitch(c) == pytest.approx(c.cfg.search_near, abs=0.05)  # at the floor right before the feet
    c.tick(c.cfg.search_scan_steps - c.cfg.search_near_steps)
    assert (c.twist == 0).all() and _pitch(c) == pytest.approx(c.cfg.search_gaze, abs=0.05)
    c.tick(30)
    assert c.twist[0].tolist() == pytest.approx([0.0, 0.0, c.cfg.max_yaw_rate])
    assert c.head[0, 2] == pytest.approx(c.cfg.search_yaw)


def test_turns_to_the_side_it_went_out_of_view_on():
    c = _Search(0.25, -0.15)                        # ahead on the right, in view
    c.look_angle[:] = 0.1
    c.tick(c.cfg.look_steps)
    assert not c.searching[0] and c.twist[0, 2] < 0
    c.look_angle[:] = 2.0                           # out of view
    c.put(-0.2, -0.15)
    c.tick(c.cfg.look_forget + 2)
    assert c.searching[0] and c.twist[0].tolist() == pytest.approx([0.0, 0.0, -c.cfg.max_yaw_rate])
    assert c.head[0, 2] < 0
    c.put(-0.2, 0.15)                               # where it really is does not matter
    c.tick(c.cfg.search_memory - c.cfg.look_forget - 5)
    assert c.twist[0, 2] == pytest.approx(-c.cfg.max_yaw_rate)
    c.tick(10)                                      # forgotten: stand and look (at the feet first), then left
    assert (c.twist == 0).all()
    assert _pitch(c) == pytest.approx(c.cfg.search_near, abs=0.05)
    c.tick(c.cfg.search_scan_steps)
    assert c.twist[0, 2] == pytest.approx(c.cfg.max_yaw_rate)


def test_right_behind_the_turn_keeps_its_side():
    c = _Search(0.2, -0.05)
    c.look_angle[:] = 0.1
    c.tick(c.cfg.look_steps)
    c.look_angle[:] = 2.0
    turns = []
    for y in (-0.01, 0.01, -0.01, 0.01):            # atan2 jumps between -pi and +pi
        c.put(-0.3, y)
        c.tick()
        turns.append(c.twist[0, 2].item())
    assert not c.searching[0] and turns == pytest.approx([-c.cfg.max_yaw_rate] * 4)


def test_beyond_the_range_is_not_in_view():
    c = _Search(0.25, 0.0, look_range=1.2)
    c.look_angle[:], c.look_dist[:] = 0.0, 1.3
    c.tick(5)
    assert c.look[0] == 0 and c.searching[0]
    c.look_dist[:] = 1.1
    c.tick(5)
    assert c.look[0] == 5


def test_no_look_away_cost_while_searching():
    c = NS(mode=torch.tensor([mdp.BEAK_APPROACH] * 2), look_angle=torch.tensor([2.0, 2.0]),
           searching=torch.tensor([True, False]))
    c.fresh = lambda: c
    env = NS(command_manager=NS(get_term=lambda name: c))
    assert mdp.beak_look_away(env).tolist() == [0.0, 1.0]


def test_wide_box_is_clear_of_the_duck_the_block_and_the_way():
    g = torch.Generator().manual_seed(0)
    n = 4000
    start = torch.zeros(n, 2)
    r = torch.rand(n, generator=g) * 0.35 + 0.15
    a = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    block = r.unsqueeze(-1) * torch.stack((torch.cos(a), torch.sin(a)), -1)
    stand = block * ((r - 0.09) / r).unsqueeze(-1)
    held, between = torch.rand(n, generator=g) < 0.35, torch.rand(n, generator=g) < 0.5
    torch.manual_seed(0)
    p = mdp.wide_box_xy(start, block, stand, held, between, (0.25, 0.90), 1.1)
    assert torch.isfinite(p).all()
    assert ((p - start).norm(dim=-1) >= 0.20 - 1e-6).all()
    assert ((p - stand).norm(dim=-1) <= 1.1 + 1e-6).all()
    free = ~held
    assert ((p - block).norm(dim=-1)[free] >= 0.15 - 1e-6).all()
    t = ((p * stand).sum(-1) / (stand * stand).sum(-1)).clamp(0, 1)
    assert ((p - t.unsqueeze(-1) * stand).norm(dim=-1)[free] >= 0.15 - 1e-6).all()
    far = between & free                            # on the far side of the duck from the block
    cos = (-(p * block).sum(-1) / (p.norm(dim=-1) * block.norm(dim=-1)))[far]
    assert (cos >= math.cos(0.6) - 1e-4).all()
    side = (p * block).sum(-1) < 0                  # all directions occur in the other episodes
    assert 0.2 < side[~between & free].float().mean() < 0.8


class _Scene(_Search):
    """_Search with a robot standing at the origin, facing +x, bill tip 10 cm ahead and 5 cm up,
    so that the observation functions run."""

    def __init__(self, x, y, mode=mdp.BEAK_APPROACH, box=(0.6, 0.0)):
        super().__init__(x, y)
        self.mode = torch.tensor([mode])
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        self.robot = NS(data=NS(
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]), root_link_pos_w=torch.tensor([[0.0, 0.0, 0.12]]),
            root_link_quat_w=q, site_pose_w=torch.tensor([[[0.10, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]]]),
            root_link_ang_vel_b=torch.zeros(1, 3)))
        self._tip, self._feet = 0, [0]
        self._env.scene = NS(terrain=NS(env_origins=torch.zeros(1, 3)))
        self._env.command_manager = NS(get_term=lambda name: self)
        self.place(x, y, box)

    def place(self, x, y, box):
        """Block on the floor at (x, y), box opening at `box`, both seen from the trunk at 12 cm."""
        self.put(x, y)
        self.block_base = torch.tensor([[x, y, 0.014 - 0.12]])
        self.block_tip = torch.tensor([[x - 0.10, y, 0.014 - 0.05]])
        self.block_yaw4 = torch.tensor([[math.cos(4 * math.atan2(y, x)), math.sin(4 * math.atan2(y, x))]])
        self.block_up_base = torch.tensor([[0.0, 0.0, 1.0]])
        h = self.cfg.box_height
        self.box_base = torch.tensor([[box[0], box[1], h - 0.12]])
        self.box_tip = torch.tensor([[box[0] - 0.10, box[1], h - 0.05]])
        self.box_low_base = torch.tensor([[box[0], box[1], 0.28 * h - 0.12]])
        self.box_low_tip = torch.tensor([[box[0] - 0.10, box[1], 0.28 * h - 0.05]])
        self.box_yaw4 = torch.tensor([[math.cos(4 * math.atan2(box[1], box[0])), math.sin(4 * math.atan2(box[1], box[0]))]])

    def tick(self, n=1):  # the mode stays: no block in a bill here to carry
        mode = self.mode.clone()
        for _ in range(n):
            self._update_mode()
            self.mode = mode.clone()
            self._write_twist()
            self._write_head()

    def actor(self):
        return torch.cat((mdp.beak_privileged_obs(self._env, hide_when_blind=True),
                          mdp.beak_box_obs(self._env, hide_when_blind=True)), -1)


def _blind(c):
    """Never seen: past the first look (scan) it turns, blind."""
    c.tick(c.cfg.search_scan_steps + 2)
    assert c.searching.item() and c.blind().item()


@pytest.mark.parametrize("mode", [mdp.BEAK_APPROACH, mdp.BEAK_CARRY])
def test_blind_teacher_cannot_tell_where_the_target_is(mode):
    """The anti-cheat: while it searches with nothing remembered, the actor's inputs are the same
    wherever the block (APPROACH) or the box (CARRY) is, so it cannot learn to turn the short way;
    the critic's are not."""
    seen = []
    for target in ((-0.2, -0.35), (-0.3, 0.3), (0.0, -0.45)):  # right behind, left behind, right
        block, box = (target, (0.6, 0.0)) if mode == mdp.BEAK_APPROACH else ((0.1, 0.0), target)
        c = _Scene(*block, mode=mode, box=box)
        _blind(c)
        seen.append((c.actor(), mdp.beak_privileged_obs(c._env)))
    for actor, critic in seen[1:]:
        assert torch.equal(actor, seen[0][0])
        assert not torch.equal(critic, seen[0][1])


def test_the_ghost_is_no_real_target():
    """What the blind actor reads: upright, straight ahead (bearing 0) at ghost_block / ghost_box,
    the mode and contacts as they are. Not zeros: those read as a block in the beak."""
    c = _Scene(-0.2, -0.35)
    _blind(c)
    o = c.actor()[0]
    base, tip = torch.tensor([c.cfg.ghost_block, 0.0, 0.014 - 0.12]), torch.tensor([c.cfg.ghost_block - 0.10, 0.0, 0.014 - 0.05])
    assert torch.allclose(o[0:3], (5.0 * base).clamp(-5.0, 5.0), atol=1e-5)
    assert torch.allclose(o[3:6], (10.0 * tip).clamp(-5.0, 5.0), atol=1e-5)
    assert o[6:8].tolist() == [1.0, 0.0] and o[8:11].tolist() == [0.0, 0.0, 1.0]
    assert o[11:14].tolist() == [1.0, 0.0, 0.0]  # APPROACH


def test_what_it_has_seen_is_shown_again():
    """Seen once, the real target comes back: turning toward the remembered side is no cheat
    (the student's camera saw it too), nor is walking to it."""
    c = _Scene(-0.2, -0.35)
    _blind(c)
    hidden = c.actor()
    c.look_angle = torch.full((1,), 0.1)  # in view
    c.tick()
    assert not c.blind().item()
    assert not torch.equal(c.actor(), hidden)
    assert torch.allclose(c.actor()[0, 0:3] / 5.0, c.block_base[0])


def test_search_pitches_cover_the_floor_near_and_far():
    """Measured on the standing duck (diag/search_cover.py): at the feet 1.45 sees the standing
    point; turning, the block nods between far and near (every direction 8-55 cm), the box
    is looked for far (20-125 cm)."""
    cfg = mdp.BeakPlaceCommandCfg()
    assert cfg.search_near >= cfg.search_gaze_near > cfg.search_gaze > cfg.search_box_gaze
    c = _Scene(-0.2, -0.35)
    _blind(c)
    pitches = set()
    for _ in range(2 * cfg.search_nod_steps):
        c.tick()
        pitches.add(round(c.head[0, 1].item() - c.head[0, 0].item(), 3))
    assert {round(cfg.search_gaze, 3), round(cfg.search_gaze_near, 3)} <= pitches
    c = _Scene(0.1, 0.0, mode=mdp.BEAK_CARRY, box=(-0.5, -0.3))
    _blind(c)
    c.tick()
    assert _pitch(c) == pytest.approx(cfg.search_box_gaze)


def test_old_and_wide_placements_are_logged_apart():
    """Floor starts placed as before and placed around get their own success and end rates,
    to see whether the old skill holds while the new one is learned."""
    from mjlab.managers.command_manager import CommandTerm

    c = _Search(0.2, 0.0)
    c._env.num_envs = 4
    c._env.termination_manager = NS(terminated=torch.tensor([False, True, False, False]))
    c.held_start = torch.tensor([False, False, False, True])
    c.wide_start = torch.tensor([False, True, True, False])
    c.metrics = {"success": torch.tensor([1.0, 0.0, 1.0, 1.0])}
    c._logged = {}
    c._turn_s, c._turn_yaw, c._turn_drops, c._held_s = (torch.zeros(4) for _ in range(4))
    CommandTerm.reset, saved = (lambda self, env_ids: {}), CommandTerm.reset
    try:
        log = c.reset(torch.arange(4))
    finally:
        CommandTerm.reset = saved
    assert log["success_old"] == 1.0 and log["fell_old"] == 0.0
    assert log["success_wide"] == 0.5 and log["fell_wide"] == 0.5
    assert log["success_held_start"] == 1.0
    assert log["carry_turn_s"] == 0.0 and "carry_turn_rate" not in log  # nobody was told to turn


def test_turning_with_the_block_is_logged_over_all_episodes():
    """carry_turn_rate: yaw rate the way it was told, over the seconds it was told to turn with
    the block; drops in that time per minute; held_s finds a duck that never carries."""
    from mjlab.managers.command_manager import CommandTerm

    c = _Search(0.2, 0.0)
    c._env.num_envs = 4
    c._env.termination_manager = NS(terminated=torch.zeros(4, dtype=torch.bool))
    c.held_start, c.wide_start = torch.tensor([False, False, True, True]), torch.tensor([False, True, False, False])
    c.metrics, c._logged = {"success": torch.zeros(4)}, {}
    c._turn_s = torch.tensor([0.0, 2.0, 2.0, 0.0])
    c._turn_yaw = torch.tensor([0.0, 1.2, 2.0, 0.0])
    c._turn_drops = torch.tensor([0.0, 1.0, 1.0, 0.0])
    c._held_s = torch.tensor([1.0, 0.5, 2.5, 0.0])
    CommandTerm.reset, saved = (lambda self, env_ids: {}), CommandTerm.reset
    try:
        log = c.reset(torch.arange(4))
    finally:
        CommandTerm.reset = saved
    assert log["carry_turn_s"] == pytest.approx(1.0) and log["held_s"] == pytest.approx(1.0)
    assert log["carry_turn_rate"] == pytest.approx(0.8)            # 3.2 rad in 4 s
    assert log["carry_turn_drops_per_min"] == pytest.approx(30.0)  # 2 drops in 4 s


@pytest.mark.parametrize("mode", [mdp.BEAK_APPROACH, mdp.BEAK_PICK, mdp.BEAK_HELD])
def test_unseen_box_is_hidden_before_it_carries(mode):
    """Picking the block up and standing, the actor cannot see where a box is that the camera
    has not shown for search_memory steps (it stands ghost_box_early ahead), even when it is
    not searching; the critic can. A box seen since is shown."""
    seen = []
    for box in ((-0.4, -0.3), (0.5, 0.2)):
        c = _Scene(0.1, 0.0, mode=mode, box=box)
        c.look_angle = torch.full((1,), 0.1)  # the block in view: not searching
        c.tick()
        assert not c.blind().item()
        o = mdp.beak_box_obs(c._env, hide_when_blind=True, hide_unseen_box=True)
        seen.append((o, mdp.beak_box_obs(c._env)))
        assert torch.allclose(o[0, 3:6], torch.tensor([5.0 * c.cfg.ghost_box_early, 0.0, 5.0 * (c.cfg.box_height - 0.12)]), atol=1e-5)
        c.box_look_angle = torch.full((1,), 0.1)  # the box comes into view ...
        c.tick()
        c.box_look_angle = torch.full((1,), 2.0)  # ... and goes: remembered for search_memory steps
        c.tick(c.cfg.search_memory - 1)
        assert torch.equal(mdp.beak_box_obs(c._env, hide_when_blind=True, hide_unseen_box=True), mdp.beak_box_obs(c._env))
        c.tick(2)
        assert torch.equal(mdp.beak_box_obs(c._env, hide_when_blind=True, hide_unseen_box=True), o)
    assert torch.equal(seen[0][0], seen[1][0]) and not torch.equal(seen[0][1], seen[1][1])


def test_eased_start_switches_to_the_wide_task_300_iterations_after_teacher_two():
    """Fallback for the first iterations: 30% wide scenes and action_rate -0.6, then the wide
    task's values, at an absolute step (a plain resume restores teacher two's counter)."""
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV

    ease, wide = load_env_cfg("Mjlab-BeakPlaceWideEase-Flat-MicroDuck"), load_env_cfg("Mjlab-BeakPlaceWide-Flat-MicroDuck")
    switch = place.TEACHER_TWO_STEPS + 300 * NUM_STEPS_PER_ENV
    rate = ease.curriculum["action_rate_weight"].params["weight_stages"]
    assert rate == [{"step": 0, "weight": -0.6}, {"step": switch, "weight": wide.rewards["action_rate_l2"].weight}]
    assert ease.rewards["action_rate_l2"].weight == -0.6 and ease.events["reset_block"].params["wide_prob"] == 0.3
    stages = ease.curriculum["wide_placement"].params["param_stages"]
    assert [st["params"]["wide_prob"] for st in stages] == [0.3, place.WIDE_PROB] and stages[1]["step"] == switch
    env = NS(common_step_counter=switch + 1, event_manager=NS(get_term_cfg=lambda name: NS(params=p)))
    p = {"wide_prob": 0.3}
    mdp.event_params_curriculum(env, None, "reset_block", stages)
    assert p["wide_prob"] == place.WIDE_PROB
    for name in ease.observations["actor"].terms:  # otherwise the same task
        assert ease.observations["actor"].terms[name].params == wide.observations["actor"].terms[name].params


# ── Turn variant (Mjlab-BeakPlaceWideTurn): turning with the block paid at once ──

TURN = "Mjlab-BeakPlaceWideTurn-Flat-MicroDuck"


def test_turn_variant_changes_only_the_search_with_the_block():
    cfg, wide = load_env_cfg(TURN), load_env_cfg(TASK)
    rl = load_rl_cfg(TURN)
    assert rl.experiment_name == "beak_place"  # --agent.load-run finds wide1b there
    assert rl.algorithm.entropy_coef == place.ENTROPY_COEF == 0.003
    for g in ("actor", "critic"):               # the same network inputs: a plain resume
        assert list(cfg.observations[g].terms) == list(wide.observations[g].terms)
    assert cfg.commands["beak"] == replace(wide.commands["beak"], carry_scan_steps=place.CARRY_SCAN_STEPS)
    assert wide.commands["beak"].carry_scan_steps is None
    assert set(cfg.rewards) == set(wide.rewards) | {"beak_search_turn"}
    for name, term in wide.rewards.items():
        assert cfg.rewards[name].weight == term.weight, name
    stage = cfg.rewards["beak_stage"].params
    assert stage["values"] == wide.rewards["beak_stage"].params["values"]
    assert stage["carry_search"] == place.CARRY_SEARCH_STAGE and "carry_search" not in wide.rewards["beak_stage"].params
    turn, base = cfg.rewards["beak_search_turn"], cfg.rewards["track_angular_velocity"]
    assert turn.params == {"std": base.params["std"], "command_name": base.params["command_name"]}
    # Per step, of the stage and the turn: dropped 0 < standing still with it < turning < box in view.
    still = place.CARRY_SEARCH_STAGE
    turning = still + turn.weight + base.weight
    assert 0.0 < still <= place.STAGE_BONUS[mdp.BEAK_HELD] and still < turning < place.STAGE_BONUS[mdp.BEAK_CARRY]


def test_carry_search_pays_less_until_the_box_is_seen():
    c = NS(mode=torch.tensor([mdp.BEAK_HELD, mdp.BEAK_CARRY, mdp.BEAK_CARRY, mdp.BEAK_APPROACH, mdp.BEAK_PLACE]),
           searching=torch.tensor([False, True, False, True, False]))
    c.fresh = lambda: c
    env = NS(device="cpu", command_manager=NS(get_term=lambda name: c))
    v = place.STAGE_BONUS
    assert mdp.beak_stage(env, v).tolist() == [v[2], v[3], v[3], v[0], v[4]]
    assert mdp.beak_stage(env, v, carry_search=8.0).tolist() == [v[2], 8.0, v[3], v[0], v[4]]


def test_search_turn_pays_only_for_turning_with_the_block_as_told():
    mode = torch.tensor([mdp.BEAK_CARRY] * 4 + [mdp.BEAK_APPROACH])
    c = NS(mode=mode, searching=torch.tensor([True, True, True, False, True]),
           scanning=lambda: torch.tensor([False, False, True, False, False]))
    c.fresh = lambda: c
    twist = torch.tensor([[0.0, 0.0, 0.8]] * 5)
    w = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.0], [0.0, 0.0, 0.8], [0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    env = NS(command_manager=NS(get_term=lambda name: c, get_command=lambda name: twist),
             scene={"robot": NS(data=NS(root_link_ang_vel_b=w))})
    r = mdp.beak_search_turn(env, std=math.sqrt(0.5))
    assert r[0].item() == pytest.approx(1.0)                      # turning as told
    assert r[1].item() == pytest.approx(math.exp(-0.64 / 0.5))   # standing still: 0.28
    assert r[2:].tolist() == [0.0, 0.0, 0.0]                      # standing to look, box in view, no block


def test_with_the_block_it_looks_shorter_before_it_turns():
    """CARRY stands carry_scan_steps to look, APPROACH still search_scan_steps; the seconds it is
    told to turn with the block and how fast it does are counted for the log."""
    for mode, steps in ((mdp.BEAK_CARRY, place.CARRY_SCAN_STEPS), (mdp.BEAK_APPROACH, mdp.BeakPlaceCommandCfg().search_scan_steps)):
        c = _Scene(-0.2, -0.35, mode=mode, box=(-0.5, -0.3))
        c.cfg = replace(c.cfg, carry_scan_steps=place.CARRY_SCAN_STEPS)
        c.touch[:] = True                                   # the block in the beak: nothing drops
        c.block_tip = torch.tensor([[-0.005, 0.0, -0.01]])
        c.tick(steps)
        assert c.searching.item() and c.twist[0, 2].item() == 0.0
        c.tick()
        assert c.twist[0, 2].item() == pytest.approx(c.cfg.max_yaw_rate)
    c.robot.data.root_link_ang_vel_b = torch.tensor([[0.0, 0.0, 0.4]])
    c.mode = torch.tensor([mdp.BEAK_CARRY])
    c._turn_s.zero_()
    c._turn_yaw.zero_()
    c.tick(10)
    assert c._turn_s.item() == pytest.approx(0.2) and c._turn_yaw.item() == pytest.approx(0.08)
    assert c._turn_drops.item() == 0.0 and c._held_s.item() == 0.0


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_min_action_std_raises_the_legs_only(std_type):
    from mjlab_microduck import layout

    legs = list(layout.LEGS)
    std = torch.full((layout.ACTION_LEN,), 0.2)
    std[layout.MOUTH], std[legs[0]] = 0.05, 0.35
    if std_type == "scalar":
        dist = NS(std_type="scalar", std_param=torch.nn.Parameter(std.clone()))
    else:
        dist = NS(std_type="log", log_std_param=torch.nn.Parameter(std.log()))
    before, after = mdp.raise_leg_std(NS(distribution=dist), 0.30)
    now = dist.std_param.detach() if std_type == "scalar" else dist.log_std_param.detach().exp()
    assert now[legs].tolist() == pytest.approx([0.35] + [0.30] * (len(legs) - 1))
    others = [i for i in range(layout.ACTION_LEN) if i not in legs]  # head and mouth untouched
    assert now[others].tolist() == pytest.approx(std[others].tolist())
    assert before[0] == pytest.approx(0.35) and min(before) == pytest.approx(0.2) and min(after) == pytest.approx(0.30)
