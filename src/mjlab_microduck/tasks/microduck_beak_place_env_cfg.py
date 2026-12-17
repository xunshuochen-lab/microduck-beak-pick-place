"""Microduck BeakPlace task (2026-12, simulation only) — the whole job: walk to a block,
pick it up with the beak, carry it to an open box, let it fall in.

Second teacher of the beak family (see microduck_beak_pick_env_cfg.py), built on the first
and warm-started from it: same network inputs plus 16 columns about the box appended at the
end (scripts/beak_warm_start.py --place). One policy does the whole chain, so one student can
be distilled from it.

  - Modes after HELD: CARRY (walk to the box: the velocity rewards again), PLACE (bend over
    it until the block hangs over the opening, then the beak is told to open), DONE (block in
    the box: stand up). A block dropped anywhere else sends the env back to APPROACH.
  - The box stands 24-50 cm beyond the place where the block is picked up, so that a head
    camera looking at the block or straight ahead has it in view.
  - Practised backwards, like the standing up: first mostly episodes that start at the box
    with the block in the beak, later mostly the whole chain.

Measured before training (CPU, 2026-12-14): box centre 100-120 mm ahead of the feet, block
80-120 mm up: CoM >= 17 mm inside the soles, no wall touched. The block drops out within
0.2 s of the beak opening at every bill angle.

Wide variant (Mjlab-BeakPlaceWide, 2026-12-15), continued from teacher two (place3) for the
student: when a student drove for 1-2 s, the block was beside or behind it (median 66 deg off
straight ahead, teacher two never more than ~20) or at its feet, and teacher two, handed the
controls there, fell or failed in half of the episodes. Half of the episodes now start like
that: block anywhere around the duck, 11-50 cm away; the box anywhere, often on the far side
of the duck from the block, up to 1.1 m from where the block is picked up. A target out of
view is searched for by turning on the spot (BeakPickCommand, cfg.search), only from what the
camera has shown; while nothing is remembered the actor's own inputs hide the target as well,
so it cannot learn to turn the short way (before it carries the block too, a box it has not
seen for 2 s is hidden: it cannot turn toward an unseen box while it stands up). The other half keep teacher two's last placements.
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

from mjlab_microduck.robot.microduck_constants import BEAK_BOX_CFG, BOX_HEIGHT, BOX_INNER_HALF
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.mdp import BEAK_APPROACH, BEAK_CARRY, BEAK_DONE, BEAK_HELD, BEAK_PICK, BEAK_PLACE
from mjlab_microduck.tasks.microduck_beak_pick_env_cfg import (
    BLOCK_STAGES,
    MicroduckBeakPickRlCfg,
    make_microduck_beak_pick_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV

EPISODE_LENGTH_S = 15.0

# APPROACH, PICK, HELD, CARRY, PLACE, DONE. With the other terms: ~10 / 8-12 / 12-34 / ~36 /
# 38-46 / ~57 per step.
STAGE_BONUS = (0.0, 5.0, 8.0, 26.0, 36.0, 46.0)

# (iteration, share that starts with the block in the beak, share of those that starts at the
# box, distance of the box [m], bearing [rad], heading error of the box [rad])
BOX_STAGES = (
    (0, 0.60, 0.50, (0.24, 0.42), 0.35, 0.30),
    (500, 0.35, 0.30, (0.24, 0.50), 0.45, 0.35),
)
ACTION_RATE_STAGES = ((0, -0.6), (400, -1.0))

# Wide variant: share of wide episodes, distances [m], longest episode, view range of the
# camera targets [m] (the student's depth image must reach as far).
WIDE_PROB = 0.5
WIDE_BLOCK_DISTANCE = (0.11, 0.50)  # from the trunk (the feet end at 8 cm); the nodding camera sees 11-50 cm
WIDE_BOX_DISTANCE = (0.25, 0.90)
WIDE_BETWEEN_PROB = 0.5
WIDE_MAX_FROM_STAND = 1.1
WIDE_LOOK_RANGE = 1.2
WIDE_EPISODE_LENGTH_S = 30.0        # a full turn takes 8 s, twice in the worst case
WIDE_FINISH_S = 2.0                 # standing after the drop, then the episode ends (time-out)
WIDE_SCENE_DISTANCE = 2.5           # block/box farther from the duck: shot out of the scene
# The eased start (BeakPlaceWideEase), only if the plain one loses the old skill or learns slowly:
# fewer wide scenes and a lighter action_rate for the first iterations after teacher two.
TEACHER_TWO_STEPS = 36_024          # common_step_counter in place3/model_1499.pt: a plain resume restores it
WIDE_EASE_ITERATIONS = 300
WIDE_EASE_PROB = 0.3
WIDE_EASE_ACTION_RATE = -0.6
# The returns are several times the pick-up's, and PPO normalizes the advantages: with 0.01 the
# entropy bonus outweighed action_rate, the noise grew 0.4 -> 0.9 and the success fell again (place1).
ENTROPY_COEF = 0.003

# Turn variant (Mjlab-BeakPlaceWideTurn, 2026-12-15), continued from wide1b: with the block in
# the beak and the box out of view it stood still (0.01 of the 0.8 rad/s told, 17 s an
# episode, wide 15%). Per step, of the stage and the turn: block dropped 0 < standing still
# with it 8 < turning with it as told 8 + 10 < box in view 26 (CARRY) -> 46.
CARRY_SEARCH_STAGE = 8.0   # beak_stage in CARRY while the box is searched for (HELD's value)
SEARCH_TURN_WEIGHT = 8.0   # beak_search_turn; with track_angular_velocity's 2: 10 for the turn
CARRY_SCAN_STEPS = 20      # 0.4 s standing to look before the turn (APPROACH: 1.2 s)


def make_microduck_beak_place_env_cfg(play: bool = False, vision: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_beak_pick_env_cfg(play=play, vision=vision)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.scene.entities = {**cfg.scene.entities, "box": BEAK_BOX_CFG}
    cfg.sim.nconmax = 90
    cfg.sim.njmax = 500

    cfg.commands = {
        **cfg.commands,
        "beak": microduck_mdp.BeakPlaceCommandCfg(box_inner=BOX_INNER_HALF, box_height=BOX_HEIGHT),
    }
    for group in ("actor", "critic"):
        cfg.observations[group].terms["beak_box"] = ObservationTermCfg(func=microduck_mdp.beak_box_obs)

    # ── Rewards: the pick-up's, opened for the new modes, plus two ────────────
    gate, r = microduck_mdp.beak_gated, cfg.rewards
    walk, stand = (BEAK_APPROACH, BEAK_CARRY), (BEAK_HELD, BEAK_DONE)
    for name, func, modes in (
        ("track_linear_velocity", _plain(r["track_linear_velocity"].func), walk),
        ("track_angular_velocity", _plain(r["track_angular_velocity"].func), walk),
        ("pose", _plain(r["pose"].func), walk),
        ("upright", _plain(r["upright"].func), (*walk, *stand)),
        ("head_pose_tracking", _plain(r["head_pose_tracking"].func), (*walk, *stand)),
        ("feet_planted", microduck_mdp.feet_grounded_reward, (BEAK_PICK, BEAK_PLACE, *stand)),
        ("stand_up", microduck_mdp.pose_target_match, stand),
    ):
        r[name].func = gate(func, modes)
    r["beak_stage"].params["values"] = STAGE_BONUS
    r["beak_head_lean"].params["modes"] = (BEAK_HELD, BEAK_PLACE)
    r["beak_held_shake"].params["modes"] = (BEAK_HELD, BEAK_PLACE, BEAK_DONE)
    r["beak_over_box"] = RewardTermCfg(func=microduck_mdp.beak_over_box, weight=8.0)
    r["beak_box_knocked"] = RewardTermCfg(func=microduck_mdp.beak_box_knocked, weight=-8.0)
    # Gentle, not only fast (each step saved is worth ~20): place2 leaned on the wall of the
    # box (over 10 deg in a quarter of the episodes) and hopped into both bends.
    r["beak_box_tilt"] = RewardTermCfg(func=microduck_mdp.beak_box_tilt, weight=-20.0)
    r["beak_hop"] = RewardTermCfg(func=microduck_mdp.beak_hop, weight=-4.0)

    # ── Events ────────────────────────────────────────────────────────────────
    _, near, distance, bearing, yaw = BLOCK_STAGES[-1]  # known from the first teacher
    _, held, at_box, box_distance, box_bearing, box_yaw = BOX_STAGES[-1 if play else 0]
    cfg.events["reset_block"].params.update(
        near_prob=0.0 if play else near, distance=distance, max_bearing=bearing, max_yaw=yaw,
        held_prob=0.0 if play else held)
    events = {}
    for name, term in cfg.events.items():
        events[name] = term
        if name == "reset_block":
            events["reset_box"] = EventTermCfg(
                func=microduck_mdp.reset_beak_box, mode="reset",
                params={"distance": box_distance, "max_bearing": box_bearing, "max_yaw": box_yaw,
                        "at_box_prob": 0.0 if play else at_box})
    cfg.events = events
    cfg.terminations["box_bad"] = TerminationTermCfg(
        func=microduck_mdp.block_state_is_bad, time_out=False, params={"asset_name": "box"})

    # ── Curriculum ────────────────────────────────────────────────────────────
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": it * NUM_STEPS_PER_ENV, "weight": w} for it, w in ACTION_RATE_STAGES]
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_STAGES[0][1]
    if not play:
        steps = [it * NUM_STEPS_PER_ENV for it, *_ in BOX_STAGES]
        cfg.curriculum["block_placement"] = CurriculumTermCfg(
            func=microduck_mdp.event_params_curriculum,
            params={"event_name": "reset_block", "param_stages": [
                {"step": s, "params": {"held_prob": b[1]}} for s, b in zip(steps, BOX_STAGES)]})
        cfg.curriculum["box_placement"] = CurriculumTermCfg(
            func=microduck_mdp.event_params_curriculum,
            params={"event_name": "reset_box", "param_stages": [
                {"step": s, "params": {"at_box_prob": b[2], "distance": b[3], "max_bearing": b[4], "max_yaw": b[5]}}
                for s, b in zip(steps, BOX_STAGES)]})
    return cfg


def make_microduck_beak_place_wide_env_cfg(play: bool = False, vision: bool = False) -> ManagerBasedRlEnvCfg:
    """Teacher two's task in more situations (module docstring). For a run continued from
    teacher two: every curriculum at its last stage from the first iteration."""
    cfg = make_microduck_beak_place_env_cfg(play=play, vision=vision)
    cfg.episode_length_s = WIDE_EPISODE_LENGTH_S
    cfg.commands["beak"] = replace(cfg.commands["beak"], search=True, look_range=WIDE_LOOK_RANGE)
    for name in ("beak_privileged", "beak_box"):  # the actor only: the critic may know
        term = cfg.observations["actor"].terms[name]
        extra = {"hide_unseen_box": True} if name == "beak_box" else {}
        cfg.observations["actor"].terms[name] = replace(term, params={**term.params, "hide_when_blind": True, **extra})
    _, near, distance, bearing, yaw = BLOCK_STAGES[-1]
    _, held, at_box, box_distance, box_bearing, box_yaw = BOX_STAGES[-1]
    cfg.events["reset_block"].params.update(
        near_prob=0.0 if play else near, distance=distance, max_bearing=bearing, max_yaw=yaw,
        held_prob=0.0 if play else held, wide_prob=WIDE_PROB, wide_distance=WIDE_BLOCK_DISTANCE)
    cfg.events["reset_box"].params.update(
        distance=box_distance, max_bearing=box_bearing, max_yaw=box_yaw, at_box_prob=0.0 if play else at_box,
        wide_distance=WIDE_BOX_DISTANCE, between_prob=WIDE_BETWEEN_PROB, max_from_stand=WIDE_MAX_FROM_STAND)
    for name in ("block_placement", "box_placement"):
        cfg.curriculum.pop(name, None)
    final = ACTION_RATE_STAGES[-1][1]
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [{"step": 0, "weight": final}]
    cfg.rewards["action_rate_l2"].weight = final
    for name in ("block_bad", "box_bad"):
        cfg.terminations[name].params["max_distance"] = WIDE_SCENE_DISTANCE
    cfg.terminations["finished"] = TerminationTermCfg(
        func=microduck_mdp.beak_finished, time_out=True, params={"after_s": WIDE_FINISH_S})
    return cfg


def make_microduck_beak_place_wide_ease_env_cfg(play: bool = False, vision: bool = False) -> ManagerBasedRlEnvCfg:
    """The wide task with an eased start: WIDE_EASE_PROB wide scenes and action_rate
    WIDE_EASE_ACTION_RATE until WIDE_EASE_ITERATIONS after teacher two's last iteration (absolute
    steps: also right when resumed from a wide run before that), then the wide task's values."""
    cfg = make_microduck_beak_place_wide_env_cfg(play=play, vision=vision)
    switch = TEACHER_TWO_STEPS + WIDE_EASE_ITERATIONS * NUM_STEPS_PER_ENV
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": WIDE_EASE_ACTION_RATE}, {"step": switch, "weight": ACTION_RATE_STAGES[-1][1]}]
    cfg.rewards["action_rate_l2"].weight = WIDE_EASE_ACTION_RATE
    cfg.events["reset_block"].params["wide_prob"] = WIDE_EASE_PROB
    cfg.curriculum["wide_placement"] = CurriculumTermCfg(
        func=microduck_mdp.event_params_curriculum,
        params={"event_name": "reset_block", "param_stages": [
            {"step": 0, "params": {"wide_prob": WIDE_EASE_PROB}}, {"step": switch, "params": {"wide_prob": WIDE_PROB}}]})
    return cfg


def make_microduck_beak_place_wide_turn_env_cfg(play: bool = False, vision: bool = False) -> ManagerBasedRlEnvCfg:
    """The wide task, turning with the block paid at once (see CARRY_SEARCH_STAGE): in CARRY while
    the box is searched for, beak_stage pays CARRY_SEARCH_STAGE and the commanded turn pays
    SEARCH_TURN_WEIGHT more; the duck stands CARRY_SCAN_STEPS before it turns with the block. A
    run resumed from wide1b also raises its leg noise (MICRODUCK_MIN_ACTION_STD=0.30, mdp.py Patch 7)."""
    cfg = make_microduck_beak_place_wide_env_cfg(play=play, vision=vision)
    cfg.commands["beak"] = replace(cfg.commands["beak"], carry_scan_steps=CARRY_SCAN_STEPS)
    stage = cfg.rewards["beak_stage"]
    cfg.rewards["beak_stage"] = replace(stage, params={**stage.params, "carry_search": CARRY_SEARCH_STAGE})
    turn = cfg.rewards["track_angular_velocity"]
    cfg.rewards["beak_search_turn"] = RewardTermCfg(
        func=microduck_mdp.beak_search_turn, weight=SEARCH_TURN_WEIGHT,
        params={"std": turn.params["std"], "command_name": turn.params["command_name"]})
    return cfg


def _plain(func):
    """The function or class that beak_gated wrapped."""
    return func.__mro__[1] if isinstance(func, type) else func.__wrapped__


MicroduckBeakPlaceRlCfg = replace(
    MicroduckBeakPickRlCfg, experiment_name="beak_place", run_name="beak_place", save_interval=100, max_iterations=1_500,
    algorithm=replace(MicroduckBeakPickRlCfg.algorithm, entropy_coef=ENTROPY_COEF))
# Same experiment folder: --agent.load-run finds teacher two there.
MicroduckBeakPlaceWideRlCfg = replace(MicroduckBeakPlaceRlCfg, run_name="wide", max_iterations=1_000)
MicroduckBeakPlaceWideTurnRlCfg = replace(MicroduckBeakPlaceWideRlCfg, run_name="wide_turn", max_iterations=500)
