"""Microduck BeakPick task (2026-12, simulation only) — walk to a block, pick it up
with the beak, stand up with it.

Teacher / student: this is the TEACHER's env. Its actor reads the block's true pose
(`beak_privileged_obs`, 16 columns appended after the 65-D layout), so it is NOT part
of the hot-swap family. The student (head depth camera + proprioception, 1-D temporal
convolution) is distilled from it.

How it is put together
  - Built on the velocity recipe (robot DR, observation noise / delays, gait rewards)
    and warm-started from a walking policy (scripts/beak_warm_start.py): the block's
    position is turned into the twist / head / mouth commands the walker already obeys
    (mdp.BeakPickCommand), which brings it to the block with the head looking at it.
  - Three modes: APPROACH (velocity rewards), PICK (bend down, open beak over the
    block), HELD (both bills on the block: stand up). Rewards are gated by mode and
    every stage pays more per step than the one before (~10 / 8-12 / 12-34). The walking
    posture terms are off in PICK: the crouch has the trunk 50 deg forward.
  - Standing up with the block is practised from the first iteration: HELD_PROB of the
    episodes begin with the block in the beak, anywhere between the crouch and standing.
    probe1 (2026-12-14, 600 iterations, without it, HELD paying 14 and the lift 6) caught
    the block in 97% of the episodes and never stood up: it squatted to 57 mm with the
    beak on the floor as a third leg, and held still there for 19.8 per step.
  - The student only has the head camera, so the teacher has to use its head the same way:
    no walking command and no PICK before the block was in view, and costs for looking away
    and for lunging. Without them it walked with the block out of view and still picked it
    up in 97% of the episodes (long1, 2026-12-14): a good score, useless to distil from.
  - Not a scripted grasp: the beak contact is physical (friction between two plates and
    a free block). It needs the elliptic cone + impratio 10: with the default cone the
    block slides out of every grasp (measured, see robot/microduck_constants.py).

Measured before training (CPU, 2026-12-14)
  - A 20 x 20 x 28 mm block is held through shaking when >= 16 mm of it is inside the
    beak (12 mm: standing still only), up to 30 g, off centre by up to 30 mm, turned by
    up to 35 deg; at 45 deg its diagonal does not fit. 24 mm thick never goes in far enough.
  - There is a chain of statically stable poses from the crouch to standing with the block
    in the beak (BEAK_RISE_DEG): trunk 92 -> 117 mm, CoM >= 18 mm inside the soles.
  - The crouch with the bill tip 60-80 mm ahead of the toes keeps the CoM ~17 mm inside
    the soles (45-50 mm ahead: 15 mm, and the bill points backwards).
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import CameraSensorCfg, ContactMatch, ContactSensorCfg

from mjlab_microduck import layout
from mjlab_microduck.robot.microduck_constants import (
    BEAK_BLOCK_CFG,
    BLOCK_HALF,
    MICRODUCK_BEAK_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.mdp import BEAK_APPROACH, BEAK_HELD, BEAK_PICK
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

EPISODE_LENGTH_S = 10.0

# Block placement stages (iteration, share at the standing point, distance [m], bearing
# [rad], block heading error [rad]). Far from the start: for a run that continues from long1,
# which can pick up and stand up but has to learn to walk with its eyes on the block. (From
# the bare walker: 0.7 at the standing point and 12-22 cm, farther at 800 and 1500.)
BLOCK_STAGES = (
    (0, 0.5, (0.12, 0.30), 0.3, 0.25),
    (500, 0.3, (0.15, 0.35), 0.4, 0.35),
)
BLOCK_SIZE_SCALE = (0.93, 1.0)      # thickness / width: 18.6-20 mm
BLOCK_MASS_SCALE = (0.7, 1.8)       # 8-22 g
BLOCK_FRICTION = (0.8, 1.2)

# Action smoothing, for a run that continues from an earlier teacher (it can already pick up
# and stand up): up to the walker's own -1.0. From the bare walker start at -0.1 instead: with fresh
# exploration noise a heavy weight makes "do nothing" win. But -0.1 for 600 iterations let
# probe2 shake (action std 0.4 -> 1.16) until the block fell out.
ACTION_RATE_STAGES = ((0, -0.4), (500, -0.6), (1000, -1.0))

STAGE_BONUS = (0.0, 5.0, 8.0)       # APPROACH, PICK, HELD
HELD_PROB = 0.3                     # episodes that start with the block in the beak
PUSH_RANGE = (-0.1, 0.1)            # m/s (velocity: +-0.3); a grasp is a precision task


def make_microduck_beak_pick_env_cfg(play: bool = False, vision: bool = False) -> ManagerBasedRlEnvCfg:
    """`vision` adds the student's 64 x 64 head depth camera (env.scene["eye_depth"])."""
    cfg = make_microduck_velocity_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Scene and physics ─────────────────────────────────────────────────────
    cfg.scene.entities = {"robot": MICRODUCK_BEAK_ROBOT_CFG, "block": BEAK_BLOCK_CFG}  # robot first
    touch = [
        ContactSensorCfg(
            name=f"beak_{side}_block",
            primary=ContactMatch(mode="geom", pattern=rf"^beak_{side}_collision$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="block", entity="block"),
            fields=("found",), reduce="netforce", num_slots=1,
        )
        for side in ("upper", "jaw")
    ]
    head_ground = ContactSensorCfg(
        name="head_ground",
        primary=ContactMatch(mode="subtree", pattern="bottom_head_shell", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"), reduce="netforce", num_slots=1,
    )
    cfg.scene.sensors = (*cfg.scene.sensors, *touch, head_ground)
    if vision:
        cfg.scene.sensors += (CameraSensorCfg(
            name="eye_depth", camera_name="robot/eye", width=64, height=64, data_types=("depth",),
            use_textures=False, enabled_geom_groups=(0, 1, 2)),)  # no collision geoms (3)
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 10.0
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30
    cfg.sim.nconmax = 60
    cfg.sim.njmax = 400

    # ── Commands: the velocity slots, written from the block's position ───────
    body_pose = cfg.commands["body_pose"]
    cfg.commands = {
        "beak": microduck_mdp.BeakPickCommandCfg(),
        "twist": microduck_mdp.BeakSliceCommandCfg(attr="twist"),
        "head_pose": microduck_mdp.BeakSliceCommandCfg(attr="head"),
        "body_pose": body_pose,  # unused slot: keeps its tiny sampling range
        "mouth": microduck_mdp.BeakSliceCommandCfg(attr="mouth"),
    }

    # ── Observations: 65-D layout + what only the simulator knows ─────────────
    for group in ("actor", "critic"):
        cfg.observations[group].terms["beak_privileged"] = ObservationTermCfg(
            func=microduck_mdp.beak_privileged_obs)
    cfg.observations["critic"].terms["beak_critic"] = ObservationTermCfg(func=microduck_mdp.beak_critic_obs)

    # ── Rewards ───────────────────────────────────────────────────────────────
    gate = microduck_mdp.beak_gated
    for name, modes in (
        ("track_linear_velocity", (BEAK_APPROACH,)),
        ("track_angular_velocity", (BEAK_APPROACH,)),
        ("pose", (BEAK_APPROACH,)),
        ("upright", (BEAK_APPROACH, BEAK_HELD)),
        ("head_pose_tracking", (BEAK_APPROACH, BEAK_HELD)),
    ):
        cfg.rewards[name].func = gate(cfg.rewards[name].func, modes)
    del cfg.rewards["head_pose_bias"]
    del cfg.rewards["body_pose_tracking"]
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_STAGES[0][1]

    cfg.rewards["beak_stage"] = RewardTermCfg(
        func=microduck_mdp.beak_stage, weight=1.0, params={"values": STAGE_BONUS})
    # 3.5, not more: hovering 1 cm over the block must not pay more than having it.
    cfg.rewards["beak_reach"] = RewardTermCfg(func=microduck_mdp.beak_reach, weight=3.5)
    cfg.rewards["beak_point_down"] = RewardTermCfg(func=microduck_mdp.beak_point_down, weight=1.0)
    cfg.rewards["beak_lift"] = RewardTermCfg(func=microduck_mdp.beak_lift, weight=16.0)
    # No third leg, no folded squat (soft joint limits: x3 the walker's weight).
    cfg.rewards["beak_head_lean"] = RewardTermCfg(func=microduck_mdp.beak_head_lean, weight=-2.0)
    cfg.rewards["beak_trunk_low"] = RewardTermCfg(func=microduck_mdp.beak_trunk_low, weight=-2.0)
    cfg.rewards["dof_pos_limits"].weight = -3.0
    cfg.rewards["beak_held_shake"] = RewardTermCfg(func=microduck_mdp.beak_held_shake, weight=-4.0)
    # What makes it a teacher for a duck with a camera: eyes on the target, no lunging.
    cfg.rewards["beak_look_away"] = RewardTermCfg(func=microduck_mdp.beak_look_away, weight=-4.0)
    cfg.rewards["beak_rush"] = RewardTermCfg(func=microduck_mdp.beak_rush, weight=-3.0)
    cfg.rewards["feet_planted"] = RewardTermCfg(
        func=gate(microduck_mdp.feet_grounded_reward, (BEAK_PICK, BEAK_HELD)), weight=2.0,
        params={"sensor_name": "feet_ground_contact"})
    # Stand up: wide, so it still pulls from the deepest crouch (~1.5 rad away).
    cfg.rewards["stand_up"] = RewardTermCfg(
        func=gate(microduck_mdp.pose_target_match, (BEAK_HELD,)), weight=4.0,
        params={"std": 0.7, "joint_indices": [*layout.LEGS, *layout.NECK], "target_overrides": None})
    cfg.rewards["head_impact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost, weight=-0.3, params={"sensor_name": "head_ground", "threshold": 0.5})
    cfg.rewards["block_knocked"] = RewardTermCfg(func=microduck_mdp.beak_block_knocked, weight=-2.0)

    # ── Events ────────────────────────────────────────────────────────────────
    _, near, distance, bearing, yaw = BLOCK_STAGES[-1 if play else 0]
    cfg.events["reset_block"] = EventTermCfg(  # after reset_base: it reads the new root pose
        func=microduck_mdp.reset_beak_block, mode="reset",
        params={"near_prob": 0.0 if play else near, "distance": distance, "max_bearing": bearing,
                "max_yaw": yaw, "half_height": BLOCK_HALF[2], "held_prob": 0.0 if play else HELD_PROB},
    )
    if play:
        cfg.events.pop("push_robot", None)
    else:
        cfg.events["push_robot"].params["velocity_range"] = {"x": PUSH_RANGE, "y": PUSH_RANGE}
    block = SceneEntityCfg("block", geom_names=("block_geom",))
    cfg.events["block_size"] = EventTermCfg(
        func=dr.geom_size, mode="startup",
        params={"asset_cfg": deepcopy(block), "ranges": BLOCK_SIZE_SCALE, "operation": "scale",
                "axes": [0, 1], "shared_random": True})
    cfg.events["block_friction"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={"asset_cfg": deepcopy(block), "ranges": BLOCK_FRICTION, "operation": "abs"})
    cfg.events["block_mass"] = EventTermCfg(
        func=dr.pseudo_inertia, mode="startup",
        params={"asset_cfg": SceneEntityCfg("block", body_names=("block",)),
                "alpha_range": tuple(0.5 * math.log(s) for s in BLOCK_MASS_SCALE)})

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["block_bad"] = TerminationTermCfg(
        func=microduck_mdp.block_state_is_bad, time_out=False)

    # ── Curriculum: the walker was trained under velocity's final stages ──────
    for name in ("standing_envs", "head_pose_range", "head_pose_bias_weight", "body_pose_range"):
        cfg.curriculum.pop(name, None)
    for name in ("com_range", "head_com_range"):
        stages = cfg.curriculum[name].params["range_stages"]
        cfg.curriculum[name].params["range_stages"] = [{**stages[-1], "step": 0}]
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": it * NUM_STEPS_PER_ENV, "weight": w} for it, w in ACTION_RATE_STAGES]
    if not play:
        cfg.curriculum["block_placement"] = CurriculumTermCfg(
            func=microduck_mdp.event_params_curriculum,
            params={"event_name": "reset_block", "param_stages": [
                {"step": it * NUM_STEPS_PER_ENV,
                 "params": {"near_prob": p, "distance": d, "max_bearing": b, "max_yaw": y}}
                for it, p, d, b, y in BLOCK_STAGES]})
    return cfg


MicroduckBeakPickRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0, symmetry_cfg=None,
    ),
    logger="tensorboard",
    wandb_project="mjlab_microduck",
    experiment_name="beak_pick",
    run_name="beak_pick",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=4_000,
)
