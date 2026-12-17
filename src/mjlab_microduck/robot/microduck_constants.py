import os
import re
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab_microduck.actuator import (
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg


_ROBOT_DIR: Path = Path(os.path.dirname(__file__)) / "microduck"

MICRODUCK_WALK_XML: Path = _ROBOT_DIR / "robot_walk.xml"
# Ground-contact model (formerly "allcollisions"): curated collision set for
# the parts that touch the floor in body-on-ground tasks (soles, legs, trunk
# shells, head shells, jaw, battery, hips) — NOT every geom. Shared by
# standup / ground-pick / sitstand / roulade / walk-rollers tasks.
MICRODUCK_GROUNDCONTACT_XML: Path = _ROBOT_DIR / "robot_groundcontact.xml"
# TRUE all-collisions model: every part carries a collision geom (70 geoms,
# 37 meshes; power_support demoted to self_collision_only like every variant).
# No task uses it yet — exported 2026-09 for future envs needing full contact.
MICRODUCK_ALLCOLLISIONS_XML: Path = _ROBOT_DIR / "robot_allcollisions.xml"
# 70mm / 15g ball prop for the BallKick task.
MICRODUCK_BALL_XML: Path = _ROBOT_DIR / "ball.xml"
# Roller-skate model: 14 actuated joints + passive wheel hinges (passive_*wheel).
MICRODUCK_GROUNDCONTACT_ROLLERS_XML: Path = _ROBOT_DIR / "robot_groundcontact_rollers.xml"
# Backlash models: every servo joint gets an unactuated passive_<joint>_backlash
# hinge in series (±1° play, 2° total). Exported via
# config_mjcf_{groundcontact,walk}_backlash.json (add_backlash.py post-processor).
MICRODUCK_GROUNDCONTACT_BACKLASH_XML: Path = _ROBOT_DIR / "robot_groundcontact_backlash.xml"
MICRODUCK_WALK_BACKLASH_XML: Path = _ROBOT_DIR / "robot_walk_backlash.xml"
MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML: Path = _ROBOT_DIR / "robot_groundcontact_rollers_backlash.xml"
MICRODUCK_ALLCOLLISIONS_BACKLASH_XML: Path = _ROBOT_DIR / "robot_allcollisions_backlash.xml"

assert MICRODUCK_WALK_XML.exists(), f"XML not found: {MICRODUCK_WALK_XML}"
assert MICRODUCK_GROUNDCONTACT_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_XML}"
assert MICRODUCK_ALLCOLLISIONS_XML.exists(), f"XML not found: {MICRODUCK_ALLCOLLISIONS_XML}"
assert MICRODUCK_BALL_XML.exists(), f"XML not found: {MICRODUCK_BALL_XML}"
assert MICRODUCK_GROUNDCONTACT_ROLLERS_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_ROLLERS_XML}"
assert MICRODUCK_GROUNDCONTACT_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_BACKLASH_XML}"
assert MICRODUCK_WALK_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_WALK_BACKLASH_XML}"
assert MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML}"
assert MICRODUCK_ALLCOLLISIONS_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_ALLCOLLISIONS_BACKLASH_XML}"


def get_walk_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))


def get_standup_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_ground_pick_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_walk_rollers_spec() -> mujoco.MjSpec:
    # NOTE: was loading robot_groundcontact.xml (no wheels) — the roller env
    # silently ran on the wheel-less standup model.
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_XML))


# XL330 housing meshes: "xl330" up to the 2026-09 export; the 2026-12 final
# export names them by gear type, "xl330_pg" (plastic) / "xl330_mg" (metal).
SERVO_MESH_NAMES = ("xl330", "xl330_pg", "xl330_mg")
SERVO_GEOM_SUFFIX = "_servo_collision"


def name_servo_collision_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Name every collision geom that is an XL330 housing mesh.

    The onshape-to-robot export leaves collision geoms unnamed (only the two
    foot soles are named by the export config). The protective-fall tasks need a
    contact sensor on the servo housings specifically — a servo hitting the floor
    is the event that strips gears — so this names each housing collision geom
    ``<body>_<k>_servo_collision``. The ``_collision`` suffix puts them under
    FULL_COLLISION (condim 1) like the other named collision geoms.
    """
    counts: dict[str, int] = {}
    for geom in spec.geoms:
        if geom.meshname not in SERVO_MESH_NAMES or (geom.contype == 0 and geom.conaffinity == 0):
            continue
        body = geom.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        geom.name = f"{body}_{k}{SERVO_GEOM_SUFFIX}"
    return spec


def get_allcollisions_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_XML)))


def get_allcollisions_backlash_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_BACKLASH_XML)))


def get_ball_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_BALL_XML))


def get_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_BACKLASH_XML))


def get_walk_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_XML))


def get_rollers_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML))


HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        # Lower body — STAND2 pose: trunk shifted ~5mm forward over the feet so
        # the CoM sits over the ankle axis (was ~5mm behind it at the old HOME,
        # which biased the robot backward and made the standup policy droop its
        # head forward as a counterweight). Leg pitch chain leaned forward:
        # hip_pitch 30°→26.24°, ankle 30°→25.95°, knee 0°→0.28°. Matches the
        # STAND keyframe in scene.xml / scene_walk.xml.
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0873,
        r".*right_hip_roll.*": 0.0873,
        r".*left_hip_pitch.*": -0.4579,
        r".*right_hip_pitch.*": 0.4579,
        r".*left_knee.*": -0.0049,
        r".*right_knee.*": 0.0049,
        r".*left_ankle.*": 0.4530,
        r".*right_ankle.*": -0.4530,
        # Head
        r".*neck_pitch.*": 0.3491,
        r".*head_pitch.*": 0.3491,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
        # Mouth (a policy joint since 2026-12): HOME = 0, the daemon's default
        # (duck-control DEFAULT_POSITION). Anchored: passive_mouth_backlash must
        # not match (BACKLASH_HOME_FRAME pins backlash joints first anyway).
        r"^mouth$": 0.0,
    },
    joint_vel={".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

# -- Old actuator (XML position, MuJoCo built-in PD + friction) --
# actuators = DelayedActuatorCfg(
    # delay_min_lag=0,
    # delay_max_lag=3,
    # base_cfg=XmlPositionActuatorCfg(joint_names_expr=(r".*",)),
# )

# -- BAM M6 actuator (full voltage control + load-dependent friction) --
# Exclude passive_* joints (jaw linkage in the new model has no XML actuator).
# Voltage domain randomization (mirrors mjlab_microban):
#   - vin_range: per-env battery voltage sampled at startup (replaces fixed vin)
#   - vin_drop_gain_range: load-dependent voltage sag V_drop = gain * sum(|tau|)
#   - vin_min: hard floor on the effective voltage after sag
# kp_fw kept at 200 (microduck's preserved firmware stiffness; microban uses 125).
# Metal-gear XL330-M288-T on the most loaded joints (knees, hip pitches, neck
# pitch), plastic-gear XL330 elsewhere. The metal-gear model includes the 1 A
# supply current limit that ROBOTIS's V4 firmware enforces in position control
# (duck-control CURRENT_LIMIT_MA); the plastic-gear servos are modelled without
# it. One actuator group with per-joint parameters, so all servos share the same
# battery (see mjlab_microduck.bam_servos).
METAL_GEAR_JOINTS_EXPR = r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch"
METAL_GEAR_PER_JOINT_MOTORS = ((METAL_GEAR_JOINTS_EXPR, "xl330m288t-MG"),)

# Metal gears are the default (production robots have them; metal-gear policies
# also run on all-plastic robots). To train as before (plastic-gear XL330 on
# every joint), prefix the command with MICRODUCK_PLASTIC_GEARS=1 (forwarded to
# HF Jobs). Recorded in the run's env cfg (actuator per_joint_motors = ()).
PLASTIC_GEARS_ENV = "MICRODUCK_PLASTIC_GEARS"
PLASTIC_GEARS = os.environ.get(PLASTIC_GEARS_ENV, "").strip().lower() in ("1", "true", "yes")
if PLASTIC_GEARS:
    print(f"[microduck] {PLASTIC_GEARS_ENV}=1: plastic-gear XL330 on every joint (no metal gears)")

_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330",
    model="m6",
    per_joint_motors=() if PLASTIC_GEARS else METAL_GEAR_PER_JOINT_MOTORS,
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=200.0,  # microduck's preserved firmware stiffness (microban uses 125)
    # vin_range=(6.9, 7.9),
    vin_range=(6.5, 8.2),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=6.0,
    # max_current=1.75,
    delay_min_lag=3,
    delay_max_lag=6,
)
actuators = FrictionDRBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# Same BAM actuator, but the firmware position loop reads the encoder THROUGH
# the passive_<joint>_backlash hinges (the real encoder is on the output side
# of the gear play). Only for the backlash model; the target regex already
# excludes the passive_* backlash joints from actuation.
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# -- BAM M4 actuator
# actuators = DelayedActuatorCfg(
    # delay_min_lag=0,
    # delay_max_lag=3,
    # base_cfg=make_bam_m4_actuator_cfg(),
# )

# HOME frame for the backlash model. HOME_FRAME's unanchored patterns
# (e.g. r".*left_hip_roll.*") would also match passive_left_hip_roll_backlash
# and try to initialize it at -0.0873 rad — outside its ±1° range. Pattern
# matching is first-match-wins in declaration order, so the anchored backlash
# rule placed FIRST pins every backlash joint at 0 and the servo joints fall
# through to the normal HOME values.
BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

MICRODUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_STANDUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_standup_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# True full-collision model (every part collides, servo housings named — see
# name_servo_collision_geoms). For tasks where the robot falls onto arbitrary
# parts and the reward must know WHICH part hit: VelStand / protective fall.
MICRODUCK_ALLCOLLISIONS_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_GROUND_PICK_ROBOT_CFG = EntityCfg(
    spec_fn=get_ground_pick_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Backlash robots: base model + ±1° serial backlash hinge per servo.
# Encoder reads through the backlash (BacklashEncoderBamActuator feedback +
# joint_pos/vel_rel_backlash observations — see tasks/backlash.py).
# Groundcontact variant → VelStand/StandUp backlash tasks (mirrors
# MICRODUCK_STANDUP_ROBOT_CFG); walk variant → Velocity backlash
# tasks (mirrors MICRODUCK_WALK_ROBOT_CFG, keeps backlash-vs-base comparisons
# unconfounded by the collision model).
MICRODUCK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_WALK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# All-collisions backlash robot → VelStand backlash tasks (mirrors
# MICRODUCK_ALLCOLLISIONS_ROBOT_CFG).
MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Roller-skate backlash robot: wheels stay free (passive_*wheel untouched by
# add_backlash.py). collisions=() mirrors MICRODUCK_WALK_ROLLERS_ROBOT_CFG —
# roller wheel collision geoms have no explicit names; XML defaults apply.
MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_rollers_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Free-floating, non-articulated ball prop for the BallKick task. Position is
# set each episode by the reset_ball_in_front_of_foot event; the init pos here
# only matters for the pristine pre-first-reset state.
MICRODUCK_BALL_CFG = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.3, 0.0, 0.035)),
)

# Roller skate robot: the 4 passive wheel joints (passive_*wheel) have no XML
# actuators; the BAM cfg's target regex already excludes them, so the action
# space stays 14-dimensional. Uses the SAME canonical BAM actuator as every
# other variant (was a plain XmlActuatorCfg PD — an actuator-physics mismatch
# vs the rest of the family, and joint-friction DR was impossible).
MICRODUCK_WALK_ROLLERS_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_rollers_spec,
    init_state=HOME_FRAME,
    collisions=(),  # roller wheel collision geoms have no explicit names; XML defaults apply
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainImporterCfg

    SCENE_CFG = SceneCfg(
        terrain=TerrainImporterCfg(terrain_type="plane"),
        entities={"robot": MICRODUCK_WALK_ROBOT_CFG},
    )

    scene = Scene(SCENE_CFG, device="cuda:0")
    viewer.launch(scene.compile())


# ─────────────────────────────────────────────────────────────────────────────
# Beak pick-up (2026-12-14, simulation only): the duck takes a block off the
# floor with its beak.
#
# Why the beak needs its own collision model: MuJoCo collides meshes as convex
# hulls and the hull of the U-shaped jaw fills the mouth (2.5 mm left between
# the two hulls at full opening). Measured on the CPU with a free object: the
# stock hulls held 14 of 44 object / depth cases, thin plates on the real bill
# faces 38 of 44 — both with the elliptic cone + impratio 10; with the default
# pyramidal cone nothing was held at all (sim options: the env cfg sets them).
# ─────────────────────────────────────────────────────────────────────────────

# Plates in the `mouth_tip` frame (x along the bill, y left, z up), mouth at 0:
# the lower face of the upper bill is at z = -1 mm, the upper face of the jaw too.
BEAK_PLATE_HALF = (0.016, 0.040, 0.0015)
BEAK_UPPER_PLATE_POS = (-0.0165, 0.0, 0.0005)
BEAK_JAW_PLATE_POS = (-0.0165, 0.0, -0.0025)
BEAK_FRICTION = 1.2

# A usable head camera: the model's own `head_camera` looks backwards and sits
# behind its lens part (prt0001), so every frame is blocked.
BEAK_CAMERA_POS = (0.0, -0.0156, -0.072)  # bottom_head_shell frame, just in front of the lens
BEAK_CAMERA_QUAT = (0.0, 0.0, 0.0, 1.0)   # forward along the bill, image upright

# The block: 20 x 20 x 28 mm. The beak opens 32 mm at the tip and less inside, so
# 24 mm and thicker cannot go in deep enough to survive a shake (measured).
BLOCK_HALF = (0.010, 0.010, 0.014)
BLOCK_MASS = 0.012

# Parts of the groundcontact model that collide in this task: mesh -> geom name.
_BEAK_COLLIDING = {
    "bottom_head_shell": "head_lower_collision",
    "top_head_shell": "head_upper_collision",
    "leg_left": "left_leg_shell_collision",
    "leg_right": "right_leg_shell_collision",
    "np_f550_f570_3200mah": "battery_collision",
}


def get_beak_spec() -> mujoco.MjSpec:
    """groundcontact model with bill plates instead of the jaw hull, and an `eye` camera."""
    # Measured on a separate copy: once a spec is compiled, geoms named or added
    # afterwards cannot be found by name (CollisionCfg looks them up that way).
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_GROUNDCONTACT_XML))
    spec = mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))
    data = mujoco.MjData(model)  # qpos0: mouth at 0, the pose the plates are given in
    mujoco.mj_forward(model, data)
    tip = model.site("mouth_tip").id
    tip_pos, tip_mat = data.site_xpos[tip].copy(), data.site_xmat[tip].reshape(3, 3).copy()
    found = set()
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.classname.name != "collision" or geom.name:
                continue
            if geom.meshname in _BEAK_COLLIDING:
                geom.name = _BEAK_COLLIDING[geom.meshname]
                found.add(geom.meshname)
            else:  # the jaw hull and hips; CollisionCfg cannot switch off unnamed geoms
                geom.contype = geom.conaffinity = 0
    if found != set(_BEAK_COLLIDING):
        raise ValueError(f"beak model: collision parts missing: {set(_BEAK_COLLIDING) - found}")
    for name, body_name, pos in (
        ("beak_upper_collision", "bottom_head_shell", BEAK_UPPER_PLATE_POS),
        ("beak_jaw_collision", "jaw", BEAK_JAW_PLATE_POS),
    ):
        bid = model.body(body_name).id
        rot = data.xmat[bid].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (rot.T @ tip_mat).flatten())
        spec.body(body_name).add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=BEAK_PLATE_HALF,
            pos=rot.T @ (tip_pos + tip_mat @ np.array(pos) - data.xpos[bid]), quat=quat,
            mass=0.0, group=3, rgba=(0.2, 0.9, 0.3, 0.4),
        )
    spec.body("bottom_head_shell").add_camera(
        name="eye", pos=BEAK_CAMERA_POS, quat=BEAK_CAMERA_QUAT, fovy=60.0,
    )
    return spec


def get_block_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "beak_block"
    body = spec.worldbody.add_body(name="block", pos=(0.2, 0.0, BLOCK_HALF[2]))
    body.add_freejoint(name="block_free")
    body.add_geom(
        name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=BLOCK_HALF, mass=BLOCK_MASS,
        condim=4, friction=(1.0, 0.01, 0.0001), rgba=(0.85, 0.12, 0.1, 1.0),
        group=1,  # seen by the head camera, not by the foot height scan (terrain group 0)
    )
    return spec


# From picking the block up to standing, with the block in the beak: left hip_pitch, knee,
# ankle, then neck_pitch, head_pitch [deg] (right leg mirrored). Solved on the CPU: feet
# flat, CoM >= 18 mm inside the soles, no self-collision. The trunk only rises from 92 to
# 117 mm: the duck bends at the hips, it does not squat.
BEAK_RISE_DEG = (
    (-79.3, 38.7, 79.2, -82.1, -23.7),  # block 16 mm
    (-77.8, 32.2, 77.8, -80.3, -15.9),  # block 30 mm
    (-76.4, 26.8, 76.5, -78.7, -19.6),  # block 45 mm
    (-75.6, 24.3, 75.9, -73.7, -24.9),  # block 60 mm
    (-72, 24.6, 74.8, -64.5, -25.9),  # block 80 mm
    (-66.6, 24.3, 71.8, -55.5, -22.7),  # block 100 mm
    (-60.7, 24.9, 68.4, -43.7, -16.1),  # block 120 mm
    (-58, 25.3, 64.8, -27.5, -10.7),  # block 140 mm
    (-54.5, 18.1, 55.5, -15.8, -4.5),  # block 160 mm
    (-42.1, 22.3, 49.9, -3.2, -1.7),  # block 180 mm
    (-26.2, -0.3, 26, 20, 20),  # block 212 mm
)
# The block in the closed beak, settled (20 mm of it inside): mouth angle [rad], position
# in the `mouth_tip` frame [m]. Its long axis lies along the bill.
BEAK_HOLD_MOUTH = 0.339
BEAK_HOLD_POS = (-0.0052, 0.0, -0.0104)


@lru_cache(maxsize=1)
def beak_rise_poses(steps: int = 4) -> dict[str, np.ndarray]:
    """BEAK_RISE_DEG (`steps` poses per row) with the root and block poses that go with it.

    joints (K, 15) in layout order; root_z, root_quat with the soles on the floor; block_pos,
    block_quat in the trunk frame; block_z above the floor."""
    from mjlab_microduck import layout

    model = get_beak_spec().compile()
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in layout.JOINT_NAMES]
    home = np.array([next(v for p, v in HOME_FRAME.joint_pos.items() if re.fullmatch(p, n)) for n in layout.JOINT_NAMES])
    foot, tip, trunk = model.geom("left_foot_collision").id, model.site("mouth_tip").id, model.body("trunk_base").id
    mesh = model.geom_dataid[foot]
    verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    in_bill = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # block z -> bill x

    def put(joints, quat=(1.0, 0.0, 0.0, 0.0)):
        data.qpos[:] = 0.0
        data.qpos[3:7] = quat
        data.qpos[adr] = joints
        mujoco.mj_kinematics(model, data)
        return data.geom_xmat[foot].reshape(3, 3).copy()

    flat = put(home)  # HOME stands on flat soles with a level trunk
    knots = np.radians(np.array(BEAK_RISE_DEG))
    at = np.linspace(0, len(knots) - 1, steps * (len(knots) - 1) + 1)
    out = {k: [] for k in ("joints", "root_z", "root_quat", "block_pos", "block_quat", "block_z")}
    for u in at:
        hip, knee, ankle, neck, head = (np.interp(u, range(len(knots)), knots[:, i]) for i in range(5))
        joints = home.copy()
        joints[[2, 3, 4, 12, 13, 14]] = hip, knee, ankle, -hip, -knee, -ankle
        joints[[5, 6, 9]] = neck, head, BEAK_HOLD_MOUTH
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (flat @ put(joints).T).flatten())
        rot = put(joints, quat)
        root_z = -(data.geom_xpos[foot] + verts @ rot.T)[:, 2].min()
        tip_mat, trunk_mat = data.site_xmat[tip].reshape(3, 3), data.xmat[trunk].reshape(3, 3)
        block = data.site_xpos[tip] + tip_mat @ np.array(BEAK_HOLD_POS)
        block_quat = np.zeros(4)
        mujoco.mju_mat2Quat(block_quat, (trunk_mat.T @ tip_mat @ in_bill).flatten())
        for k, v in (("joints", joints), ("root_z", root_z), ("root_quat", quat.copy()),
                     ("block_pos", trunk_mat.T @ (block - data.xpos[trunk])), ("block_quat", block_quat),
                     ("block_z", block[2] + root_z)):
            out[k].append(v)
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


BEAK_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, r"^beak_(upper|jaw)_collision$": 4, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,),
              r"^beak_(upper|jaw)_collision$": (BEAK_FRICTION, 0.01, 0.0001)},
)

MICRODUCK_BEAK_ROBOT_CFG = EntityCfg(
    spec_fn=get_beak_spec,
    init_state=HOME_FRAME,
    collisions=(BEAK_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

BEAK_BLOCK_CFG = EntityCfg(
    spec_fn=get_block_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.2, 0.0, BLOCK_HALF[2])),
)

# The box the block goes into: open on top, a free body (a kicked box moves). Statically
# checked (2026-12-14): with its centre 100-120 mm ahead of the feet the duck can hold the
# block over the opening, 80-120 mm up, with the CoM >= 17 mm inside the soles and without
# touching a wall.
BOX_INNER_HALF = 0.050
BOX_WALL = 0.004
BOX_HEIGHT = 0.050
BOX_MASS = 0.25


def get_box_spec() -> mujoco.MjSpec:
    """Origin at the middle of its underside."""
    spec = mujoco.MjSpec()
    spec.modelname = "beak_box"
    body = spec.worldbody.add_body(name="box", pos=(0.45, 0.0, 0.0))
    body.add_freejoint(name="box_free")
    o, w, h = BOX_INNER_HALF + BOX_WALL, 0.5 * BOX_WALL, 0.5 * BOX_HEIGHT
    parts = {
        "floor": ((0.0, 0.0, w), (o, o, w)),
        "front": ((o - w, 0.0, h), (w, o, h)), "back": ((w - o, 0.0, h), (w, o, h)),
        "left": ((0.0, o - w, h), (o, w, h)), "right": ((0.0, w - o, h), (o, w, h)),
    }
    for name, (pos, size) in parts.items():
        body.add_geom(
            name=f"box_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, mass=BOX_MASS / len(parts),
            condim=3, friction=(0.8, 0.01, 0.0001), rgba=(0.15, 0.4, 0.85, 1.0), group=1)
    return spec


BEAK_BOX_CFG = EntityCfg(
    spec_fn=get_box_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.45, 0.0, 0.0)),
)
