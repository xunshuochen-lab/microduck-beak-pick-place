"""BeakPick: the beak model, the mode machine and what each mode pays (CPU)."""

import math
import re
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch
from mjlab.entity import Entity
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab_microduck import layout
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_beak_pick_env_cfg as beak

TASK = "Mjlab-BeakPick-Flat-MicroDuck"


@pytest.fixture(scope="module")
def model():
    return Entity(mc.MICRODUCK_BEAK_ROBOT_CFG).spec.compile()


def test_only_the_intended_parts_collide_and_the_bills_have_friction(model):
    colliding = {model.geom(i).name for i in range(model.ngeom) if model.geom_contype[i] == 1}
    assert colliding == {
        "left_foot_collision", "right_foot_collision", "beak_upper_collision", "beak_jaw_collision",
        *mc._BEAK_COLLIDING.values()}
    for side in ("upper", "jaw"):
        g = model.geom(f"beak_{side}_collision")
        assert model.geom_condim[g.id] == 4 and g.friction[0] == pytest.approx(mc.BEAK_FRICTION)
    assert model.body_mass.sum() == pytest.approx(
        mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_GROUNDCONTACT_XML)).body_mass.sum(), abs=1e-6)


def test_block_fits_the_open_beak_but_not_diagonally(model):
    data = mujoco.MjData(model)
    tip = model.site("mouth_tip").id
    up, jaw = model.geom("beak_upper_collision").id, model.geom("beak_jaw_collision").id

    def gap(angle, depth):
        """Distance between the inner faces of the two bills, `depth` behind their tips."""
        data.qpos[:] = 0
        data.qpos[3] = 1
        data.qpos[model.joint("mouth").qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        inner = [data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ np.array([mc.BEAK_PLATE_HALF[0] - depth, 0, z])
                 for g, z in ((up, -mc.BEAK_PLATE_HALF[2]), (jaw, mc.BEAK_PLATE_HALF[2]))]
        return float(np.linalg.norm(inner[0] - inner[1]))

    thick = 2 * mc.BLOCK_HALF[0]
    assert gap(0.0, 0.005) == pytest.approx(0.0, abs=1e-4)            # closed: the bills touch
    assert gap(layout.MOUTH_OPEN, 0.016) > thick + 0.003              # room to go in as deep as a firm grip needs
    assert gap(layout.MOUTH_OPEN, 0.013) < thick * math.sqrt(2)       # but not turned by 45 deg


def test_scene_physics_and_order():
    cfg = load_env_cfg(TASK)
    assert list(cfg.scene.entities) == ["robot", "block"]  # root writes assume the robot first
    assert cfg.sim.mujoco.cone == "elliptic" and cfg.sim.mujoco.impratio >= 10  # default cone: nothing is held
    events = list(cfg.events)
    assert events.index("reset_block") > events.index("reset_base")
    assert list(cfg.commands)[0] == "beak"  # writes the others before they are read
    assert cfg.rewards["track_linear_velocity"].params["command_name"] == "twist"


def test_actor_is_the_shared_layout_plus_privileged_columns():
    base = list(load_env_cfg("Mjlab-Velocity-Flat-MicroDuck").observations["actor"].terms)
    cfg = load_env_cfg(TASK)
    assert list(cfg.observations["actor"].terms) == [*base, "beak_privileged"]
    critic = list(load_env_cfg("Mjlab-Velocity-Flat-MicroDuck").observations["critic"].terms)
    assert list(cfg.observations["critic"].terms) == [*critic, "beak_privileged", "beak_critic"]


def test_signs_of_the_task_terms():
    r = load_env_cfg(TASK).rewards
    for k in ("beak_reach", "beak_point_down", "beak_lift", "feet_planted", "stand_up", "beak_stage"):
        assert r[k].weight > 0
    for k in ("head_impact", "block_knocked", "action_rate_l2", "beak_head_lean", "beak_trunk_low", "dof_pos_limits",
              "beak_held_shake", "beak_look_away", "beak_rush"):
        assert r[k].weight < 0


def test_every_stage_pays_more_than_the_best_of_the_previous_one():
    r = load_env_cfg(TASK).rewards
    w = lambda *ks: sum(r[k].weight for k in ks)
    approach = w("track_linear_velocity", "track_angular_velocity", "pose", "upright", "head_pose_tracking",
                 "mouth_tracking")
    _, pick, held = beak.STAGE_BONUS
    pick_best = pick + w("beak_reach", "beak_point_down", "feet_planted", "mouth_tracking")
    # Just caught, still in the crouch, block on the floor (stand_up pays part of its weight there).
    poses = mc.beak_rise_poses()
    p = r["stand_up"].params
    off = (poses["joints"][0] - poses["joints"][-1])[p["joint_indices"]]
    crouch = float(np.exp(-(off / p["std"]) ** 2).mean()) * r["stand_up"].weight
    held_low = held + w("feet_planted", "mouth_tracking") + crouch
    assert pick_best > approach + 2 and held_low > pick_best
    # Leaving the floor is worth more than anything else in HELD (probe1 stayed down).
    env, _ = _held_env(block_z=[0.014, 0.034, 0.18])
    floor, first, full = (r["beak_lift"].weight * mdp.beak_lift(env)).tolist()
    assert floor == 0 and first > 5 and full == pytest.approx(r["beak_lift"].weight) and full > held


def _held_env(block_z=None, force=None, trunk_z=None, mode=mdp.BEAK_HELD):
    values = next(v for v in (block_z, force, trunk_z) if v is not None)
    n = len(values)
    c = NS(mode=torch.full((n,), mode), block_z=torch.tensor(block_z or [0.014] * n))
    c.fresh = lambda: c
    c.robot = NS(data=NS(root_link_pos_w=torch.tensor([[0.0, 0.0, z] for z in trunk_z or [0.1] * n])))
    head = NS(data=NS(force=torch.tensor([[[0.0, 0.0, f]] for f in force or [0.0] * n])))
    scene = NS(sensors={"head_ground": head}, terrain=NS(env_origins=torch.zeros(n, 3)))
    return NS(num_envs=n, device="cpu", scene=scene, command_manager=NS(get_term=lambda name: c)), c


def test_leaning_and_squatting_cost_only_while_they_matter():
    env, c = _held_env(force=[0.0, 0.5, 1.3, float("nan")])
    assert mdp.beak_head_lean(env).tolist() == pytest.approx([0, 0.5, 1, 0])
    c.mode[:] = mdp.BEAK_PICK  # touching the floor while reaching is head_impact's business
    assert (mdp.beak_head_lean(env) == 0).all()
    env, c = _held_env(trunk_z=[float(mc.beak_rise_poses()["root_z"].min()), 0.07, 0.057])
    assert mdp.beak_trunk_low(env).tolist() == pytest.approx([0, 0.5, 1])
    c.mode[:] = mdp.BEAK_APPROACH
    assert (mdp.beak_trunk_low(env) == 0).all()


def test_shaking_costs_only_while_holding():
    env, c = _held_env(block_z=[0.2, 0.2, 0.2, 0.2])
    spin = torch.tensor([0.0, 1.0, 4.2, 12.0])  # still, standing up, probe2, worse
    c.robot.find_bodies = lambda name: ([1], [name])
    c.robot.data.root_link_ang_vel_w = torch.stack((spin, 0 * spin, 0 * spin), -1)
    c.robot.data.body_link_ang_vel_w = c.robot.data.root_link_ang_vel_w[:, None].repeat(1, 2, 1)
    cost = mdp.beak_held_shake(env).tolist()
    assert cost[:2] == [0, 0] and 0.5 < cost[2] < cost[3] < 1
    c.mode[:] = mdp.BEAK_PICK
    assert (mdp.beak_held_shake(env) == 0).all()


def test_rise_poses_go_from_the_floor_to_home(model):
    poses = mc.beak_rise_poses()
    assert poses["joints"].shape[1] == len(layout.JOINT_NAMES)
    assert mc.BLOCK_HALF[2] < poses["block_z"][0] < 0.022 and poses["block_z"][-1] > 0.2
    assert (np.diff(poses["block_z"]) > 0).all()
    lo, hi = np.array([model.joint(n).range for n in layout.JOINT_NAMES]).T
    assert (poses["joints"] > lo).all() and (poses["joints"] < hi).all()
    # Same block-in-beak pose everywhere, between the bills and nowhere else.
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in layout.JOINT_NAMES]
    home = [next(v for k, v in mc.HOME_FRAME.joint_pos.items() if re.fullmatch(k, n))
            for n in layout.JOINT_NAMES]
    home[layout.JOINT_NAMES.index("mouth")] = mc.BEAK_HOLD_MOUTH
    assert poses["joints"][-1] == pytest.approx(home, abs=2e-3)
    tip = model.site("mouth_tip").id
    for i in (0, len(poses["root_z"]) // 2, -1):
        data.qpos[:] = 0
        data.qpos[2], data.qpos[3:7], data.qpos[adr] = poses["root_z"][i], poses["root_quat"][i], poses["joints"][i]
        mujoco.mj_forward(model, data)
        trunk = model.body("trunk_base").id
        block = data.xpos[trunk] + data.xmat[trunk].reshape(3, 3) @ poses["block_pos"][i]
        assert block[2] == pytest.approx(poses["block_z"][i], abs=1e-4)
        local = data.site_xmat[tip].reshape(3, 3).T @ (block - data.site_xpos[tip])
        assert local == pytest.approx(mc.BEAK_HOLD_POS, abs=1e-4)


def test_some_episodes_start_with_the_block_in_the_beak():
    assert 0 < load_env_cfg(TASK).events["reset_block"].params["held_prob"] < 0.5
    assert load_env_cfg(TASK, play=True).events["reset_block"].params["held_prob"] == 0
    events = list(load_env_cfg(TASK).events)
    assert events.index("reset_block") > events.index("reset_robot_joints")  # it replaces their pose


# -- mode machine on a fake env ---------------------------------------------------


class _Beak(mdp.BeakPickCommand):
    """The command term with its geometry set by hand."""

    def __init__(self, n=1):
        self.cfg = mdp.BeakPickCommandCfg()
        self._env = NS(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0)
        self.metrics = {k: torch.zeros(n) for k in ("success", "grasped", "reached", "drops")}
        self.mode = torch.zeros(n, dtype=torch.long)
        self.twist, self.head = torch.zeros(n, 3), torch.zeros(n, 4)
        self.mouth, self.close_time = torch.zeros(n, 1), torch.full((n,), -1.0)
        self.grip, self.lost, self.out, self.unseen = (torch.zeros(n, dtype=torch.long) for _ in range(4))
        self.look = torch.full((n,), self.cfg.look_steps)  # has seen the block already
        self.look_angle = torch.zeros(n)
        self.high_time = torch.zeros(n)
        self.held_start, self._logged = torch.zeros(n, dtype=torch.bool), {}
        self.robot = NS(data=NS(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)))
        self.put(bx=0.3)

    num_envs = property(lambda self: self._env.num_envs)
    device = property(lambda self: "cpu")

    def put(self, bx=None, by=0.0, tip=(0.1, 0.0, -0.1), touch=False, z=0.014):
        if bx is not None:
            self.block_xy = torch.tensor([[bx, by]])
            self.feet_xy = self.block_xy.clone()
        self.block_tip = torch.tensor([tip])
        self.touch = torch.full((1, 2), touch)
        self.block_z = torch.tensor([z])

    def tick(self, n=1):
        for _ in range(n):
            self._update_mode()
            self._write_twist()
            self._write_head()


CLOSED, OPEN = layout.MOUTH_CLOSED, layout.MOUTH_OPEN


def test_knocking_takes_the_block_out_of_the_beak_only_while_it_is_held():
    n, written = 6, {}
    block = NS(data=NS(root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)),
               write_root_link_pose_to_sim=lambda pose, ids: written.update(pose=pose, ids=ids),
               write_root_link_velocity_to_sim=lambda vel, ids: written.update(vel=vel))
    tip = torch.stack((torch.arange(n).float(), torch.zeros(n), torch.full((n,), 0.2)), -1)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)  # the bill points along world x
    modes = (mdp.BEAK_APPROACH, mdp.BEAK_PICK, mdp.BEAK_HELD, mdp.BEAK_CARRY, mdp.BEAK_PLACE, mdp.BEAK_DONE)
    walk = torch.tensor([[0.3, 0.1, 0.0]]).repeat(n, 1)
    cmd = NS(mode=torch.tensor(modes), _pose=lambda: (None, None, None, tip, quat, None),
             robot=NS(data=NS(root_link_lin_vel_w=walk)))
    env = NS(device="cpu", num_envs=n, scene={"block": block}, command_manager=NS(get_term=lambda name: cmd))
    mdp.knock_beak_block(env, torch.arange(n), prob=1.0)
    assert written["ids"].tolist() == [2, 3] and env._beak_knocks == 2  # the two that hold it
    out = written["pose"][:, :3] - tip[2:4]  # beyond the bill tip, not below or behind it
    assert ((out[:, 0] >= 0.035) & (out[:, 0] <= 0.055)).all() and (out[:, 1].abs() <= 0.012).all()
    assert (out[:, 2] == 0).all()
    assert (written["vel"][:, :3] == walk[:2]).all() and (written["vel"][:, 3:] == 0).all()  # it moves with the duck
    written.clear()
    mdp.knock_beak_block(env, torch.arange(n), prob=0.0)
    mdp.knock_beak_block(env, torch.tensor([0, 1, 4, 5]), prob=1.0)  # asked, but not holding it
    assert not written and env._beak_knocks == 2


def test_approach_walks_to_the_block_and_looks_at_it():
    c = _Beak()
    c.put(bx=0.3, by=0.1)
    c.tick(60)
    assert c.mode[0] == mdp.BEAK_APPROACH
    assert c.twist[0, 0] > 0.08 and c.twist[0, 2] > 0.3 and c.mouth[0, 0] == pytest.approx(CLOSED)
    neck, head, yaw, roll = c.head[0].tolist()
    assert head - neck == pytest.approx(math.atan2(0.20, 0.22), abs=1e-3) and yaw > 0.2 and roll == 0
    c.put(bx=0.05)  # too close: steps back
    c.tick()
    assert c.twist[0, 0] < 0
    c.put(bx=0.115)  # almost there: still at a speed the walker turns into steps
    c.tick()
    assert c.twist[0, :2].norm() >= c.cfg.min_speed - 1e-6


def test_pick_close_hold_drop():
    c = _Beak()
    c.put(bx=0.09)
    c.tick()
    assert c.mode[0] == mdp.BEAK_PICK and (c.twist == 0).all() and c.mouth[0, 0] == pytest.approx(OPEN)
    c.put(tip=c.cfg.target_tip)                         # between the bills: close
    c.tick()
    assert c.mouth[0, 0] == pytest.approx(CLOSED)
    c.put(tip=(0.02, 0.0, -0.03))                       # missed: open again, but not at once
    c.tick(10)
    assert c.mouth[0, 0] == pytest.approx(CLOSED)
    c.tick(40)
    assert c.mouth[0, 0] == pytest.approx(OPEN) and c.mode[0] == mdp.BEAK_PICK
    c.put(tip=c.cfg.target_tip, touch=True)
    c.tick(c.cfg.grip_steps - 1)
    assert c.mode[0] == mdp.BEAK_PICK                   # a short touch is not a grasp
    c.tick(2)
    assert c.mode[0] == mdp.BEAK_HELD and c.metrics["success"][0] == 0
    c.put(tip=c.cfg.target_tip, touch=True, z=0.2)      # lifted for a second
    c.tick(int(c.cfg.success_s / 0.02) + 1)
    assert c.metrics["success"][0] == 1 and c.head.abs().max() == 0
    c.put(tip=(0.1, 0, -0.2), touch=False)
    c.tick(c.cfg.lost_steps)
    assert c.mode[0] == mdp.BEAK_APPROACH and c.metrics["drops"][0] == 1
    c.tick(c.cfg.look_steps - 2)
    assert c.mode[0] == mdp.BEAK_APPROACH               # it has to find the block again first
    c.tick(3)
    assert c.mode[0] == mdp.BEAK_PICK


def test_no_walking_and_no_pick_before_the_block_was_seen():
    c = _Beak()
    c.look[:], c.look_angle[:] = 0, 0.6                 # just outside the picture (half of it: 0.52)
    c.tick(60)
    assert (c.twist == 0).all() and c.head[0, 1] > 0.2  # stands, and is told where to look
    c.put(bx=0.09)
    c.tick(30)
    assert c.mode[0] == mdp.BEAK_APPROACH
    c.look_angle[:] = 0.3
    c.tick(c.cfg.look_first)
    c.put(bx=0.3)
    c.tick()
    assert c.twist[0, 0] > 0.08
    c.look_angle[:] = 2.0                               # head thrown back on the way
    c.tick(c.cfg.look_recent + c.cfg.look_steps)
    c.put(bx=0.09)
    c.tick()
    assert c.mode[0] == mdp.BEAK_APPROACH
    c.tick(c.cfg.look_forget)
    assert (c.twist == 0).all() and c.look[0] == 0


def test_line_of_sight_is_the_student_cameras():
    """BeakPickCommand works the angle out from body poses; compare with MuJoCo's camera."""
    model = mc.get_beak_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[3:7] = [0.9, 0.1, 0.2, 0.37]
    data.qpos[7:] = 0.2
    mujoco.mj_forward(model, data)
    cfg, eye, cam = mdp.BeakPickCommandCfg(), model.body("bottom_head_shell").id, model.camera("eye").id
    c = object.__new__(mdp.BeakPickCommand)
    rot = data.xmat[eye].reshape(3, 3)
    assert data.xpos[eye] + rot @ np.array(cfg.eye_pos) == pytest.approx(data.cam_xpos[cam], abs=1e-6)
    assert -rot[:, 2] == pytest.approx(-data.cam_xmat[cam].reshape(3, 3)[:, 2], abs=1e-6)
    c._eye_pos, c._sight = torch.tensor(data.cam_xpos[[cam]]), torch.tensor(-rot[:, 2])[None]
    ahead = c._eye_pos + 0.3 * c._sight
    assert c._angle_to(ahead)[0] == pytest.approx(0, abs=1e-3)
    assert 2 * cfg.look_angle < math.radians(model.cam_fovy[cam])


def test_looking_away_and_lunging_cost_only_on_the_way():
    c = NS(mode=torch.zeros(3, dtype=torch.long), look_angle=torch.tensor([0.2, 1.05, 2.0]))
    c.fresh = lambda: c
    c.robot = NS(data=NS(root_link_lin_vel_w=torch.tensor([[0.3, 0, 0], [0.575, 0, 0], [0, 1.0, 0]])))
    env = NS(command_manager=NS(get_term=lambda name: c))
    assert mdp.beak_look_away(env).tolist() == pytest.approx([0, 0.5, 1])
    assert mdp.beak_rush(env).tolist() == pytest.approx([0, 0.5, 1])
    c.mode[:] = mdp.BEAK_PICK
    assert (mdp.beak_look_away(env) == 0).all() and (mdp.beak_rush(env) == 0).all()


def test_pick_is_left_only_when_the_block_stays_out_of_reach():
    c = _Beak()
    c.put(bx=0.09)
    c.tick()
    c.put(bx=0.3)
    c.tick(5)
    assert c.mode[0] == mdp.BEAK_PICK
    c.tick(20)
    assert c.mode[0] == mdp.BEAK_APPROACH


def test_a_pick_that_lost_sight_of_the_block_looks_again_if_told_to():
    c = _Beak()
    c.put(bx=0.09)
    c.tick()
    c.look_angle[:] = 3.0                               # bent over it: out of the camera's view
    c.tick(300)
    assert c.mode[0] == mdp.BEAK_PICK                   # as it always was (pick_blind_steps 0)
    c.cfg.pick_blind_steps, c.unseen[:] = 100, 0
    c.tick(100)
    assert c.mode[0] == mdp.BEAK_PICK
    c.tick(2)
    assert c.mode[0] == mdp.BEAK_APPROACH and c.relooks == 1 and c.metrics["drops"][0] == 0
    c.tick(50)
    assert c.mode[0] == mdp.BEAK_APPROACH               # not before it has seen the block again
    c.look_angle[:] = 0.0
    c.tick(c.cfg.look_steps + 1)
    assert c.mode[0] == mdp.BEAK_PICK
    c.look_angle[:] = 3.0
    c.put(tip=c.cfg.target_tip, touch=True)             # in the beak: holding needs no look
    c.tick(150)
    assert c.mode[0] == mdp.BEAK_HELD and c.relooks == 1


def test_held_start_begins_in_held_and_is_counted_apart():
    c = _Beak(n=3)
    c.time_left, c.command_counter = torch.zeros(3), torch.zeros(3, dtype=torch.long)
    c.cfg.resampling_time_range = (1e9, 1e9)
    c._env._beak_starts_held = torch.tensor([True, False, False])
    ids = torch.arange(3)
    c.reset(ids)
    assert c.mode.tolist() == [mdp.BEAK_HELD, mdp.BEAK_APPROACH, mdp.BEAK_APPROACH]
    c.metrics["success"][:] = torch.tensor([1.0, 0.0, 0.0])  # only the one that started with it
    c._env._beak_starts_held = torch.zeros(3, dtype=torch.bool)
    log = c.reset(ids)
    assert log["success"] == 0 and log["success_held_start"] == 1
    assert (c.mode == mdp.BEAK_APPROACH).all() and (c.metrics["success"] == 0).all()


def test_gates_and_stage_bonus():
    c = NS(mode=torch.tensor([0, 1, 2]))
    c.fresh = lambda: c
    env = NS(device="cpu", command_manager=NS(get_term=lambda name: c))
    one = lambda env: torch.ones(3)
    assert mdp.beak_gated(one, (mdp.BEAK_PICK,))(env).tolist() == [0, 1, 0]

    class Term:
        def __init__(self, cfg, env):
            pass

        def __call__(self, env):
            return torch.ones(3)

    assert mdp.beak_gated(Term, (0, 2))(None, env)(env).tolist() == [1, 0, 1]
    assert mdp.beak_stage(env, beak.STAGE_BONUS).tolist() == list(beak.STAGE_BONUS)


def test_warm_start_keeps_the_walker():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "beak_warm_start.py"
    spec = importlib.util.spec_from_file_location("beak_warm_start", path)
    ws = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ws)

    def net(n_in, n_out):
        return {"mlp.0.weight": torch.randn(8, n_in), "mlp.0.bias": torch.randn(8),
                "mlp.2.weight": torch.randn(n_out, 8), "mlp.2.bias": torch.randn(n_out),
                "obs_normalizer._mean": torch.randn(1, n_in), "obs_normalizer._var": torch.rand(1, n_in) + 0.5,
                "obs_normalizer._std": torch.rand(1, n_in) + 0.5, "obs_normalizer.count": torch.tensor(10 ** 9)}

    actor = net(65, 15) | {"distribution.std_param": torch.full((15,), 0.2)}
    ck = {"actor_state_dict": actor, "critic_state_dict": net(90, 1), "iter": 3000,
          "optimizer_state_dict": {"state": {0: {}}, "param_groups": [{"lr": 1e-5, "params": [0]}]}}
    new = ws.convert(ck, action_std=0.4, normalizer_count=1000)
    assert new["actor_state_dict"]["mlp.0.weight"].shape == (8, 81)
    assert new["critic_state_dict"]["mlp.0.weight"].shape == (8, 112)
    assert (new["actor_state_dict"]["mlp.0.weight"][:, 65:] == 0).all()
    assert new["actor_state_dict"]["distribution.std_param"].tolist() == pytest.approx([0.4] * 15)
    assert new["iter"] == 0 and new["optimizer_state_dict"]["state"] == {}
    # Continuing from a beak checkpoint: same networks, action noise back to the given value.
    new["actor_state_dict"]["distribution.std_param"] = torch.full((15,), 1.16)
    again = ws.convert(new | {"iter": 599}, action_std=0.4, normalizer_count=1000)
    for k in ("actor_state_dict", "critic_state_dict"):
        assert torch.equal(again[k]["mlp.0.weight"], new[k]["mlp.0.weight"])
    assert again["actor_state_dict"]["distribution.std_param"].tolist() == pytest.approx([0.4] * 15)
    assert again["iter"] == 0
