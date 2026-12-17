"""BeakPlace: the box, the three modes after HELD and what they pay (CPU)."""

from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab_microduck import layout
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_beak_place_env_cfg as place

TASK = "Mjlab-BeakPlace-Flat-MicroDuck"


def test_box_is_open_on_top_and_bigger_than_the_block():
    model = mc.get_box_spec().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = data.body("box").xpos
    hit = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(model, data, base + [0, 0, 0.2], [0.0, 0.0, -1.0], None, 1, -1, hit)
    assert model.geom(int(hit[0])).name == "box_floor" and distance == pytest.approx(0.2 - mc.BOX_WALL)
    assert model.body("box").mass[0] == pytest.approx(mc.BOX_MASS)
    assert mc.BOX_INNER_HALF > mc.BLOCK_HALF[2] * 2
    cfg = mdp.BeakPlaceCommandCfg()
    assert cfg.box_inner == mc.BOX_INNER_HALF and cfg.box_height == mc.BOX_HEIGHT
    assert cfg.release_z[0] - mc.BLOCK_HALF[2] > mc.BOX_HEIGHT and cfg.open_z > cfg.release_z[1]


def test_scene_and_observations_extend_the_first_teacher():
    cfg, pick = load_env_cfg(TASK), load_env_cfg("Mjlab-BeakPick-Flat-MicroDuck")
    assert list(cfg.scene.entities) == ["robot", "block", "box"]
    for g in ("actor", "critic"):  # appended: the first teacher's weights stay valid
        assert list(cfg.observations[g].terms) == [*pick.observations[g].terms, "beak_box"]
    events = list(cfg.events)
    assert events.index("reset_box") == events.index("reset_block") + 1
    assert list(cfg.commands)[0] == "beak" and isinstance(cfg.commands["beak"], mdp.BeakPlaceCommandCfg)
    assert load_env_cfg(TASK, play=True).events["reset_block"].params["held_prob"] == 0


def test_signs_and_stage_order():
    r = load_env_cfg(TASK).rewards
    for k in ("beak_over_box", "beak_stage", "beak_lift", "stand_up"):
        assert r[k].weight > 0
    for k in ("beak_box_knocked", "beak_held_shake", "beak_trunk_low", "beak_head_lean", "action_rate_l2"):
        assert r[k].weight < 0
    _, _, held, carry, over, done = place.STAGE_BONUS
    w = lambda *ks: sum(r[k].weight for k in ks)
    held_best = held + w("beak_lift", "stand_up", "feet_planted", "upright", "head_pose_tracking")
    carry_usual = carry + w("track_linear_velocity", "track_angular_velocity", "upright", "head_pose_tracking") + 1.5
    assert carry_usual > held_best                              # going on pays more than standing there
    assert over + r["feet_planted"].weight > carry_usual        # ... and so does arriving
    assert done + w("stand_up", "feet_planted", "upright") > over + w("beak_over_box", "feet_planted") + 1


class _Place(mdp.BeakPlaceCommand):
    """The command term with its geometry set by hand."""

    def __init__(self):
        self.cfg = mdp.BeakPlaceCommandCfg()
        self._env = NS(num_envs=1, device="cpu", step_dt=0.02, common_step_counter=0)
        self.metrics = {k: torch.zeros(1) for k in ("success", "grasped", "reached", "drops", "carried", "box_moved")}
        self.mode = torch.tensor([mdp.BEAK_HELD])
        self.twist, self.head, self.mouth = torch.zeros(1, 3), torch.zeros(1, 4), torch.zeros(1, 1)
        self.close_time, self.open_time = torch.full((1,), -1.0), torch.full((1,), -1.0)
        self.grip, self.lost, self.out, self.inside, self.away, self.look, self.unseen = (
            torch.zeros(1, dtype=torch.long) for _ in range(7))
        self.look_angle = torch.zeros(1)
        self.high_time, self.done_time = torch.zeros(1), torch.zeros(1)
        self.robot = NS(data=NS(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]])))
        self.box = NS(data=NS(root_link_pos_w=torch.zeros(1, 3)))
        self.box_start = torch.zeros(1, 2)
        self.block_xy = self.feet_xy = torch.tensor([[0.064, 0.0]])
        self.box_at(0.4)
        self.block(in_beak=True, z=0.2)

    num_envs = property(lambda self: 1)
    device = property(lambda self: "cpu")

    def box_at(self, x, y=0.0):
        self.box_xy = self.box_feet_xy = torch.tensor([[x, y]])

    def block(self, in_beak, z, x=0.3, y=0.0):
        """Height above the floor = above the box's underside; x, y from the box's middle."""
        self.touch = torch.full((1, 2), in_beak)
        self.block_tip = torch.tensor([[-0.005, 0.0, -0.01] if in_beak else [0.1, 0.0, -0.1]])
        self.block_z = torch.tensor([z])
        self.block_in_box = torch.tensor([[x, y, z]])
        self.in_box = torch.tensor([abs(x) < 0.05 and abs(y) < 0.05 and z < 0.05])

    def tick(self, n=1):
        for _ in range(n):
            self._update_mode()
            self._write_twist()
            self._write_head()


CLOSED, OPEN = layout.MOUTH_CLOSED, layout.MOUTH_OPEN


def test_carry_place_done():
    c = _Place()
    c.tick(10)
    assert c.mode[0] == mdp.BEAK_HELD and (c.twist == 0).all()  # first stand still with it
    c.look_angle[:] = 1.0
    c.tick(30)
    assert c.mode[0] == mdp.BEAK_CARRY and (c.twist == 0).all()  # looks for the box before it walks
    c.look_angle[:] = 0.0
    c.tick(c.cfg.look_first)
    assert c.twist[0, 0] > 0.08 and c.mouth[0, 0] == pytest.approx(CLOSED)
    c.tick(c.cfg.look_steps)
    c.box_at(0.115)
    c.block(in_beak=True, z=0.2, x=-0.05)
    c.tick(2)
    assert c.mode[0] == mdp.BEAK_PLACE and (c.twist == 0).all() and c.mouth[0, 0] == pytest.approx(CLOSED)
    c.block(in_beak=True, z=0.15, x=0.0)                        # over the box but too high
    c.tick(5)
    assert c.mouth[0, 0] == pytest.approx(CLOSED)
    c.block(in_beak=True, z=0.085, x=0.01)
    c.tick()
    assert c.mouth[0, 0] == pytest.approx(OPEN)
    c.block(in_beak=False, z=0.06, x=0.01)                      # falling
    c.tick(5)
    assert c.mode[0] == mdp.BEAK_PLACE and c.metrics["success"][0] == 0
    c.block(in_beak=False, z=0.014, x=0.01)
    c.tick(c.cfg.inside_steps)
    assert c.mode[0] == mdp.BEAK_DONE and c.mouth[0, 0] == pytest.approx(CLOSED)
    c.tick(int(c.cfg.done_s / 0.02) + 1)
    assert c.metrics["success"][0] == 1 and c.metrics["drops"][0] == 0


def test_tossing_the_block_in_on_the_way_is_not_done():
    c = _Place()
    c.tick(60)
    assert c.mode[0] == mdp.BEAK_CARRY
    c.block(in_beak=False, z=0.014, x=0.01)
    c.tick(60)
    assert c.mode[0] == mdp.BEAK_CARRY and c.metrics["drops"][0] == 0
    c.box_at(0.115)                                             # it still has to walk up to the box
    c.tick(3)
    assert c.mode[0] == mdp.BEAK_DONE


def test_a_block_dropped_outside_is_picked_up_again():
    c = _Place()
    c.tick(25)
    c.block(in_beak=False, z=0.014, x=0.3)
    c.tick(c.cfg.lost_steps)
    assert c.mode[0] == mdp.BEAK_APPROACH and c.metrics["drops"][0] == 1
    c = _Place()
    c.tick(25)
    c.box_at(0.115)
    c.tick(c.cfg.look_steps + 1)
    assert c.mode[0] == mdp.BEAK_PLACE
    c.block(in_beak=False, z=0.014, x=0.07)                     # next to the box
    c.tick(c.cfg.place_lost_steps)
    assert c.mode[0] in (mdp.BEAK_APPROACH, mdp.BEAK_PICK) and c.metrics["success"][0] == 0


def test_holding_the_block_inside_the_box_is_not_done():
    c = _Place()
    c.mode[:] = mdp.BEAK_PLACE
    c.box_at(0.115)
    c.block(in_beak=True, z=0.03, x=0.0)
    c.tick(50)
    assert c.mode[0] == mdp.BEAK_PLACE and c.metrics["success"][0] == 0


def test_reset_starts_the_box_distance_anew():
    c = _Place()
    c.box_start[:] = float("nan")
    c.box.data.root_link_pos_w = torch.tensor([[12.0, 0.0, 0.0]])
    c.tick()
    assert c.metrics["box_moved"][0] == 0
    c.box.data.root_link_pos_w = torch.tensor([[12.03, 0.0, 0.0]])
    c.tick()
    assert c.metrics["box_moved"][0] == pytest.approx(0.03, abs=1e-4)


def test_old_teacher_sees_only_modes_it_knows():
    c = _Place()
    c.mode = torch.arange(6)
    assert c.command.shape == (6, 3) and (c.command.sum(-1) == 1).all()
    assert c.command[:3].argmax(-1).tolist() == [0, 1, 2]


def test_gentleness_costs():
    c = NS(mode=torch.tensor([mdp.BEAK_PLACE, mdp.BEAK_PLACE, mdp.BEAK_CARRY]))
    c.fresh = lambda: c
    ang = torch.tensor([0.03, 0.175, 1.0])
    c.box = NS(data=NS(root_link_quat_w=torch.stack((torch.cos(ang / 2), 0 * ang, torch.sin(ang / 2), 0 * ang), -1)))
    feet = NS(data=NS(found=torch.tensor([[1, 0], [0, 0], [0, 0]])))
    env = NS(command_manager=NS(get_term=lambda name: c), scene=NS(sensors={"feet_ground_contact": feet}))
    assert mdp.beak_box_tilt(env).tolist() == pytest.approx([0, 0.5, 1], abs=1e-3)
    assert mdp.beak_hop(env).tolist() == [0, 1, 0]
    r = load_env_cfg(TASK).rewards
    assert r["beak_box_tilt"].weight < 0 and r["beak_hop"].weight < 0
