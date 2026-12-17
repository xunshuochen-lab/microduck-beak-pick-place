"""Video of a beak teacher or student: several random episodes side by side. A clip whose
duck falls stops there with a red bar (the env would go on with a new episode).

    uv run python scripts/beak_video.py --student logs/rsl_rl/beak_student/<run>/student_final.pt --out beak.mp4
    uv run python scripts/beak_video.py --task place --teacher logs/rsl_rl/beak_place/<run>/model_1000.pt
For a student the picture in the corner is what its head depth camera sees. The bar at the bottom is the
phase; a yellow strip above it means the target is out of sight (searching).
"""

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beak_eval import TASKS, make_cfg, student_act, teacher_act

from mjlab_microduck.beak_student import MAX_DEPTH, BeakStudent, encode_depth

# Walking, picking, holding; carrying, placing, done (bar at the bottom of each clip).
COLORS = ((90, 90, 90), (230, 150, 30), (40, 170, 70), (40, 110, 190), (140, 70, 170), (15, 120, 90))
NAMES = ("walk", "pick", "hold", "carry", "place", "done")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="pick")
    p.add_argument("--wide-prob", type=float, help="--task wide: share of wide episodes (default: as trained)")
    p.add_argument("--teacher")
    p.add_argument("--student")
    p.add_argument("--out", default="beak_pick.mp4")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--rows", type=int, default=2)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--near", type=float, default=0.0, help="share of episodes starting at the block")
    p.add_argument("--held", type=float, default=0.0,
                   help="place tasks: share of episodes starting with the block in the beak (carrying to the box)")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    dev, n = "cuda:0", a.cols * a.rows
    if a.student:
        a.task = torch.load(a.student, map_location="cpu", weights_only=False).get("task", a.task)
    cfg = make_cfg(a.task, True, n, a.seed, near_prob=a.near, wide_prob=a.wide_prob)
    cfg.events["reset_block"].params["held_prob"] = a.held
    cfg.episode_length_s = a.seconds + 1.0
    env = ManagerBasedRlEnv(cfg, device=dev)
    student = None if a.teacher else BeakStudent.load(a.student, dev).eval()
    act = teacher_act(a.teacher, dev) if a.teacher else student_act(student, n, dev)
    view_depth = student.cfg.max_depth if student else MAX_DEPTH  # the corner picture: 8 bits over its range
    obs, _ = env.reset(seed=a.seed)
    cmd = env.command_manager.get_term("beak")

    model = env.sim.mj_model
    w, h = 480, 400
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    renderer, data = mujoco.Renderer(model, h, w), mujoco.MjData(model)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 0.75, -18.0
    root = env.sim.data.qpos[:, :7].cpu().numpy()
    yaw0 = np.degrees(2 * np.arctan2(root[:, 6], root[:, 3]))
    look = root[:, :3].copy()
    done = torch.ones(n, dtype=torch.bool, device=dev)
    clips: list = [None] * n
    fell = torch.zeros(n, dtype=torch.bool)
    with torch.no_grad(), imageio.get_writer(a.out, fps=50, quality=8, macro_block_size=1) as video:
        for _ in range(int(a.seconds / env.step_dt)):
            qpos = env.sim.data.qpos.cpu().numpy()
            eye = encode_depth(env.scene["eye_depth"].data.depth, "u8", view_depth).cpu().numpy()
            searching = cmd.searching.cpu().numpy() if hasattr(cmd, "searching") else None
            for i in range(n):
                if fell[i]:
                    clips[i][-10:] = (200, 30, 30)
                    continue
                data.qpos[:] = qpos[i]
                mujoco.mj_forward(model, data)
                look[i] += 0.08 * (qpos[i, :3] - look[i])
                cam.lookat[:] = [look[i, 0], look[i, 1], 0.09]
                cam.azimuth = yaw0[i] + 125.0
                renderer.update_scene(data, cam, opt)
                img = renderer.render().copy()
                if a.student:
                    img[6:134, 6:134] = np.kron(eye[i], np.ones((2, 2), np.uint8))[..., None]
                img[-10:] = COLORS[int(cmd.mode[i])]
                if searching is not None and searching[i]:
                    img[-16:-10] = (240, 200, 40)  # target out of sight: searching
                clips[i] = img
            video.append_data(np.vstack([np.hstack(clips[r * a.cols:(r + 1) * a.cols]) for r in range(a.rows)]))
            obs, _, terminated, timeout, _ = env.step(act(env, obs, done))
            done = terminated | timeout
            fell |= terminated.cpu()
    print("wrote", a.out, "| last phase per clip:",
          ["fell" if f else NAMES[int(m)] for f, m in zip(fell, cmd.mode, strict=True)])


if __name__ == "__main__":
    main()
