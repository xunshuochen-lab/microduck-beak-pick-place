# 代码来源和改动 / Origin and changes

This repository is a derivative work of
[pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl),
branch `develop`, commit `5cb94acc14fdaeca0e0e2b20e076b18761db0aaf` (2026-12-08),
copyright Pollen Robotics.

- Code is licensed under the Apache License 2.0, see [LICENSE](LICENSE).
- The 3D model files `src/mjlab_microduck/robot/microduck/assets/*.stl` are copyright
  Pollen Robotics and licensed under CC BY-NC-SA 4.0 (non-commercial, share-alike), see
  [LICENSE-MODELS.md](LICENSE-MODELS.md). They are included unmodified.

本仓库是在 pollen-robotics/microduck_rl（`develop` 分支，提交 `5cb94ac`）的基础上改出来的。下面列出相对上游的全部改动。没有列出的文件和上游相同。

## 新增的文件

| 文件 | 内容 |
|---|---|
| `src/mjlab_microduck/beak_student.py` | 学生网络，教师和评分网络的读取，微调用的部件 |
| `src/mjlab_microduck/tasks/microduck_beak_pick_env_cfg.py` | 叼方块任务（教师一） |
| `src/mjlab_microduck/tasks/microduck_beak_place_env_cfg.py` | 放进盒子任务（教师二）和宽场景的三个版本 |
| `scripts/beak_*.py`（9 个） | 测评、录像、诊断、检查、转换起点 |
| `scripts/distill_beak_student.py` | 学生蒸馏 |
| `scripts/finetune_beak_student.py` | 学生的强化学习微调 |
| `tests/test_beak_*.py`（4 个） | 80 个测试 |
| `pretrained_checkpoints/`、`docs/` | 存档、手册、录像、测评结果 |
| `README.md`、`NOTICE.md`、`.gitignore`、`.gitattributes` | 本仓库自己的说明和设置 |

## 修改过的上游文件

| 文件 | 改了什么 |
|---|---|
| `src/mjlab_microduck/tasks/mdp.py` | 文件末尾新增 Beak 部分（阶段状态机、指令、奖励、观测、开局摆放，约 1180 行）；新增 Patch 7（续训时提高腿部动作噪声，43 行）；一行 import 多了 `quat_mul` |
| `src/mjlab_microduck/robot/microduck_constants.py` | 文件末尾新增叼方块用的机器人配置（嘴的薄板、头部相机）、方块、盒子、起身的姿势链（约 220 行）；开头多了 3 行 import |
| `src/mjlab_microduck/tasks/__init__.py` | 只注册行走任务和 5 个叼方块任务 |
| `src/mjlab_microduck/hf_jobs.py` | 把环境变量 `MICRODUCK_MIN_ACTION_STD` 转发给远程任务（3 行） |
| `pyproject.toml` | Windows 上从 PyTorch 的 cu128 源安装 torch；去掉 `duck-body`、`publish`、`share-training` 三个命令行入口（对应的模块已删）；改了 description |
| `uv.lock` | 随上面的 torch 源重新生成 |

## 删掉的上游内容

和叼方块任务无关，为了让仓库只包含这一个任务而删掉：

- 其它任务的环境配置：`tasks/microduck_{ball_kick,ground_pick,roller_crouch,roller_slope,roller_standup,roulade,sitstand,spin,standup,velstand,velocity_rollers,velocity_swizzle}_env_cfg.py`，以及 `tasks/backlash.py`、`tasks/distill.py`、`tasks/slope_terrain.py`、`tasks/testbench_env_cfg.py`
- `src/mjlab_microduck/pickup/`、`publish/`、`sim/`、`export.py`
- `src/mjlab_microduck/robot/testbench_constants.py`、`robot/xl330_test_bench/`
- `scripts/` 下除 `hf/` 以外的上游脚本，`tests/` 下的上游测试
- 上游的 `README.md`、`AGENTS.md`、`docs/`

需要这些内容请直接用上游仓库。
