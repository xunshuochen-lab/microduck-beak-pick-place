# Microduck 叼方块、放进盒子（仿真）

*Microduck beak pick-and-place in simulation: a privileged PPO teacher, a depth-camera student distilled with DAgger, and the same student fine-tuned with PPO. Documentation is in Chinese.*

Microduck 是一只约 25 cm 高、约 800 g 的双足机器人，15 个关节（含嘴）。这个仓库让它用头上的深度相机找到地上的方块，走过去弯腰用嘴叼起来，再叼到盒子前放进去。全程只在仿真里做（mjlab 1.3.0 / MuJoCo Warp），没有上真机。

![微调后的学生，6 个随机的宽场景回合](docs/demo_student_rl.gif)

*只靠相机和自身感觉的学生（交付结果三），6 个随机的宽场景回合。每格左上角是它看到的深度图，底部的色条是当前阶段。完整录像在 [`docs/videos/`](docs/videos/)。*

方法分三步，每一步有一个交付结果：

1. **教师**：直接读方块和盒子的真实位置，用 PPO 和任务奖励训练。
2. **蒸馏出的学生**：只有 64×64 深度图和自身感觉，用 DAgger 模仿教师的动作。
3. **强化学习微调后的学生**：同一个学生网络，再用教师的任务奖励做 PPO 微调。

设计、每一轮发现的问题和改法、走过的弯路、复现命令，都写在 66 页的手册里：[`docs/Microduck叼方块训练手册.pdf`](docs/Microduck叼方块训练手册.pdf)。

---

## 三个交付结果

| 交付结果 | 网络的输入 | 训练方式 | 宽场景放进盒子 | 老场景放进盒子 | 手册 |
|---|---|---|---|---|---|
| 一、教师 `wide_turn1` | 自身感觉 + 指令 + 方块和盒子的真实位姿（97 个数） | PPO | 90.7% | 99.4% | 第 4～8、11 章 |
| 二、蒸馏出的学生 `wide_s2c` | 深度图 + 自身感觉 | DAgger 模仿教师 | 83.7% | 89.9% | 第 9～14 章 |
| 三、微调后的学生 `wide_rl4` | 深度图 + 自身感觉 | PPO 微调 | **95.5%** | **97.9%** | 第 15 章 |

- **怎么测的**：被测的网络自己控制，不加动作扰动，保留环境随机化，每只鸭子一个 30 秒的回合，方块最后在盒子里算成功。教师和蒸馏学生各 2048 个回合，微调学生 4096 个回合（两个随机种子：宽场景 95.6% / 95.3%，老场景 97.9% / 97.9%）。原始结果在 [`docs/eval_results.json`](docs/eval_results.json)。
- **老场景**：方块在前方 15～35 cm、左右 ±23° 以内，盒子在叼方块位置前方 24～50 cm。
- **宽场景**：方块在周围任意方向、离身体 11～50 cm，盒子在周围任意方向、离中心 25～90 cm，常常要先转身找。
- **教师在宽场景为什么比学生低**：它有 7.2% 的回合摔倒，微调后的学生只有 0.2%。
- **全部是仿真成绩**，没有在真机上验证过。GPU 仿真不是逐位可复现的，同一个种子重复跑，结果也会有小幅波动。

### 存档和录像

| 交付结果 | 存档（`pretrained_checkpoints/` 下） | 录像（`docs/videos/` 下） |
|---|---|---|
| 一、教师 | `beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt` | `叼方块宽场景教师_wide_turn1_6个宽场景回合.mp4`<br>`叼方块宽场景教师_wide_turn1_叼着找盒子_6个回合.mp4` |
| 二、蒸馏出的学生 | `beak_student/2026-12-16_19-04-02_wide_s2c/student_final.pt` | `叼方块学生第2c轮_wide_s2c_6个宽场景回合.mp4`<br>`叼方块学生第2c轮_wide_s2c_叼着方块开局_6个回合.mp4` |
| 三、微调后的学生 | `beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt` | `叼方块学生强化学习微调_wide_rl4_6个宽场景回合.mp4`<br>`叼方块学生强化学习微调_wide_rl4_叼着方块开局_6个回合.mp4` |

每段录像是 6 个随机回合，用来看动作，不代表成功率。存档的细节见 [`pretrained_checkpoints/README.md`](pretrained_checkpoints/README.md)。

### 还没解决的问题

- **方块丢了以后叼不回来。** 这是剩下的失败里最主要的一种。专门的测试里（把叼着的方块打掉，看最后能不能放进盒子，512 个回合），丢过方块的回合学生有 73.1% 最后放进了盒子，教师有 90.0%。原因分析和下一步的想法在手册 15.8、15.12 节。
- **对比实验没有做**：去掉时间记忆的学生、去掉相机的学生。
- 走过的弯路（失败的几轮蒸馏、没起作用的微调设置）只记在手册里，它们的存档和录像没有放进这个仓库。

---

## 目录结构

```text
.
├── README.md
├── NOTICE.md                         # 代码来源、改了哪些文件、删了什么
├── LICENSE / LICENSE-MODELS.md       # 上游的许可：代码 Apache-2.0，STL 模型 CC BY-NC-SA 4.0
├── pyproject.toml / uv.lock
├── docs/
│   ├── Microduck叼方块训练手册.pdf     # 66 页的完整过程
│   ├── demo_student_rl.gif
│   ├── eval_results.json             # 三个存档的测评结果
│   └── videos/                       # 三个交付结果各两段录像
├── pretrained_checkpoints/           # 三个交付的存档
├── src/mjlab_microduck/
│   ├── beak_student.py               # 学生网络、教师和评分网络的读取、微调用的部件
│   ├── tasks/
│   │   ├── microduck_beak_pick_env_cfg.py    # 教师一的任务（叼方块）和教师的网络设置
│   │   ├── microduck_beak_place_env_cfg.py   # 教师二的任务（放进盒子）和宽场景的三个版本
│   │   ├── mdp.py                            # 阶段状态机、指令、奖励、观测、开局摆放（文件末尾的 Beak 部分）
│   │   └── microduck_velocity_env_cfg.py     # 上游的行走任务，叼方块任务建在它上面
│   ├── robot/                        # 机器人模型；microduck_constants.py 末尾是方块、盒子、嘴的薄板、头部相机
│   └── actuator/ …                   # 上游的舵机模型和训练入口
├── scripts/
│   ├── distill_beak_student.py       # 第二步：蒸馏（DAgger）
│   ├── finetune_beak_student.py      # 第三步：强化学习微调（PPO）
│   ├── beak_eval.py / beak_video.py  # 测评、录像
│   ├── beak_student_diag.py / beak_stuck.py / beak_knock_eval.py   # 学生的诊断
│   ├── beak_anticheat.py / beak_visibility.py                      # 教师的检查
│   └── beak_warm_start.py / beak_merge.py                          # 教师训练时转换起点
└── tests/test_beak_*.py              # 80 个测试，CPU 上跑
```

### 网络在哪

| 网络 | 位置 | 结构 |
|---|---|---|
| 教师（动作网络和评分网络） | `MicroduckBeakPickRlCfg`，在 `src/mjlab_microduck/tasks/microduck_beak_pick_env_cfg.py`；放进盒子的几个任务沿用它 | rsl_rl 的 MLP，512 → 256 → 128，ELU |
| 学生 | `BeakStudent`，在 `src/mjlab_microduck/beak_student.py` | 深度图 4 层卷积 → 128，自身感觉全连接 → 128，融合后过 6 层因果一维时间卷积（膨胀 1、2、4、8、16、32，记约 2.5 秒），输出 15 个关节目标和 17 个辅助预测；共 0.60 M 参数 |
| 蒸馏 | `scripts/distill_beak_student.py` | 学生自己控制，教师在同一状态下给出动作当标签 |
| 微调 | `scripts/finetune_beak_student.py`，用到 `beak_student.py` 里的 `FrameRing`、`Critic`、`gae` | PPO；冻结每帧的编码，只练时间卷积和输出头；评分网络从教师的接过来 |

---

## 环境

需要 NVIDIA 显卡和 [uv](https://docs.astral.sh/uv/)。只在 Windows 11 + RTX 5070（12 GB）上跑过。

```powershell
uv sync
```

```powershell
uv run --with pytest pytest tests -q
```

第一次 `uv sync` 会下载几个 GB 的 PyTorch 和 CUDA 依赖。测试不用显卡，应该是 80 个全过。

---

## 回放和测评三个存档

下面的命令都在仓库根目录运行。2048 个回合的测评在 RTX 5070 上约 7 分钟。

教师（`--wide-prob 1` 是宽场景，`0` 是老场景）：

```powershell
uv run python scripts/beak_eval.py --task wide_turn --wide-prob 1 --num-envs 2048 --teacher pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt
```

蒸馏出的学生：

```powershell
uv run python scripts/beak_eval.py --wide-prob 1 --num-envs 2048 --student pretrained_checkpoints/beak_student/2026-12-16_19-04-02_wide_s2c/student_final.pt
```

微调后的学生：

```powershell
uv run python scripts/beak_eval.py --wide-prob 1 --num-envs 2048 --student pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt
```

录一段新的录像（学生的画面左上角带深度图）：

```powershell
uv run python scripts/beak_video.py --wide-prob 1 --seconds 20 --student pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt --out student_rl.mp4
```

学生的三个诊断：把方块打掉以后还能不能放进盒子；到 30 秒没完成的回合各停在哪；各阶段花的时间和动作离教师多远。

```powershell
uv run python scripts/beak_knock_eval.py pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt 1 512 0.5
```

```powershell
uv run python scripts/beak_stuck.py pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt 1 512
```

```powershell
uv run python scripts/beak_student_diag.py pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt 1 256 student
```

---

## 训练

新的训练结果写到 `logs/rsl_rl/` 下（不进 git）。完整的命令和每一轮的设置在手册附录 A.3 和第 15.11 节。

### 第一步：教师

教师是一条链接着练出来的，一共五段，每段从上一段的存档开始：

| 段 | 任务 | 手册命令里的规模 |
|---|---|---|
| 行走策略 | `Mjlab-Velocity-Flat-MicroDuck` | 4096 只 × 3000 轮 |
| 教师一：叼方块 | `Mjlab-BeakPick-Flat-MicroDuck` | 4096 只 × 1500 轮 |
| 教师二：放进盒子 | `Mjlab-BeakPlace-Flat-MicroDuck` | 4096 只 × 1500 轮 |
| 加宽场景 | `Mjlab-BeakPlaceWide-Flat-MicroDuck` | 4096 只 × 1000 轮 |
| 叼着方块转身找盒子 | `Mjlab-BeakPlaceWideTurn-Flat-MicroDuck` | 4096 只 × 500 轮 |

仓库里只放了最后一段的结果。从头复现要按手册附录 A.3 的顺序来，中间用 `scripts/beak_warm_start.py` 和 `scripts/beak_merge.py` 转换起点。行走任务默认用 wandb 记日志，没登录 wandb 时加 `--agent.logger tensorboard`。

要从交付的教师接着练，先把它的目录复制到 `logs/rsl_rl/beak_place/` 下：

```powershell
Copy-Item -Recurse pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1 logs/rsl_rl/beak_place/
```

```powershell
uv run train Mjlab-BeakPlaceWideTurn-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 500 --agent.resume True --agent.load-run '^2026-12-16_09-56-58_wide_turn1$' --agent.load-checkpoint '^model_2998.pt$' --agent.run-name my_run
```

### 第二步：蒸馏

交付的学生是三轮接着练出来的（手册第 12、13 章）。第一轮从教师开始，先模仿 100 轮，再按阈值让教师接管，最后放手：

```powershell
uv run python scripts/distill_beak_student.py --task wide_turn --teacher pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt --bc-iterations 100 --gate 0.2,0.35,0.5,off --held 0.2 --batches 18 --iterations 600 --name wide_s2
```

这一轮单独用是失败的（学生自己控制时成功率接近 0）。后两轮用 `--init` 接着练：第 2b 轮从这一轮的第 250 轮开始，第 2c 轮从 2b 的结果开始，调了接管阈值、教师示范的比例和学习率。命令在手册附录 A.3。

### 第三步：强化学习微调

第 1 轮，从蒸馏出的学生开始，2048 只鸭子 1000 轮，RTX 5070 上约 3 小时：

```powershell
uv run python scripts/finetune_beak_student.py --student pretrained_checkpoints/beak_student/2026-12-16_19-04-02_wide_s2c/student_final.pt --teacher pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt --num-envs 2048 --iterations 1000 --name wide_rl1
```

交付的存档是第 2 轮的：从第 1 轮的结果接着练，训练时把叼着的方块打掉（`--knock 0.35`），弯腰 2 秒看不见方块就退回去重新看（`--relook-steps 100`）。要从交付的存档再接着练，把评分网络也接上：

```powershell
uv run python scripts/finetune_beak_student.py --student pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt --critic pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/critic_400.pt --critic-iterations 10 --teacher pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt --num-envs 2048 --iterations 400 --knock 0.35 --relook-steps 100 --name my_rl
```

---

## 手册里的路径怎么对应到这个仓库

手册是在原来的工作目录里写的，路径和这里有三处不同：

| 手册里写的 | 这个仓库里 |
|---|---|
| “在 `microduck_rl` 目录下运行” | 在仓库根目录运行 |
| `logs/rsl_rl/beak_place/2026-12-16_09-56-58_wide_turn1/…`<br>`logs/rsl_rl/beak_student/2026-12-16_19-04-02_wide_s2c/…`<br>`logs/rsl_rl/beak_student/2026-12-17_04-17-57_wide_rl4/…` | 把 `logs/rsl_rl/` 换成 `pretrained_checkpoints/` |
| `docs/叼方块….mp4` | `docs/videos/叼方块….mp4` |

手册里提到的其它训练目录（`place3`、`wide1b`、`wide_s2`、`wide_rl1` 等）是中间结果或失败的尝试，没有放进来。

---

## 代码来源和许可

代码建在 Pollen Robotics 的 [microduck_rl](https://github.com/pollen-robotics/microduck_rl) 上（`develop` 分支，提交 `5cb94ac`，2026-12-08）。机器人模型、舵机模型、行走任务和训练入口都是上游的；叼方块的任务、学生网络、蒸馏、微调、测评脚本和测试是新增的。上游里和这个任务无关的环境、脚本和测试已经删掉。逐个文件的说明见 [NOTICE.md](NOTICE.md)。

- 代码：Apache-2.0，见 [LICENSE](LICENSE)。
- 机器人的 STL 模型文件（`src/mjlab_microduck/robot/microduck/assets/*.stl`）：版权属于 Pollen Robotics，CC BY-NC-SA 4.0，**不能商用**，见 [LICENSE-MODELS.md](LICENSE-MODELS.md)。
