# 三个交付的存档

目录名和原来训练时 `logs/rsl_rl/` 下的一样，手册里的路径把 `logs/rsl_rl/` 换成 `pretrained_checkpoints/` 就能用。

| 交付结果 | 文件 | 大小 | 来自 |
|---|---|---|---|
| 一、教师 | `beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt` | 5.3 MB | 任务 `Mjlab-BeakPlaceWideTurn-Flat-MicroDuck` 的第 2998 轮 |
| 二、蒸馏出的学生 | `beak_student/2026-12-16_19-04-02_wide_s2c/student_final.pt` | 2.4 MB | 蒸馏第 2c 轮的最终存档 |
| 三、微调后的学生 | `beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt` | 2.4 MB | 强化学习微调第 2 轮的第 400 轮 |
| （微调的评分网络） | `beak_student/2026-12-17_04-17-57_wide_rl4/critic_400.pt` | 0.9 MB | 和 `student_400.pt` 同一轮，接着微调时用 |

成绩（放进盒子的比例，宽场景 / 老场景）：教师 90.7% / 99.4%，蒸馏出的学生 83.7% / 89.9%，微调后的学生 95.5% / 97.9%。测法和原始数字见 [`../docs/eval_results.json`](../docs/eval_results.json) 和手册第 15.9 节。

## 文件里有什么

- **`model_2998.pt`**：rsl_rl 的训练存档，包含动作网络（`actor_state_dict`）、评分网络（`critic_state_dict`）、优化器状态和轮数。同目录的 `params/env.yaml`、`params/agent.yaml` 是这次训练的完整环境设置和 PPO 设置。
- **`student_final.pt`、`student_400.pt`**：学生网络的设置（`cfg`）和权重（`model`），以及任务名（`task`）、教师的路径（`teacher`）和轮数。`student_400.pt` 另外记了它是从哪个存档接着练的（`finetuned_from`）。这两个路径是训练时的原始路径，只作记录，读取时不会用到。
- **`critic_400.pt`**：微调时的评分网络（`critic_state_dict`）。它读方块和盒子的真实位置，只在训练时用。

教师读特权信息（方块和盒子的真实位姿），不能单独拿去用在只有相机的场合。实际运行只需要学生。

## 怎么读

```python
from mjlab_microduck.beak_student import BeakStudent, Teacher

student = BeakStudent.load("pretrained_checkpoints/beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt", "cuda:0").eval()
teacher = Teacher("pretrained_checkpoints/beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt", "cuda:0")
```

怎样把它们接到仿真环境上逐步控制，见 `scripts/beak_eval.py` 里的 `student_act` 和 `teacher_act`。

## 校验（SHA-256）

```text
b6c501b48b4d60366240d622bcad8b82afef1643e9f15b3844949f0652e7887d  beak_place/2026-12-16_09-56-58_wide_turn1/model_2998.pt
fdd512dc17528bf3c17b2447669a8af9fcffcbfcdc0685ae3a71d6a8e422d706  beak_student/2026-12-16_19-04-02_wide_s2c/student_final.pt
96d842e91779115e2c11827cc41e406083a23dd24cc3a51a01413b507ceed7da  beak_student/2026-12-17_04-17-57_wide_rl4/student_400.pt
a6b106925a154e4f1a94668780dd811eaef695d6c5f714fb74b1865b7828884b  beak_student/2026-12-17_04-17-57_wide_rl4/critic_400.pt
```
