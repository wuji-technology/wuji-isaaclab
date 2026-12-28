# wuji-isaaclab

[English](README.md) | 简体中文

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver.svg)](https://isaac-sim.github.io/IsaacLab/v2.3.2/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![pre-commit](https://img.shields.io/github/actions/workflow/status/wuji-technology/wuji-isaaclab/pre-commit.yaml?logo=pre-commit&logoColor=white&label=pre-commit&color=brightgreen)](https://github.com/wuji-technology/wuji-isaaclab/actions/workflows/pre-commit.yaml)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

| 方块重定向 | 转笔 |
|:---:|:---:|
| ![WUJI Hand 2 方块重定向，上为仿真，下为真机](docs/images/demo-reorient.gif) | ![WUJI Hand 2 转笔，上为仿真，下为真机](docs/images/demo-pen-spin.gif) |

上：Isaac Lab 仿真 · 下：WUJI Hand 2 真机（均为 1× 实速）。

WUJI Hand 2 的手内方块重定向与转笔任务，使用 [rsl_rl](https://github.com/leggedrobotics/rsl_rl) PPO 在
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 2.3.2 和 Isaac Sim 5.1 上训练。

## 仓库结构

```text
wuji-isaaclab/
├── src/wuji_isaaclab/
│   ├── assets/                    // WUJI Hand 2、方块、笔和台架的配置
│   ├── rl/                        // rsl-rl runner、配置、ONNX 导出
│   ├── tasks/reorient/            // 重定向环境与 MDP 项
│   └── tasks/pen_spin/            // 转笔环境、MDP 项、动作配方
├── scripts/
│   ├── rsl_rl/                    // 训练 / 回放
│   └── tools/                     // 诊断工具
├── docker/                        // 可选的容器构建
└── pixi.toml                      // 环境与任务
```

## 安装

本仓库固定使用 Isaac Lab 2.3.2 和 Isaac Sim 5.1.0（Python 3.11）。

需要 Linux x86_64（glibc >= 2.35）、NVIDIA GPU 和 [pixi](https://pixi.sh)（已在 0.72.0 上测试）。NVIDIA 为 Isaac Sim 5.1
推荐的驱动版本是 580.65.06；本仓库的训练和回放也在 570.169 驱动上运行过。

```bash
git clone https://github.com/wuji-technology/wuji-isaaclab.git
cd wuji-isaaclab
pixi install
```

环境约 19 GB。`pixi.toml` 设置了 `OMNI_KIT_ACCEPT_EULA=YES`，因此运行下面的任务即表示接受
[Isaac Sim 许可协议](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)。

## 冒烟测试

`pixi install` 之后，跑两次训练迭代即可确认 Isaac Sim 能启动、资产能加载、训练能运行：

```bash
pixi run train --task Wuji-Hand2-Reorient-v0 --headless --num_envs 1024 --max_iterations 2
```

运行时会打印 `Learning iteration 0/2` 和 `Learning iteration 1/2` 两张表，以一行 `Training time: <N> seconds` 结束，并在
`logs/rsl_rl/wuji_hand2_reorient/<时间戳>/` 下留下 `model_0.pt` 和 `model_1.pt`。在 RTX 5090 上，Isaac Sim 建好缓存后不到
一分钟即可跑完；首次启动要多花几分钟。`Wuji-Hand2-PenSpin-v0` 的同样检查在下文转笔的命令块里，它需要先放好动作片段。

## 训练与回放

```bash
pixi run train --task Wuji-Hand2-Reorient-v0 --headless
pixi run play --task Wuji-Hand2-Reorient-Play-v0
```

训练默认使用 16384 个环境和 4000 次迭代，即发布权重所用的设置；显存较小时用 `--num_envs` 调整，想缩短训练用
`--max_iterations`。在 RTX 5090 上每次迭代约 6 秒。`play` 加载
`logs/rsl_rl/wuji_hand2_reorient/` 下最新的权重（或 `--checkpoint` 指定的权重），把 `policy.pt`、`policy.onnx` 和
`config.json` 导出到权重旁的 `exported/`，然后持续运行策略直到被中断；它也可以在没有显示器的机器上运行。

要回放发布的策略，解压[资源包](#发布资源)并传入其中的权重：

```bash
pixi run play --task Wuji-Hand2-Reorient-Play-v0 --checkpoint <bundle>/reorient/checkpoints/hand2/model.pt
```

转笔任务跟踪参考动作片段。把片段从资源包复制到仓库中（或者给 `train` 和 `play` 传
`env.commands.motion.clips_root=<bundle>/pen_spin/data/rawdata/clips`）；`tasks/pen_spin/data/recipe/` 下的配方决定每个
动作组使用哪些片段，默认是 `03_continuous_multi_axis`。

```bash
mkdir -p src/wuji_isaaclab/tasks/pen_spin/data/rawdata
cp -r <bundle>/pen_spin/data/rawdata/clips src/wuji_isaaclab/tasks/pen_spin/data/rawdata/
pixi run train --task Wuji-Hand2-PenSpin-v0 --headless --num_envs 1024 --max_iterations 2   # 冒烟测试
pixi run train --task Wuji-Hand2-PenSpin-v0 --headless
pixi run play --task Wuji-Hand2-PenSpin-Play-v0
pixi run play --task Wuji-Hand2-PenSpin-Play-v0 --checkpoint <bundle>/pen_spin/checkpoints/03_continuous_multi_axis/model.pt
```

转笔的日志在 `logs/rsl_rl/wuji_hand2_pen_spin/` 下；在 RTX 5090 上每次迭代约 8 秒。

`scripts/tools/record_demo.py` 把一个 Play 环境录成 mp4，并加上上方仿真画面中的台架、背景和灯光：

```bash
pixi run python scripts/tools/record_demo.py --task Wuji-Hand2-Reorient-Play-v0 \
  --checkpoint <bundle>/reorient/checkpoints/hand2/model.pt --output demo.mp4
```

## 发布资源

[v2026.12.25 release](https://github.com/wuji-technology/wuji-isaaclab/releases/tag/v2026.12.25) · [下载资源包](https://github.com/wuji-technology/wuji-isaaclab/releases/download/v2026.12.25/wuji-isaaclab-v2026.12.25-assets.zip)

解压到任意位置即可，例如仓库旁边。压缩包解压为 `wuji-isaaclab-v2026.12.25-assets/`，本文中写作 `<bundle>`；下表路径相对于它，
在其中运行 `sha256sum -c SHA256SUMS` 可校验文件。

| 包内路径 | 内容 |
|---|---|
| `reorient/checkpoints/hand2/` | `Wuji-Hand2-Reorient-v0` 策略：`model.pt`、`policy.onnx`、`config.json` 和 `params/`（训练配置） |
| `pen_spin/checkpoints/03_continuous_multi_axis/` | `Wuji-Hand2-PenSpin-v0` 策略，文件同上 |
| `pen_spin/data/rawdata/clips/`、`pen_spin/data/recipe/` | 转笔动作片段和配方 |

两个策略都是在单张 RTX 5090 上用 16384 个环境训练 4000 次迭代得到的（seed 42）：重定向用时 7 小时 12 分，转笔用时
8 小时 48 分。每个权重旁的 `params/` 记录了完整配置。

安装台架以及方块和笔的 CAD 文件在
[wuji-mjlab 资源包](https://github.com/wuji-technology/wuji-mjlab/releases)中。

## 任务

- `Wuji-Hand2-Reorient-v0`：固定基座的 WUJI Hand 2 在手掌中把方块转到随机采样的目标姿态。
- `Wuji-Hand2-PenSpin-v0`：固定基座的 WUJI Hand 2 跟踪参考动作片段，在手指间转笔；手后方的腕部台架是静态碰撞体。

两个任务的物理步进频率都是 200 Hz，控制频率是 50 Hz。

每个任务都有对应的 `-Play-v0` 版本，供 `play` 使用。

## Sim-to-Real 部署

导出的策略与 [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) 使用完全相同的观测、动作和 `config.json` 定义，
因此可以在它的真机部署栈上运行。按它的
[sim-to-real 指南](https://github.com/wuji-technology/wuji-mjlab/blob/main/docs/external/zh/sim2real.mdx)搭好平台后，
在 wuji-mjlab 的仓库目录（`<wuji-mjlab>`，`reorient-deploy` 和 `pen-spin-deploy` 环境由它定义）中把下面每条命令放在各自的终端里运行：

```bash
cd <wuji-mjlab>
pixi install -e reorient-deploy
# 回零并保持；启动 play-real 之前按 Ctrl+C
pixi run -e reorient-deploy home --hand right --ckpt <wuji-isaaclab>/logs/rsl_rl/wuji_hand2_reorient/<run>/exported/policy.onnx
# 方块位姿观测，保持运行
pixi run -e reorient-deploy vision
pixi run -e reorient-deploy play-real --hand right --ckpt <wuji-isaaclab>/logs/rsl_rl/wuji_hand2_reorient/<run>/exported/policy.onnx
```

`home` 保持手时所用的增益也从这个策略读取。`--ckpt` 也可以传发布的策略，例如
`<bundle>/reorient/checkpoints/hand2/policy.onnx`。
`config.json` 从 `policy.onnx` 所在目录读取。其中带有训练所用执行器的逐关节增益和力矩上限，单位为物理量
（`kp_nm_per_rad`、`kd_nm_s_per_rad`、`torque_limit_nm`）；以 `wuji_sdk` 的 MIT_V2 控制模式驱动手的部署栈会把它们原样写入手。
该模式最低要求固件 3.1.0，推荐升级至 3.3.1（3.3.0 及以上）。

转笔策略用独立导出工具导出后部署；它读取权重旁的 `params/`，不启动 Isaac Sim；对重定向权重，它写出与 `play` 相同的
`config.json` 和策略身份信息。在本仓库中执行：

```bash
pixi run python -m wuji_isaaclab.rl.standalone_export logs/rsl_rl/wuji_hand2_pen_spin/<run>/model_<N>.pt --out <export dir>
```

`<run>` 是 `logs/rsl_rl/wuji_hand2_pen_spin/` 下的一次运行目录，`<N>` 是其中某个权重的迭代号（最大的是最新的），
`<export dir>` 是任意输出目录。发布的转笔 `policy.onnx` 和 `config.json` 就是这样导出的。随后策略在同一部署栈的 `pen-spin-deploy` 环境中运行，
配合训练所用动作组中的一个片段：

```bash
cd <wuji-mjlab>
pixi install -e pen-spin-deploy
pixi run -e pen-spin-deploy pen-observer --preview         # 笔位姿观测，保持运行
pixi run -e pen-spin-deploy pen-policy \
  --policy <export dir>/policy.onnx \
  --motion <bundle>/pen_spin/data/rawdata/clips/03_continuous_multi_axis/clip_001.npz
```

等观测程序完成腕部标签采样、预览窗口里笔的轮廓跟上笔之后，再启动 `pen-policy`；检查方法见
[转笔部署指南](https://github.com/wuji-technology/wuji-mjlab/blob/main/src/wuji_mjlab/tasks/pen_spin/docs/deploy_zh.md)。
`--policy` 也可以传发布的 `<bundle>/pen_spin/checkpoints/03_continuous_multi_axis/policy.onnx`。

这套训练栈之外的灵巧手仿真器配置见 [wuji-sim](https://github.com/wuji-technology/wuji-sim)。

## 相关仓库

| 仓库 | 作用 |
|---|---|
| [wuji-description](https://github.com/wuji-technology/wuji-description) | 手的模型（URDF、MJCF、USD）；本仓库安装 PyPI 包 [`wuji-hand2-2-description`](https://pypi.org/project/wuji-hand2-2-description/) |
| [wuji-sim](https://github.com/wuji-technology/wuji-sim) | WUJI Hand 2 在 MuJoCo、MuJoCo Warp 和 Isaac Lab 3.0 上经过检查的最小配置与示例 |
| [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) | 同样任务的 mjlab 训练，以及本仓库导出的策略所用的真机部署栈 |
| [wuji-sdk](https://github.com/wuji-technology/wuji-sdk) | 部署栈驱动手所用的设备 SDK |

## 引用

如果本项目对你有帮助，欢迎引用：

```bibtex
@software{wuji2026isaaclab,
  title={WUJI-IsaacLab: RL Training for WUJI Hand Dexterous Manipulation in Isaac Lab},
  author={{Wuji Technology}},
  year={2026},
  url={https://github.com/wuji-technology/wuji-isaaclab}
}
```

## 支持

问题和缺陷请通过 [GitHub Issues](https://github.com/wuji-technology/wuji-isaaclab/issues) 反馈；其他事宜请联系 [support@wuji.tech](mailto:support@wuji.tech)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。

本项目依赖的 Isaac Sim 包含受专有许可条款约束的组件；见 [Isaac Sim 许可协议](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)。
