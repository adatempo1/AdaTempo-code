# AdaTempo + ACT

只包含 AdaTempo 的**离线数据加速**和**加速数据上的 ACT 训练**。
不含 DemoSpeedup、原速 ACT 基线实验、Diffusion Policy 或实机部署。
同一数据格式的所有任务共用入口，不需要传任务名。真机与 ALOHA 仿真
只因输入格式和 ACT 接口不同而分别使用 `real-world`、`simulation`。

## 一次性准备

在解压后的目录内运行（Python 3.10+）：

```bash
python -m pip install -r requirements-core.txt
```

上面只安装离线生成所需依赖。训练前请激活兼容的 ACT/PyTorch 环境，并
设置适用的 ACT 源码路径（也可以在训练命令中用 `--act-root` 传入）：

```bash
# 真机：目录内有 train_server.py 以及它依赖的 policy、utils 等模块
export ADATEMPO_REAL_ACT_ROOT=/path/to/real_act

# ALOHA 仿真：目录内有 constants.py 和 act/imitate_episodes.py
export ADATEMPO_SIM_ACT_ROOT=/path/to/aloha_act
```

应使用与现有项目兼容的 ACT checkout：真机入口提供
`discover_and_validate`、`make_loaders` 等接口；仿真入口提供可接收
`train_args` 的 `main`。不是任意 ACT 仓库都能直接替换。
这里依赖 ACT 模型和训练环境，但不会训练原速基线。

## 真机：以 Picking Cube 为例

**1. 传入 `cmin/cmax`，生成加速数据：**

```bash
python -m adatempo real-world generate \
  --source /path/to/picking_episodes --output runs/picking \
  --cmin 1.90 --cmax 3.80
```

**2. 直接用生成目录训练 ACT：**

```bash
python -m adatempo real-world train --run runs/picking
```

换任务时，第 1 条只换数据目录、输出目录和所需的 `cmin/cmax`；
第 2 条指向同一个输出目录。不需要改代码、注册任务或输入任务名。

输入是从 0 连续编号的 `episode_*.hdf5`，生成时使用 `/observations/qpos`
（T×14），训练还需要兼容 ACT 读取的同步相机、关节与动作字段。
默认读完整目录；可用 `--episodes N` 指定前 N 条，至少两条。
输出是 `runs/picking/labels/` 和 `run.json`。**原 HDF5 + 这些标签就是
加速训练数据**：训练时按加速后的时间索引读取图像并插值关节目标，
不另复制一套相机 HDF5。若移动了原数据目录，训练时加 `--source 新路径`。

## ALOHA 仿真：以 Transfer Cube 为例

**1. 生成加速数据：**

```bash
python -m adatempo simulation generate \
  --source /path/to/sim_transfer_episodes --output runs/transfer \
  --cmin 1.85 --cmax 3.80
```

**2. 用生成目录训练 ACT：**

```bash
python -m adatempo simulation train --run runs/transfer
```

换成 Insertion 或其他兼容的 ALOHA 数据时，只需替换数据路径、输出路径和加速上下限。
源 HDF5 需要 `action`、
`observations/qpos`、`observations/qvel` 和 `observations/images/top`。
仿真输出含重采样后的 `dataset/episode_*.hdf5`；第二条命令自动读取它。

## 常用参数与检查

- `--cmin` 和 `--cmax` 必须显式传入，要求 `1 <= cmin <= cmax`。
  上面的值来自包内 [论文参数参考](configs/paper_tasks.json)，不代表已找回历史训练的精确配置。
- 训练权重默认写到生成目录的 `act/`。可用 `--epochs`、`--chunk-size`、
  `--batch-size`、`--seed` 调整训练；生成和训练都不覆盖非空输出目录。
- 在训练命令后加 `--dry-run` 可先检查路径、显示将执行的命令，不启动训练。
- 自测：`python -m unittest discover -s tests -v`。用合成 HDF5
  验证离线生成、两条命令的参数衔接与缺失依赖检查；不验证 GPU 训练或论文结果。
