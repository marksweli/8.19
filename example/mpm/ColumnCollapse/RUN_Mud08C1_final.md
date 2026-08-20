# Mud08C1_final.py 运行操作流程

本文档说明如何在 WSL Ubuntu 环境下运行 `Mud08C1_final.py`（泥水柱体坍塌 MPM 算例，8 核 CPU）。

---

## 1. 概述

- **脚本位置**：`example/mpm/ColumnCollapse/Mud08C1_final.py`
- **算例内容**：1×1 水域 + 泥团叠加，泥团在重力下沉降（column collapse 流固耦合）
- **网格**：`h=0.005`，201×201 节点；**粒子**：水 160000 + 泥团 72
- **时间**：`SimulationTime=2.0 s`，`Timestep=1e-5`（共 20 万步）
- **并行**：CPU 后端，`cpu_max_num_threads=8`（8 核，已在脚本内写死）
- **输出目录**：仓库根目录下的 `mud_dumping_08C1/`（粒子 / 网格 / vtk）

---

## 2. 前置条件

### 2.1 运行环境

需要 WSL Ubuntu + conda 环境（taichi 1.6.0、numpy 1.24.4、scipy、psutil）。

本项目已有现成环境：

```bash
~/miniconda3/envs/geotaichi_mud08c1/bin/python   # 推荐（与算例同名）
~/miniconda3/envs/geotaichi/bin/python           # 亦可
```

验证环境：

```bash
~/miniconda3/envs/geotaichi_mud08c1/bin/python -c \
  'import taichi,numpy,scipy,psutil; print(taichi.__version__)'
```

### 2.2 关键前提：`geotaichi` 是本地包（未 pip 安装）

脚本开头 `from geotaichi import *`，且 `geotaichi/__init__.py` 内部执行
`from src import DEM, MPM, DEMPM`。`geotaichi` 和 `src` 都位于**仓库根目录**
`/home/dministrator/work/8.18/GeoTaichi/` 下，并未安装到 site-packages。

因此运行时必须让 Python 能找到仓库根目录，即 **`PYTHONPATH` 指向仓库根目录**。

此外脚本使用相对路径 `SavePath='mud_dumping_08C1'` 和
`glob('mud_dumping_08C1/particles/MPMParticle*')`，因此**工作目录必须为仓库根目录**，
输出才会落到既有位置。

---

## 3. 运行步骤

### 3.1（可选）备份旧输出

重跑会覆盖同名帧文件，为避免新旧结果混写，建议先备份：

```bash
cd /home/dministrator/work/8.18/GeoTaichi
mv mud_dumping_08C1 mud_dumping_08C1_old_$(date +%H%M%S)
```

### 3.2 启动仿真（8 核）

```bash
cd /home/dministrator/work/8.18/GeoTaichi
PYTHONPATH=/home/dministrator/work/8.18/GeoTaichi \
  ~/miniconda3/envs/geotaichi_mud08c1/bin/python \
  example/mpm/ColumnCollapse/Mud08C1_final.py
```

- 若需**后台运行**，末尾追加 `> run_mud08c1.log 2>&1 &`（或用 `nohup ... &`）。
- 运行时长约 **30~40 分钟**（20 万步 CPU 求解）。

### 3.3 监控运行状态

另开一个终端：

```bash
# 1) 进程是否存活
pgrep -af Mud08C1_final

# 2) 已保存帧数（每帧约 27 MB，全部完成应为 41 帧）
ls /home/dministrator/work/8.18/GeoTaichi/mud_dumping_08C1/particles/ | wc -l

# 3) 运行日志（stdout 由 make_print_to_file() 同时写入 day<日期>.log）
tail -f /home/dministrator/work/8.18/GeoTaichi/day$(date +%Y_%m_%d).log
```

> 说明：stdout 因 Python 缓冲，日志文件内容可能延迟刷新，最可靠的进度指标是
> `particles/` 目录下 `MPMParticle*.npz` 的帧数（每 0.05 s 存一帧）。

---

## 4. 结果解读

运行结束后，脚本会自动做后处理并打印：

```
Frames:41
t=0.000 ok=True mud_y=0.9889 surf=0.9989 mud_n=72
t=0.400 ok=True mud_y=0.9478 surf=1.0000 mud_n=72
...
t=2.000 ok=True mud_y=0.4632 surf=1.0000 mud_n=72
w_s=0.2628 m/s
```

| 字段 | 含义 | 成功判据 |
|------|------|----------|
| `Frames` | 帧总数 | 应为 41（= 2.0s / 0.05s + 初始帧） |
| `ok` | 是否无 NaN | 应恒为 `True` |
| `mud_y` | 泥团平均 y 坐标 | 从 ~0.99 单调下降（沉降） |
| `surf` | 水面最高点 | 应保持 ≈1.0 |
| `mud_n` | 泥团粒子数 | 应恒为 72（无丢失） |
| `w_s` | 泥团沉降速度 (m/s) | 正值，量级 ~0.1–0.3 |

### 输出文件

```
mud_dumping_08C1/
├── particles/   # MPMParticle000000.npz ~ MPMParticle000040.npz（粒子位置/速度/材料ID）
├── grids/       # 网格数据
└── vtks/        # VTK 可视化文件（可用 ParaView 打开）
```

用 NumPy 读取单帧（参考脚本后处理写法）：

```python
import numpy as np
d = np.load('mud_dumping_08C1/particles/MPMParticle000040.npz', allow_pickle=True)
print(d.files)                 # 字段名
print(d['t_current'])          # 时间
print(d['position'])           # 粒子位置
print(d['materialID'])         # 材料ID（1=水, 2=泥）
```

---

## 5. 常见问题

| 现象 | 原因 / 解决 |
|------|-------------|
| `ModuleNotFoundError: No module named 'geotaichi'` | 未设置 `PYTHONPATH`，或未在仓库根目录下运行 |
| `ModuleNotFoundError: No module named 'src'` | 同上，`geotaichi` 依赖仓库根目录下的 `src` 包 |
| 输出落在错误的目录 | 相对路径 `SavePath` 取决于 CWD，请 `cd` 到仓库根目录再运行 |
| 帧数不为 41 或混入旧帧 | 未备份/清空旧 `mud_dumping_08C1`，按 3.1 重跑 |
| 想改核数 | 编辑脚本第 5 行 `init(..., cpu_max_num_threads=8)`，改数字即可 |
| 想用 GPU | 将 `arch='cpu'` 改为 `arch='gpu'`（需 GPU 环境 + pynvml） |

---

## 6. 一键运行脚本（可选）

可保存为 `run_mud08c1.sh` 复用：

```bash
#!/usr/bin/env bash
set -e
ROOT=/home/dministrator/work/8.18/GeoTaichi
cd "$ROOT"
# 备份旧输出
[ -d mud_dumping_08C1 ] && mv mud_dumping_08C1 "mud_dumping_08C1_old_$(date +%H%M%S)"
# 8 核运行
PYTHONPATH="$ROOT" \
  ~/miniconda3/envs/geotaichi_mud08c1/bin/python \
  example/mpm/ColumnCollapse/Mud08C1_final.py
```

执行：

```bash
chmod +x run_mud08c1.sh && ./run_mud08c1.sh
```
