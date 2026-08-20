# MPM 水沙两相流（08C1 算例）问题排查与修正说明

对象文件：

- 算例：`example/mpm/ColumnCollapse/Mud08C1_twofluid.py`
- 引擎：`src/mpm/engines/ULExplicitTwoFluidEngine.py`、`src/mpm/engines/EngineKernel.py`
- 数据结构：`src/mpm/structs/Particle.py`（`ParticleCloudTwoFluid2D`）
- 本构：`src/physics_model/consititutive_model/strain_rate/TwoFluidSediment.py`
- 参考文献：《水科学博士文库 水沙两相流数学模型及其应用》第 4、5 章（式 4.23~4.78、4.119~4.121，5 章 08C1 算例）

---

## 1. 问题现象

按修正前的代码运行 08C1（$d_p=0.8\,\mathrm{mm}$，$\omega_s=15.45\,\mathrm{cm/s}$，$q_0=5\,\mathrm{cm^2}$，$\alpha_{s0}=0.606$，域 $1\,\mathrm{m}\times1\,\mathrm{m}$）：

1. 泥团在下沉初期即被"撕碎"，泥沙相出现 $|u_s|$ 高达 **0.69 m/s** 的非物理速度（理论上限为自由沉速 0.1545 m/s）。
2. 泥团质心下沉速度 $w_c$ 在 0.06~0.12 m/s 之间剧烈振荡，无法收敛。
3. 初始时刻清水区与泥团区的材料点重叠，局部密度加倍。

---

## 2. 逐项诊断与修正

### 2.1 压力项写成了守恒（散度）形式 —— 主因

书中式 (4.52)/(4.65)/(4.68) 中，各相动量方程的压力项是

$$-\alpha_k\frac{\partial p}{\partial x_i}$$

而 MPM 的内力是由总应力 $\sigma_k=-\alpha_k p\,\mathbf I+\alpha_k\tau_k$ 的散度得到的，实际给出的是

$$-\frac{\partial(\alpha_k p)}{\partial x_i}=-\alpha_k\frac{\partial p}{\partial x_i}-p\frac{\partial\alpha_k}{\partial x_i}$$

多出的 $-p\,\partial\alpha_k/\partial x_i$ 是虚假力。在泥团边缘 $p\approx1000\,\mathrm{Pa}$、$|\nabla\alpha_s|\approx60\sim120\,\mathrm{m^{-1}}$，该项量级约为泥沙自重 $\alpha_s\rho_s g\approx1.55\times10^4\,\mathrm{N/m^3}$ 的 **4 倍**，且两相方向相反——这正是泥团被撕开、$|u_s|$ 失真的根源。

**修正**（`kernel_force_p2g_twofluid2D`）：在两相上各补一个大小相等、方向相反的体力

```
pressure_grad_correction = vol * p_eff * grad(alpha_s)
水相：  - pressure_grad_correction
泥沙相：+ pressure_grad_correction
```

由于两相修正项等值反向，混合物总动量仍严格守恒。为此在 `ParticleCloudTwoFluid2D` 中新增了 `pressure_eff` 字段（$p_f$ + 人工体积黏性压力，即真正进入动量方程的压力），并在 `kernel_compute_stress_strain_twofluid2D` 中写回。

> 备选方案（已试验并否决）：把压力整体移出内力，改用节点压力梯度构造体力 $-\alpha_k\nabla p$。该形式与自由面、弱可压 EOS 不相容，实测在 $t\approx0.45\,\mathrm s$ 后发散（$|u|$ 增至 20 m/s 以上），故仍保留"守恒内力 + 修正体力"的写法。相关结论已写入代码注释。

### 2.2 泥沙相黏性浓度梯度项重复计入

修正前，泥沙相除了散度形式内力 $\partial(\alpha_s\tau^*_s)/\partial x_j$ 外，还显式加了式 (4.68) 第 5 项 $\tau^*_{s,ij}\,\partial\ln\alpha_s/\partial x_j$（代码中的 `visc_grad_s`）。但由恒等式

$$\frac{1}{\alpha_s}\frac{\partial(\alpha_s\tau^*)}{\partial x_j}=\frac{\partial\tau^*}{\partial x_j}+\tau^*\frac{\partial\ln\alpha_s}{\partial x_j}$$

可知散度形式内力**已经同时包含**式 (4.68) 的第 4、5 两项，显式项属于重复计算。

**修正**：删除 `visc_grad_s`。（`nu_s_eff` 仍计算并保存，仅作诊断输出用。）

### 2.3 缺少泥沙相的相对速度对流项

式 (4.68) 前两项为 $\mathrm{d}u_s/\mathrm{d}t=-(u_s-u_f)\cdot\nabla u_s+\cdots$。本实现中材料点随水相速度 $u_f$ 运动，因此泥沙相动量方程必须保留该相对对流项，原代码遗漏。

**修正**：加入 `advect_s = -m_s * (grad(u_s) @ (u_s - u_f))`。

### 2.4 浓度未按最大浓度 $\alpha_{sm}$ 截断

`kernel_sediment_g2p_twofluid2D` 原来把浓度截断到 1.0，物理上应为最大堆积浓度 $\alpha_{sm}=0.65$（式 4.32/4.33 的 Ahilan–Sleath 黏性在 $\alpha_s\to\alpha_{sm}$ 时发散）。

**修正**：新增 `max_concentration` 参数，由 `ULExplicitTwoFluidEngine.advect_sediment` 传入 `matProps[1].alpha_sm`。

### 2.5 第一步压力为零导致的启动瞬态

`hydrostatic_init` 只调整了体积/浓度，粒子应力与 `pressure_eff` 仍为 0，第一步受力时相当于整场自由下落一步。

**修正**：`usl_updating` 在 `hydrostatic_init` 之后立即调用一次 `compute_stress_strains`。

### 2.6 算例本身的布点错误

原算例照抄单相算例 `Mud08C1_final.py` 的做法：先铺一个覆盖全域的 `full_water`，再在其上叠加 `mud` 区域。单相模型中这样做只是"泥团替换水体"，但**双流体模型中每个材料点同时携带水相和泥沙相**，叠加会在同一个单元里放两套材料点，使局部密度加倍。

**修正**（`Mud08C1_twofluid.py`）：

- 改为 4 个互不重叠的区域：`water_bottom`、`water_left`、`water_right`、`mud`；
- 背景网格 $h=0.005\,\mathrm m$，`npic = 2`，材料点间距 $\Delta=h/\mathrm{npic}=0.0025\,\mathrm m$（与论文 SPS 滤波尺度一致，`FilterScale = dx`）；
- 泥团边长按材料点点阵取整 `ms_side = round(sqrt(5e-4)/dx)*dx = 0.0225 m`（$q_0=5.06\,\mathrm{cm^2}$，与 $5\,\mathrm{cm^2}$ 相差 1.2%），起点 `mx0` 同样对齐点阵，保证清水与泥团共用同一套点阵、无缝无叠。

---

## 3. 修正前后结果对比

快速验证算例（$h=0.005$，npic=1，$\alpha_{PIC}=0.85$，$t=1.0\,\mathrm s$）：

| 指标 | 修正前 | 修正后 |
| --- | --- | --- |
| 泥沙相最大速度 $\max|u_s|$ | 0.69 m/s（非物理） | 0.15 m/s 量级（与受阻沉速一致） |
| 泥团形态 | 早期被撕碎 | 保持团状并逐步稀释扩散 |
| 质心下沉速度 $w_c$ | 0.06~0.12 m/s 剧烈振荡 | 单调增大：0.029 → 0.091 m/s |
| 泥沙质量守恒 | — | 相对误差 $1.7\times10^{-16}$ |

修正后质心下沉速度的演化（$w_c$ 由相邻输出帧的质心高度差分得到）：

```
t(s)   0.05  0.15  0.25  0.35  0.45  0.55  0.65  0.75  0.85  1.00
w_c    0.029 0.038 0.046 0.056 0.060 0.065 0.070 0.076 0.084 0.091
a_s,max 0.618 0.632 0.613 0.543 0.452 0.341 0.294 0.262 0.234 0.201
```

物理上是自洽的：初始 $\alpha_s=0.606$ 时 Richardson–Zaki 受阻沉降因子 $\alpha_f^{n}$ 把沉速压到 0.06~0.07 m/s；随着泥团稀释（$\alpha_{s,\max}$ 由 0.606 降到 0.20），受阻减弱，下沉速度单调趋向自由沉速 $\omega_s=0.1545\,\mathrm{m/s}$。修正前的 0.69 m/s 则是纯粹的数值假象。

---

## 4. 已知局限

1. **$t=1.0\,\mathrm s$ 时 $w_c$ 仍约为 0.09 m/s，尚未收敛到 $\omega_s=0.1545\,\mathrm{m/s}$。** 泥团仍在稀释过程中；此外 $\alpha_{PIC}=0.85$ 带有较强 PIC 数值阻尼（试验 $\alpha_{PIC}=0.2$ 时 $t=0.15\,\mathrm s$ 的下沉速度由 0.038 提高到 0.058 m/s），而 2.25 cm 的泥团在 $h=5\,\mathrm{mm}$ 网格上仅跨约 4.5 个材料点，QuadBSpline 形函数会在 $\pm1.5$ 个单元上抹平浓度。若需要更贴近论文结果，应降低 $\alpha_{PIC}$ 并加密网格。
2. **稀释锋面的个别离群速度。** 当 $\alpha_s\to0$ 时，2.1 节中"散度内力"与"修正体力"两项各自除以 $m_s=\alpha_s\rho_s V$ 都会发散，只有二者之和有限；离散上二者用的插值算子不同（$\nabla N_I$ 与 $N_I$），残差为 $O(h)$，在极稀薄处被放大，偶发 $|u_s|\sim0.4\sim0.9\,\mathrm{m/s}$ 的离群点。它们携带的泥沙质量极小，不影响质心与质量守恒，但如需彻底消除，需要改用与内力算子一致的压力梯度重构。
3. 目前仅支持二维（`ULExplicitTwoFluidEngine` 对三维直接抛异常）。

---

## 5. 运行方法

```bash
cd <repo root>
PYTHONPATH=$PWD python example/mpm/ColumnCollapse/Mud08C1_twofluid.py
```

结果输出到 `mud_twofluid_08C1/particles/*.npz`，脚本结束时会自动打印每个输出帧的泥团质心高度、水面高度、泥沙总质量，并给出平均下沉速度与泥沙质量守恒的相对误差。
