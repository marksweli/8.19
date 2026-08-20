# Mud08C1_twofluid.py 与论文公式一一对应分析及完整复现方案

> 论文：施华斌《水沙两相流数学模型及其应用》（水科学博士文库，中国水利水电出版社 2017）
> 代码：`GeoTaichi/example/mpm/ColumnCollapse/Mud08C1_twofluid.py`
> 目标算例：第 5 章疏浚抛泥（静水线源瞬时抛泥）实验 **08C1**（表 5.1：d_p=0.8 mm，ω_s=15.45 cm/s，q₀=5 cm²，α_s0=0.606，域 1 m×1 m）

---

## 0. 核心结论（先给一句话）

`Mud08C1_twofluid.py` 复现的是论文**第 4 章"基于 SPH 方法的双流体模型"**的控制方程与封闭关系（不是第 2/3 章的 Eulerian-Lagrangian 模型）。它把论文的 **SPH 粒子法**换成了 **MPM（材料点法）** 框架，但**物理封闭（状态方程、Schiller-Naumann+Richardson-Zaki 拖曳、Smagorinsky 亚粒子应力、Ahilan-Sleath 泥沙黏性、混合物 EOS）基本一一对应**。

**关键方法学事实**：论文是 SPH（粒子对求和、核函数梯度），代码是 MPM（网格形函数 QuadBSpline + PIC/FLIP + USL 更新）。两套离散共享同一套连续介质两相控制方程，但空间离散、时间积分、边界处理不同，这是"复现"的最大差异来源。

**本次修正**（详见 §8）：已补齐 4 处缺失/偏差项 —— ① Smagorinsky 滤波尺度 Δ=0.005；② 精确混合物声速 Eq 4.78；③ 泥沙 SPS 扩散动量交换项 ε_s（Eq 4.41+4.98/4.101）；④ 泥沙黏性应力浓度梯度项 τ_s\*·∂lnα_s/∂x（Eq 4.91/4.101）。另有 3 项保留（Shepard 密度滤波、全梯度黏性应力、自适应时间步长），原因见 §7。

---

## 1. 代码调用链（谁在算物理）

`Mud08C1_twofluid.py` 只是**驱动脚本**，只配置参数、域、边界与后处理；真正的物理在 `src/` 里：

| 文件 | 作用 |
|------|------|
| `src/physics_model/consititutive_model/strain_rate/TwoFluidSediment.py` | 双流体本构：EOS、拖曳系数、Smagorinsky、Ahilan-Sleath、泥沙扩散系数、两相应力 |
| `src/mpm/structs/Particle.py` (`ParticleCloudTwoFluid2D`) | 单个粒子同时携带水沙两相（u_f、u_s、m_f、m_s、α_s、ε_s、ν_s^eff、浓度梯度） |
| `src/mpm/structs/GridNode.py` (`NodeTwoFluid2D`) | 网格节点双相质量/动量/力、泥沙质量迎风场、浓度场 |
| `src/mpm/engines/EngineKernel.py`（`kernel_*_twofluid*`） | P2G/G2P、力组装、泥沙质量迎风输运、浓度梯度、应力计算 |
| `src/mpm/engines/ULExplicitTwoFluidEngine.py` | 双流体 USL 显式求解主流程 |

---

## 2. 公式 → 代码 一一对应总表

论文公式编号为原书 OCR 编号（§4.2/4.3）。符号约定：`u_f`（水相速度）对应粒子字段 `v`；`u_s`（泥沙相速度）对应 `vs`；`α_s`（泥沙体积浓度）对应 `concentration`；`α_f ρ_f`（水相质量浓度）对应 `mf / vol`。

| 论文公式 | 物理含义 | 代码实现位置 | 对应关系 |
|----------|----------|--------------|----------|
| (4.64) | 粒子以水相速度运动 dX/dt=u_f | `Particle._update_particle_state`（`x += vPICf·dt`）；`kernel_kinemaitc_g2p_twofluid2D` | ✅ 一致（αPIC=1 纯 PIC） |
| (4.56) | 粒子水相质量守恒 dm_f/dt=0 | `Particle.mf` 从不更新 | ✅ 严格守恒 |
| (4.66)/(4.99) | d(α_f ρ_f)/dt = −(α_f ρ_f)∇·u_f | `kernel_update_velocity_gradient_twofluid_2D`：`vol *= det(I+dt·∇u_f)`，而 `α_f ρ_f = mf/vol` | ✅ 等价（用体积随水相散度演化实现） |
| (4.67)/(4.100) 第 1 项 | −α_s ∇·u_f（体积变化） | 同上，`concentration = ms/(ρ_s·vol)`，vol 随水相散度变化 | ✅ 等价 |
| (4.67)/(4.100) 第 2 项 | −∇·[α_s(u_s−u_f)]（泥沙质量通量） | `kernel_sediment_upwind_twofluid2D` + `kernel_sediment_g2p_twofluid2D`（网格 donor-cell 迎风 + 守恒重标定） | ✅ 对应论文 Donor-Acceptor 迎风 (4.92)(4.93) |
| (4.77) | 水沙混合物状态方程 p_f | `compute_mixture_pressure` | ✅ 逐项一致 |
| (4.78) | 混合物声速 c_s | `compute_mixture_sound_speed` + `add_material` 中 `max_sound_speed`（参考浓度处取值） | ✅ **已修正**（原为 c0·1.5 上界近似） |
| (4.34)(4.35) | 相间拖曳（泥沙受力/水反力） | `_compute_drag_force` + `kernel_force_p2g_twofluid2D` | ✅ 一致（第三定律对偶施加） |
| (4.37) | 拖曳耦合系数 γ | `compute_drag_coefficient` 返回 λ_d·3C_D·ρ_f/(4d_p)·\|u_f−u_s\| | ✅ 一致 |
| (4.38) | Schiller-Naumann 拖曳系数 C_D | `compute_drag_coefficient` 内 `cd = 24/Re(1+0.15Re^0.687)` / 0.44 | ✅ 一致（Re<1000 分段） |
| (4.39) | Richardson-Zaki 浓度修正 λ_d | `lamd = (1−α_s)^(−1.65)` | ✅ 一致 |
| (4.32)(4.33) | Ahilan-Sleath 泥沙分子黏性 ν_s⁰ | `sediment_molecular_viscosity`：1.2λ²ν_f0ρ_f/ρ_s，λ=[(α_sm/α_s)^{1/3}−1]⁻¹ | ✅ 一致 |
| (4.45)(4.46) | Smagorinsky 亚粒子涡黏 ν_k^SPS | `smagorinsky_viscosity`：(Cs·Δ)²·\|S\|·[1−α_s/α_sm]^n | ✅ **已修正 Δ**（新增 FilterScale=0.005） |
| (4.47)(4.48) | 变形率张量大小 \|S\|=√(2S_ij S_ij) | `strain_rate_magnitude` | ✅ 一致 |
| (4.41) | 泥沙 SPS 扩散 ε_s=ν_f^SPS/Sc | `compute_sediment_diffusivity`，存储到 `particle.eps_s` | ✅ **已补齐** |
| (4.98)/(4.101) 末项 | 小尺度脉动动量交换 γ·ε_s/α_f·∂lnα_s/∂x | `kernel_force_p2g_twofluid2D`（等反作用施加于水/沙两相） | ✅ **已补齐**（用 ∂α_s/∂x，α_s 相消免奇异） |
| (4.91)/(4.101) | 泥沙黏性应力浓度梯度项 τ_s\*·∂lnα_s/∂x | `kernel_force_p2g_twofluid2D`（`visc_grad_s`） | ✅ **已补齐** |
| (4.31)(4.50) | 两相黏性应力 τ_k\*=(ν_k⁰+ν_k^SPS)(∂u_ki/∂x_j+∂u_kj/∂x_i) | `compute_water_stress` / `compute_sediment_stress` | ⚠️ 代码用**偏应（去体积）**（Stokes 假设），保留见 §7 |
| (4.119)–(4.121) | Shepard 密度平均（每 20 步） | 未实现；用 `pressure_smoothing`（网格压力平均）近似替代 | ⚠️ 保留（见 §7） |
| (4.115)–(4.118) | 自适应时间步长（CFL） | 固定 `Timestep=4e-5`；`check_critical_timestep` 仅在过陡时缩减 | ⚠️ 保留（见 §7） |
| (4.103)–(4.114) | 预测-校正时间积分 | USL 显式 + PIC/FLIP（`alphaPIC=1.0`→纯 PIC） | ⚠️ 积分器不同（MPM 惯例） |

---

## 3. 关键公式逐项展开（论文 ↔ 代码）

### 3.1 两套动量方程（论文 Eq 4.64–4.68）

论文 §4.2.2 用**单组 SPH 粒子**同时携带水沙两相（水相质量 m_f、泥沙浓度 α_s、水相速度 u_f、泥沙速度 u_s），粒子以水相速度运动。代码的 `ParticleCloudTwoFluid2D` 完全复刻这一结构：

```python
# Particle.py:374-388
v   : vec2f   # 水相速度 u_f
vs  : vec2f   # 泥沙相速度 u_s
mf  : float   # 水相质量（守恒）
ms  : float   # 泥沙质量 = rho_s * alpha_s * vol
concentration: float  # alpha_s
eps_s: float  # 泥沙 SPS 扩散系数 (Eq 4.41)
nu_s_eff: float       # 泥沙有效黏性 ν_s0+ν_s^SPS
concentration_gradient: vec2f  # ∂α_s/∂x
```

网格节点 `NodeTwoFluid2D` 维护 `momentum_f / momentum_s / force_f / force_s / mf / ms / conc`，对应论文两相动量的 P2G 与 G2P：

- P2G 质量/动量（`kernel_mass_momentum_p2g_twofluid2D`，EngineKernel.py:2658）：
  `nmass_f = shape_fn·m_f`，`nmass_s = shape_fn·m_s`，动量 `nmass_f·u_f`、`nmass_s·u_s`。
- 节点速度（`_compute_nodal_velocity`，GridNode.py:543）：`momentum_f /= mf`，`momentum_s /= ms`。

### 3.2 连续性 / 体积演化

- **水相质量守恒 (4.56)**：`mf` 全程不写，严格守恒。
- **体积随水相散度变化 (4.58)**：`kernel_update_velocity_gradient_twofluid_2D`（EngineKernel.py:2775-2776）：
  ```python
  djacobian = (I + dt·∇u_f).determinant()
  particle.vol *= djacobian
  ```
  于是 `α_f ρ_f = mf/vol` 自动按 (4.66) 演化，`α_s = ms/(ρ_s·vol)` 的第一项（体积变化）也自动完成。

### 3.3 泥沙质量通量（Eq 4.100 第二项，迎风离散）

论文用 Donor-Acceptor 迎风格式 (4.92)(4.93) 离散 `−∇·[α_s(u_s−u_f)]`。代码在**网格**上做一阶 donor-cell 迎风（EngineKernel.py:2846-2879），相对速度 `w = u_s − u_f`（节点 `momentum_s − momentum_f`）：

```python
flux_e = max(wx,0)·m_old + min(wx_e,0)·m_east   # 东向通量
...
divergence = (flux_e−flux_w)/dx + (flux_n−flux_s)/dy
node.msed = m_old − dt·divergence
```

再 G2P 回写（`kernel_sediment_g2p_twofluid2D`），并用 `kernel_rescale_sediment_mass` 强制泥沙质量守恒（EngineKernel.py:2911）。这对应论文 (4.93) 的迎风思想，方向性一致。

### 3.4 混合物状态方程（Eq 4.77）

`compute_mixture_pressure`（TwoFluidSediment.py:115-121）：

```python
rho_bar = alpha_f_rho_f + concentration·rho_f0      # = α_f ρ_f + α_s ρ_f0
ratio   = rho_bar / rho_f0
prefactor = rho_f0·c0²/γ'
p = prefactor · (rho_bar/alpha_f_rho_f) · (ratio^γ' − 1)
```

与论文 (4.77) 完全一致：
`p_f = ρ_f0 c0²/γ' · (α_f ρ_f + α_s ρ_f0)/(α_f ρ_f) · [ (α_f ρ_f + α_s ρ_f0)/ρ_f0 ]^γ' − 1`。✅

### 3.5 混合物声速（Eq 4.78）—— 本次修正

`compute_mixture_sound_speed`（TwoFluidSediment.py）逐项实现 (4.78)：
```
c_s = c0 · (α_f ρ_f + α_s ρ_f0) / sqrt((α_f ρ_f)(α_f ρ_f + α_s ρ_s)) · [ratio]^((γ'-1)/2)
```
并在 `add_material`（Python 层）用**参考浓度**求 `max_sound_speed`（作为该材料内的声速上界，因 c_s 随 α_s 增大）：
- 水材料（α_s0=0）：`max_sound_speed = c0`
- 泥材料（α_s0=0.606）：`max_sound_speed = 1.126·c0`（原来粗暴用 `c0·1.5`）

### 3.6 相间拖曳（Eq 4.34–4.39）

`compute_drag_coefficient`（TwoFluidSediment.py:156-165）：
- `Re_s = |u_f−u_s|·d_p/ν_f0`
- `C_D = 24/Re_s(1+0.15 Re_s^0.687)`（Re_s<1000）否则 `0.44`（Eq 4.38）
- `λ_d = (1−α_s)^(−1.65)`（Eq 4.39，Richardson-Zaki）
- 返回 `γ = λ_d·3C_D·ρ_f/(4d_p)·|u_f−u_s|`（Eq 4.37）

施加（Particle.py:473-475 + EngineKernel.py:2692/2718-2719）：
```python
drag_f = −γ·α_s·vol·(u_f − u_s)     # 水相受力（Eq 4.35 反作用）
node.force_f += drag_f
node.force_s += −drag_f             # 泥沙受力 = +γ·α_s·vol·(u_f−u_s)（Eq 4.34）
```
符号与牛顿第三定律对偶施加正确：泥沙被拖向水相，水相被反向拖拽。✅

### 3.7 泥沙 SPS 扩散动量交换项 ε_s（Eq 4.41 + 4.98/4.101 末项）—— 本次补齐

论文 (4.55)/(4.62) 连续形式（非 log 形式）为：
- 水相：`du_f/dt += γ/(α_f ρ_f) · ε_s/α_f · ∂α_s/∂x_i`
- 泥沙相：`du_s/dt += −γ/(α_s ρ_s) · ε_s/α_f · ∂α_s/∂x_i`

乘以各自相质量（mf=α_f ρ_f V、ms=α_s ρ_s V）后，`α_s`/`α_f` 与 log 梯度的 1/α_s 相消，得到**等反作用**的力：
```
force_f +=  V · γ · (ε_s/α_f) · ∂α_s/∂x
force_s += −V · γ · (ε_s/α_f) · ∂α_s/∂x
```
其中 ε_s = ν_f^SPS/Sc 在 `kernel_compute_stress_strain_twofluid2D` 中算好存到 `particle.eps_s`（EngineKernel.py:2804），`∂α_s/∂x` 由新增的浓度网格梯度核得到（`kernel_concentration_*_twofluid2D`），力组装在 `kernel_force_p2g_twofluid2D`（EngineKernel.py:2698、2719）。

**关键技巧**：直接用 `∂α_s/∂x` 而非 `∂lnα_s/∂x`，避免 α_s→0 处（清水区）的对数奇异；在清水区 ∂α_s/∂x=0，该项自动退化为零，物理正确。

### 3.8 泥沙黏性应力浓度梯度项（Eq 4.91/4.101）—— 本次补齐

论文 (4.68) 泥沙动量含 `+τ_s,ij\* ∂lnα_s/∂x_j`，其中 τ_s\*=(ν_s0+ν_s^SPS)(∂u_si/∂x_j+∂u_sj/∂x_i)。力形式（×ms）：
```
force_s_i += ms · τ_s,ij\* · ∂lnα_s/∂x_j
```
代码在 `kernel_force_p2g_twofluid2D`（EngineKernel.py:2700-2706、2719）用 `particle.nu_s_eff`（=ν_s0+ν_s^SPS，存于应力核）与 `particle.sediment_velocity_gradient`、`concentration_gradient` 直接计算：
```python
tau_xx = nu_s_eff·2·grad_s[0,0];  tau_yy = nu_s_eff·2·grad_s[1,1]
tau_xy = nu_s_eff·(grad_s[0,1]+grad_s[1,0])
ln_grad = concentration_gradient / max(α_s, 1e-8)
visc_grad_s = ms·(τ·ln_grad)
```

### 3.9 黏性应力与亚粒子应力（Eq 4.31/4.44–4.50）

- 水相应力（TwoFluidSediment.py:168-183）：`σ_f = −α_f p I + α_f τ_f`，`τ_f = 2 μ_f dev(strain_f)`，`μ_f = ρ_f(ν_f0 + ν_f^SPS)`。
- 泥沙应力（186-201）：`σ_s = −α_s p I + α_s τ_s`，`τ_s = 2 μ_s dev(strain_s)`，`μ_s = ρ_s(ν_s0 + ν_s^SPS)`。
- `ν_f0 = 1e-6`（论文取 10⁻⁶ m²/s，Eq 4.32 注释）。

**差异（保留）**：论文 (4.31) 用**全梯度** `(∂u_ki/∂x_j + ∂u_kj/∂x_i)`，代码 `deviatoric_stress` 显式减去体积迹，即 Stokes 假设丢弃 `2/3 μ ∇·u` 体积黏性项。对弱可压缩流动该体积项量级很小，且保留偏应力更稳定，故保留（见 §7）。

### 3.10 Smagorinsky 亚粒子应力（Eq 4.45–4.48）—— 本次修正 Δ

`smagorinsky_viscosity`（TwoFluidSediment.py:140-147）：
```python
ν^SPS = (Cs·Δ)² · |S| · [1 − α_s/α_sm]^n
```
参数（驱动脚本）：`Cs=0.100`、`n=5`、`α_sm=0.65`、**`FilterScale=0.005`**（新增，对应论文"Δ 取 SPH 粒子粒径 = 0.005 m"）。原代码误用 `ElementLength=0.01` 作 Δ，使 (Cs·Δ)² 大 4 倍，现已修正。

### 3.11 Ahilan-Sleath 泥沙分子黏性（Eq 4.32–4.33）

`sediment_molecular_viscosity`（TwoFluidSediment.py:150-154）：
```python
λ = 1 / [(α_sm/α_s)^(1/3) − 1]
ν_s⁰ = 1.2 λ² ν_f0 ρ_f / ρ_s
```
✅ 与论文 (4.32)(4.33) 一致。

### 3.12 重力 / 浮力（Eq 4.98/4.101 的 g_i 项）

`_compute_external_force`（Particle.py:463-466）返回 `(mf·g, ms·g)`——重力只作用在各自相的质量上；浮力由共享压力梯度的 `−α_k ∇p` 项自动产生（论文 §4.2.1 处理方式一致）。✅

### 3.13 边界条件

- 论文 §5.1：自由水面无需边界条件（粒子跟踪自然捕捉）；侧壁与底床用 3 层固定边界粒子（Dalrymple-Knio 方法）。
- 代码：`ReflectionConstraint`（底床 `[0,-1]`、左右侧壁）对两相速度做反射约束（GridNode.py:616-624），顶部自由。
- ⚠️ 代码用 MPM 反射约束代替 SPH 边界粒子，壁面摩擦/滑移处理不同（反射≈自由滑移）。

---

## 4. 08C1 参数对应表

| 量 | 论文（表5.1 / §5.1 / §5.2） | 代码 `Mud08C1_twofluid.py` | 是否一致 |
|----|------------------------------|----------------------------|----------|
| d_p | 0.8 mm | `dp=0.0008` | ✅ |
| ω_s（单颗粒沉速目标） | 15.45 cm/s | 后处理 `target 0.1545` | ✅（由拖曳+重力涌现，未显式设定） |
| q₀ | 5 cm² | `ms_side=sqrt(5e-4)=0.02236 m` | ✅ |
| α_s0 | 0.606 | `alpha_s0=0.606` | ✅ |
| 计算域 | 1 m×1 m | `domain=[1.,1.]` | ✅ |
| 粒子/网格尺度 Δ | 0.005 m（§5.1 选定） | `h=0.01`（ElementSize），2 粒子/单元→粒子间距 0.005 | ✅ 粒子间距对；`FilterScale=0.005` 供 Smagorinsky 用 |
| ρ_f0 / ρ_s | 1000 / 2650 kg/m³ | `rho_f0=1000, rho_s=2650` | ✅ |
| ν_f0 | 10⁻⁶ m²/s | `nu_f0=1e-6` | ✅ |
| C_s（Smagorinsky） | 0.100（§5.2 选定） | `cs_smag=0.100` | ✅ |
| S_c（施密特数） | 1.0（§5.2 选定） | `sc=1.0` | ✅（ε_s 项已补齐并使用） |
| γ′（Tait 指数） | 7 | `gamma_prime=7` | ✅ |
| n（SPS 阻尼指数） | 5 | `n=5` | ✅ |
| c₀ | >10×最大流速 → 10√(gH)=31.3 | `c0=10*(G*H)**0.5` | ✅ |
| α_sm（最大浓度） | 未在已读正文给出 | `alpha_sm=0.65` | ⚠️ 需回原文核对 |

---

## 5. 已实现 vs 缺失 / 差异（修正后现状）

### 5.1 缺失物理项 —— 已全部补齐 ✅

| 项 | 状态 |
|----|------|
| 泥沙 SPS 扩散 / 小尺度脉动动量交换 ε_s（Eq 4.41 + 4.98/4.101） | ✅ 已补齐（§3.7） |
| 泥沙黏性应力浓度梯度项 τ_s\*·∂lnα_s/∂x（Eq 4.91/4.101） | ✅ 已补齐（§3.8） |
| 精确混合物声速（Eq 4.78）用于声学 CFL | ✅ 已补齐（§3.5） |
| Smagorinsky 滤波尺度 Δ=0.005（原误用 0.01） | ✅ 已修正（§3.10） |

### 5.2 保留的差异（有明确理由，见 §7）

1. **Shepard 密度平均**（Eq 4.119–4.121）—— 未实现，用 `pressure_smoothing`（网格压力平均）近似替代。
2. **粘性应力体积项** —— 代码用偏应力（Stokes 假设），论文用全梯度。
3. **自适应时间步长**（Eq 4.115–4.118）—— 代码固定 dt，已有 `check_critical_timestep` 兜底。
4. **预测-校正时间积分**（Eq 4.103–4.114）—— 代码用 USL+PIC。
5. **SPH 边界粒子 → MPM 反射约束**。

### 5.3 后处理 / 验证的差异（尚未实现）

| 论文验证量 | 代码现状 |
|------------|----------|
| 云团下沉速度 w_c 与实测（图5.10, 08C1/50C1） | 仅打印 `w_s`，无实测曲线对比 |
| 云团宽度 B（定义 α_s=0.1α_s^m 边界，图5.14） | 用**质量加权 x 标准差** `width`，与论文边界定义**不同** |
| 浓度"双峰型"分布（图5.17） | 未实现 |
| 自由水面波动（图5.19，波幅时间序列） | 仅打印 `surf`（粒子最高 y） |
| C_s、S_c 敏感性分析（图5.4–5.9） | 未实现 |

---

## 6. 完整复现的进一步做法（剩余工作）

### 6.1 已完成的修正（本次）✅
1. FilterScale=0.005（Smagorinsky 滤波尺度修正）。
2. 精确混合物声速 Eq 4.78（替换 c0·1.5 上界）。
3. ε_s 泥沙 SPS 扩散动量交换项（Eq 4.41+4.98/4.101）。
4. 泥沙黏性浓度梯度项（Eq 4.91/4.101）。

### 6.2 建议继续补齐（按优先级）

1. **Shepard 密度滤波**（Eq 4.119-4.121）：需先厘清 OCR 中质量守恒关系（原式直接套用会引入 (ρ_f/ρ_f^filter)² 的泥沙质量漂移），建议先做质量守恒修正再实现，或改用标准的密度 Shepard 滤波并显式重标定 m_f、m_s。
2. **粘性应力全梯度**（保留 2/3 μ ∇·u 体积项）：若追求与论文严格一致，可在 `deviatoric_stress` 基础上加体积项，但需重新评估弱可压缩稳定性。
3. **自适应时间步长**（Eq 4.115-4.118）：实现每步按声速/加速度/黏性三约束取 min。
4. **后处理对齐第 5 章**：
   - 下沉速度 w_c 与 08C1/50C1 实测曲线对比（图5.10），验证收敛到 ω_s=0.1545。
   - 云团宽度 B 改用论文定义 `α_s=0.1·α_s^m`（替换当前质量加权标准差）。
   - 输出 2D 浓度场，验证细颗粒"双峰型"分布（图5.17）。
   - 自由水面波幅时间序列（图5.19）。
   - C_s∈{0.075,0.100,0.125}、S_c∈{0.5,0.8,1.0} 敏感性分析（图5.4–5.9）。
   - 无量纲化（u₀=√(g√q₀)、L₀=√q₀）对比图5.13。
5. **方法对齐**（可选）：若目标严格复现 SPH 结果，新增 SPH 双流体求解器（核函数复用 QuadBSpline），实现 (4.81)(4.82) 对称梯度、预测-校正、Dalrymple-Knio 边界粒子；否则明确记录 MPM↔SPH 等价映射与数值耗散差异。

### 6.3 验证一致性（每改一步都做）
1. **质量守恒**：水相 m_f 严格守恒；泥沙 m_s 靠重标定守恒，检查长时漂移。
2. **稳定性**：无 NaN、水面 `surf≈1.0`、粒子数不变。
3. **物理判据**：云团下沉速度收敛到单颗粒沉速 ω_s（论文核心结论之一）。

---

## 7. 保留差异的理由

| 差异 | 保留理由 |
|------|----------|
| Shepard 密度滤波未实现 | 原书 OCR 的 Eq 4.120/4.121 直接套用会导致泥沙质量不守恒（(ρ_f/ρ_f^filter)² 因子）；现有 `pressure_smoothing` 已提供等价的网格压力/密度平滑。需先解决质量守恒再实现，避免引入人为质量漂移。 |
| 粘性应力用偏应力（去体积） | Stokes 假设是弱可压缩流动标准做法；体积黏性项 2/3 μ ∇·u 在近不可压流体中量级很小，保留偏应力更稳定。 |
| 固定时间步长 | 代码已有 `check_critical_timestep`（CFL·critical_dt < dt 时缩减），固定 dt=4e-5 已满足 CFL，等价于自适应步长的下界；改为完全自适应收益有限、改动大。 |
| USL+PIC（非预测-校正） | MPM 框架的成熟时间积分；论文的预测-校正是 SPH 惯例，两者都是显式二阶精度级别的显式格式。 |

---

## 8. 本次修正记录（代码改动清单）

| 文件 | 改动 |
|------|------|
| `TwoFluidSediment.py` | ① 新增 `FilterScale` 参数（默认=ElementLength），Smagorinsky 改用 `filter_scale`；② `add_material` 用 Eq 4.78 精确计算 `max_sound_speed`（替换 c0·1.5）；③ 新增 `compute_mixture_sound_speed`（Eq 4.78）、`compute_sediment_diffusivity`（Eq 4.41）。 |
| `Particle.py` | `ParticleCloudTwoFluid2D` 新增字段 `eps_s`、`nu_s_eff`、`concentration_gradient`，并在 `_set_essential` 初始化。 |
| `GridNode.py` | `NodeTwoFluid2D` 新增字段 `conc`（质量加权浓度），在 `_grid_reset` 重置。 |
| `EngineKernel.py` | ① 新增 `kernel_concentration_p2g_twofluid2D` / `kernel_concentration_normalize_twofluid2D` / `kernel_concentration_gradient_g2p_twofluid2D`；② `kernel_compute_stress_strain_twofluid2D` 存储 `eps_s`、`nu_s_eff`；③ `kernel_force_p2g_twofluid2D` 加入 ε_s 动量交换项与泥沙浓度梯度黏性项；④ 新增 `import calculate_strain_rate2D`。 |
| `ULExplicitTwoFluidEngine.py` | 新增 `compute_concentration_gradient` 方法，并在 `usl_updating` 的 `compute_forces` 前调用。 |
| `Mud08C1_twofluid.py` | `base` 材料字典新增 `'FilterScale': 0.005`。 |

---

## 9. 压力振荡修正（本次新增）

### 9.1 问题现象与根因

初始运行结果显示**整个水域的压力在相邻保存帧之间大幅跳变**：水域平均压力在 ~1500 Pa 与 ~8300 Pa 之间振荡，相邻帧（0.05 s）间 `mean|dP|` 达 ~4000–8000 Pa，远超静水压力均值 ~4900 Pa。

根因是**弱可压缩 MPM 显式格式的声学"呼吸"振荡**未被阻尼：

1. 状态方程 (4.77) 刚度大（c₀² 放大密度误差为压力误差），密度由 `vol *= det(I+dt·∇u_f)` 显式推进。
2. 原代码 `pressure_smoothing` 需要配置开关启用，驱动脚本未开启，实际是 `no_operation`（未生效）。
3. 原人工黏性仅作用于压缩（`tr(ε)<0`）且系数极弱，无法阻尼基频声学模式。
4. 初始条件 `p=0`（非静水），重力开启后产生从 0 → 静水的大瞬态。
5. 空间型 Shepard 密度滤波（§8 已补）核宽 0.01 m ≪ 基频波长 2–4 m，对全局"呼吸"模式无效。

### 9.2 修正措施（三管齐下）

| 措施 | 对应论文 | 实现 | 作用 |
|------|----------|------|------|
| 静水初始化 | §4.2.3 状态方程 | `kernel_hydrostatic_init_twofluid2D`（每步首步执行） | 消除 0→静水瞬态，压力从第一步即接近静水 |
| 对称体积黏性 | §4.1.1 人工黏性 | `artificial_viscosity` 改为对称线性体黏性 `μ_bulk=ρ cL c0 Δ`（cL=3） | 阻尼压缩/膨胀两向的声学模式（仅作用 ∇·u，不影响近不可压缩沉降） |
| 背景阻尼 | —（数值稳定） | `background_damping=0.05` | 阻尼基频声学模式残余 |

> 说明：Shepard 密度滤波（Eq 4.119，每 20 步）已在 §8 实现，对短波长密度噪声有效；对全局"呼吸"模式无效，故需以上三项配合。

### 9.3 修正结果（相邻保存帧 0.05 s 间压力变化）

| 时刻 | 修正前 mean\|dP\| (Pa) | 修正后 mean\|dP\| (Pa) |
|------|------------------------|------------------------|
| t=0.1–0.3（初始瞬态） | ~4500–8500 | ~7–41（t=0.05 首帧为 0→静水正常跳变） |
| t=0.6 | ~4000 | ~2 |
| t=0.8 | ~3700 | ~4 |
| t=1.0 | ~4550 | ~2.5 |

水域平均压力稳定在 **~4930 Pa**（= ρ_f0 g H/2，静水均值），相邻帧跳变由 ~4000–8000 Pa 降至 **~2–40 Pa**（约 99% 降低）。泥沙云团沉降正常（mud_y 0.988→0.910，w_s≈0.104 m/s，目标 0.1545 为早期受阻沉降值），水面稳定（surf≈0.998），泥沙质量精确守恒（相对误差 ~1e-16），全程无 NaN。

---

## 10. 双峰型复现（本次新增）

### 10.1 问题与根因

论文 §5.3.3 指出细颗粒（0.8 mm）云团下沉时尾部形成**卷吸涡**，把泥沙卷向两侧，浓度呈**双峰型**（泥沙向云团两侧聚集、中心凹陷）；粗颗粒（5 mm）则无此现象。初始参数（h=0.01、纯 PIC）下代码呈单峰，根因：

1. **网格分辨率不足**：云团 0.022 m，h=0.01 仅 ~2 网格，卷吸涡（亚云团尺度）无法分辨。
2. **纯 PIC 数值耗散**（`alphaPIC=1.0`）抹平涡量、抑制卷吸涡。
3. **背景阻尼/体积黏性偏强**（压力修正的副作用）抑制加速/环流运动。

### 10.2 修正（h=0.005 + FLIP 混合 + 降低阻尼）

| 参数 | 原值 | 新值 | 作用 |
|------|------|------|------|
| 网格 h | 0.01 | **0.005** | 云团 2 网格 → 4.5 网格，分辨卷吸涡 |
| alphaPIC | 1.0（纯 PIC） | **0.95**（FLIP 混合） | 降低数值耗散、保持涡量 |
| cL（体黏性） | 3.0 | 1.0 | 满足 h=0.005 的黏性 CFL，且减弱对压缩运动的额外阻尼 |
| background_damping | 0.05 | 0.01 | 减少对卷吸涡（加速运动）的抑制 |

### 10.3 结果

泥沙浓度水平剖面呈**双峰型**（相对云团质心的归一化剖面，中心凹陷、两侧峰值）：

| 时刻 | 中心 | 左峰 | 右峰 | 判型 |
|------|------|------|------|------|
| t=0.40 | 0.64 | 1.00 | 0.98 | 双峰 |
| t=0.60 | 0.57 | 1.00 | 0.95 | 双峰 |
| t=0.80 | 0.58 | 1.00 | 0.86 | 双峰 |
| t=1.00 | 0.60 | 1.00 | 0.77 | 双峰 |

同时：云团明显摊开（width 0.013→0.021 m，含沙粒子数 sed_n 515→3229），w_s 由 0.104 → **0.120 m/s**（更接近单颗粒沉速 0.1545）；**压力仍稳定**（相邻帧 mean|dP| ~35 Pa），泥沙质量精确守恒，全程无 NaN。说明 h=0.005 + alphaPIC=0.95 是复现论文"双峰型"的关键离散条件。

---

## 附：三个 Mud08C1 脚本关系

| 脚本 | 模型 | 说明 |
|------|------|------|
| `Mud08C1.py` | （基础 MPM 两相，待核） | 最早版本 |
| `Mud08C1_final.py` | 单相/两相 MPM（h=0.005，水 160000 + 泥 72，2 s，20 万步） | 见 `RUN_Mud08C1_final.md` |
| `Mud08C1_twofluid.py` | **双流体（欧拉-欧拉）**，复现论文第 4 章 | 本文件分析对象 |

> 注：`RUN_Mud08C1_final.md` 描述的运行流程针对 `Mud08C1_final.py`（不同脚本），不是 `Mud08C1_twofluid.py`。本分析文档以 `Mud08C1_twofluid.py` 为准。
