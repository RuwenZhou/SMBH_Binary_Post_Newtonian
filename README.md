# SMBH Binary Disk-Crossing Simulation

一个用于模拟超大质量双黑洞（SMBHB）轨道和吸积盘穿越事件的研究代码。项目支持牛顿引力与 2.5 阶后牛顿（2.5PN）动力学，并计算包含一阶光行时修正的耀发到达时刻。

## 功能

- 用开普勒轨道根数初始化双黑洞相对轨道
- 支持 `Newtonian` 和 `PN25` 两种积分模型
- 检测次级黑洞进入主黑洞吸积盘有限厚度区域的事件
- 计算源参考系和观测者参考系中的耀发时刻
- 绘制三维轨道、穿盘几何和简化光变曲线

## 文件说明

- `SMBHB_PN.py`：数值模拟与绘图代码
- `SMBHB_Post_Newtonian_2026.tex`：模型、公式和参数说明的 LaTeX 文档
- `SMBHB_Post_Newtonian.pdf`：编译后的说明文档

## 环境要求

- Python 3.9+
- NumPy
- SciPy
- Matplotlib

安装依赖：

```bash
python -m pip install numpy scipy matplotlib
```

## 使用方法

直接运行示例参数：

```bash
python SMBHB_PN.py
```

也可以在其他脚本中调用：

```python
import numpy as np
from SMBHB_PN import simulate_binary_flares

flare_times = simulate_binary_flares(
    m2_solar=1e6,
    q=0.01,
    t_max_multiple=20,
    p_multiple=20,
    e=0.3,
    inclination=np.pi / 3,
    Omega=np.pi / 3,
    omega=np.pi / 4,
    f0=np.pi / 4,
    theta=np.pi / 2,
    phi=np.pi / 4,
    disk_thickness_multiple=1,
    integrator="PN25",
    rtol=1e-10,
    atol=1e-10,
    plot_results=True,
    save_path="binary_flare_summary.png",
)
```

`simulate_binary_flares` 返回加入光行时修正后的耀发时刻列表，单位为秒。

## 主要参数

- `m2_solar`：主黑洞质量，单位为太阳质量
- `q`：质量比 `m1 / m2`
- `p_multiple`：半通径，以主黑洞史瓦西半径为单位
- `e`：轨道偏心率
- `inclination`、`Omega`、`omega`、`f0`：轨道角参数，单位为弧度
- `disk_thickness_multiple`：吸积盘半厚度，以主黑洞史瓦西半径为单位
- `integrator`：`Newtonian` 或 `PN25`

## 模型限制

当前耀发强度是用于标记穿盘时刻的归一化占位量，并非完整辐射模型。吸积盘被简化为固定厚度的平面层，穿盘时刻由离散采样点确定；模型也未包含黑洞自旋、盘—轨道相互作用或完整辐射转移。详细约定请参阅项目中的 PDF/LaTeX 文档。

## 作者

Ruwen Zhou
