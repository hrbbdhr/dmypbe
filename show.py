# import numpy as np
# from scipy.integrate import solve_ivp
# import matplotlib.pyplot as plt
#
# def ode_sys(t, state, alpha):
#     x,y,z = state
#     a0,a1,b0,b1,b2,b3,e,c1 = alpha
#     # u(t)=0 无干预
#     dxdt = x*(a0 - a1*x)
#     den = 1.0 + e*y
#     dydt = y*(b0 - b1*y) - b3*x*y*z - (b2*y*z)/den
#     dzdt = -c1*z + b3*x*y*z + (b2*y*z)/den
#     return [dxdt, dydt, dzdt]
#
# # 一组有生理意义的参数（模拟AD进展）
# alpha = [0.2667, 0.7224, 0.6363, 1.1433, 1.5148, 1.4536, 0.012, 0.2893]# e, c1
#
# # 初始条件：早期临床前AD基线
# x0,y0,z0 = [95.69, 102.03, 55.96]
# t_span = [0, 500]   # 模拟40个时间单位（代表年）
# t_eval = np.linspace(t_span[0], t_span[1], 200)
#
# sol = solve_ivp(ode_sys, t_span, [x0,y0,z0], args=(alpha,),
#                 t_eval=t_eval, method="Radau", rtol=1e-5)
#
# plt.figure(figsize=(9,5),dpi=120)
# plt.plot(sol.t, sol.y[0], label=r"$x$ : Aβ", c="#1f77b4", lw=2)
# plt.plot(sol.t, sol.y[1], label=r"$y$ : total‑Tau", c="#ff7f0e", lw=2)
# plt.plot(sol.t, sol.y[2], label=r"$z$ : p‑Tau", c="#d62728", lw=2)
# plt.xlabel("Time (year unit)")
# plt.ylabel("Biomarker level")
# plt.legend()
# plt.grid(alpha=0.3)
# plt.title("AD biomarker ODE dynamics")
# plt.tight_layout()
# plt.show()




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# CSV文件路径
CSV_FILE_PATH = "result_figure/20/pinn_individual_result_20.csv"
GROUP_ORDER = ["CN", "LMCI", "AD"]

# 顺序：1:Aβ，2:total‑Tau(τₒ)，3:p‑Tau(τₚ)
# 增加每个子图对应的ylim设置
METRICS = [
    ("RE_Abeta(%)", r"RE Abeta (%)", (-1, 15)),   # 第一幅：-1 ~15
    ("RE_tau_o(%)", r"RE Tau (%)", (-1, 30)),   # 第二幅：-1 ~30
    ("RE_tau_p(%)", r"RE p-Tau (%)", (-1, 40))    # 第三幅：-1 ~40
]

SAVE_PATH = "pinn_boxplot_result.png"

# 1.读取数据
df = pd.read_csv(CSV_FILE_PATH)

# 2.校验列
required_cols = ["Group"] + [col for col, _, _ in METRICS]
missing_cols = set(required_cols) - set(df.columns)
if missing_cols:
    raise KeyError(f"CSV文件缺少必需列：{missing_cols}，实际列名：{df.columns.tolist()}")

# 3.画布
fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=100)

# 4.循环绘图
for idx, (target_col, subplot_title, ylim_range) in enumerate(METRICS):
    ax = axes[idx]

    box_data = []
    for group in GROUP_ORDER:
        group_data = df[df["Group"] == group][target_col].dropna().values
        box_data.append(group_data)

    box_plot = ax.boxplot(
        box_data,
        tick_labels=GROUP_ORDER,
        patch_artist=True,
        widths=0.6,
        medianprops={"color": "red", "linewidth": 2.},          # 中位数红色粗线
        boxprops={"facecolor": "none", "edgecolor": "black", "linewidth":1.5}, # 箱体无填充，仅黑色边框
        whiskerprops={"color": "black", "linewidth":1.5, "linestyle":"--"},
        capprops={"color": "black", "linewidth":1.5},
        flierprops={
            "marker": "+",
            "markerfacecolor":"red",
            "markeredgecolor":"red",
            "markersize":7
        }
    )

    ax.set_title(subplot_title, fontsize=16)
    ax.set_xticklabels(GROUP_ORDER, fontsize=14)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # 单独设置每一幅图的纵坐标
    ax.set_ylim(*ylim_range)

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
plt.show()
