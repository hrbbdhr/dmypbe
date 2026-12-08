import pandas as pd
import numpy as np



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

# ===================== 请替换为你的文件实际路径 =====================
# 两个CSV文件的绝对/相对路径
params_csv_path = r"merged_params_dxbl_grouped.csv"
csf_csv_path = r"CSF Biomarker_update_more2.csv"
# ====================================================================

# 1. 读取两个CSV文件
try:
    df_params = pd.read_csv(params_csv_path)
    df_csf = pd.read_csv(csf_csv_path)
except FileNotFoundError as e:
    print(f"文件读取失败：{e}")
    print("请检查文件路径是否正确，文件名是否包含空格/特殊字符")
    exit()

# 2. 校验两个文件是否包含RID列（匹配患者的核心列）
if "RID" not in df_params.columns:
    print("错误：merged_params_dxbl_grouped.csv 文件中缺少 'RID' 列")
    exit()
if "RID" not in df_csf.columns:
    print("错误：CSF Biomarker_update_more2.csv 文件中缺少 'RID' 列")
    exit()

# 3. 匹配RID：取两个文件中都存在的患者ID
common_rids = pd.Series(list(set(df_params["RID"]).intersection(set(df_csf["RID"]))))
print(f"两个文件匹配到的患者总数：{len(common_rids)} 个")

# 4. 从CSF数据中筛选出匹配的患者行
df_matched = df_csf[df_csf["RID"].isin(common_rids)].copy()

# 5. 校验统计所需的必要列
required_cols = ["DX_bl", "AGE", "time", "ABETA", "TAU", "PTAU"]
missing_cols = [col for col in required_cols if col not in df_matched.columns]
if missing_cols:
    print(f"错误：匹配后的数据中缺少必要列：{missing_cols}")
    print("请检查CSV文件的列名是否正确（注意大小写、空格）")
    exit()

# 计算日历年龄 AGE + time(月)/12
df_matched["Age"] = df_matched["AGE"] + df_matched["time"] / 12.0

# 6. 按诊断类别分组，计算各标志物的最大值（自动跳过空值）
max_result = df_matched.groupby("DX_bl")[["ABETA", "TAU", "PTAU"]].max().round(4)

# 7. 输出结果
print("\n===== 匹配后各人群脑脊液标志物最大值统计 =====")
print(max_result)

# 8. 保存结果到CSV文件
# max_result.to_csv("./matched_biomarker_max_by_group.csv")
# print("\n统计结果已保存到：当前目录/matched_biomarker_max_by_group.csv")


# ===================== 【新增：绘制4联箱线图】 =====================
# 按照图中顺序：Age, ABeta, Tau, p‑Tau
plot_cols = ["ABETA", "TAU", "PTAU"]
plot_titles = ['ABeta', 'Tau', 'p-Tau']

# 保证类别顺序与示例图一致：CN, EMCI, LMCI, AD
cat_order = ["CN", "LMCI", "AD"]
# 过滤只保留这4类
df_plot = df_matched[df_matched["DX_bl"].isin(cat_order)].copy()
# 设置分类顺序
df_plot["DX_bl"] = pd.Categorical(df_plot["DX_bl"], categories=cat_order, ordered=True)

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 7), dpi=300)

box_style = {
    "boxprops": {"color": "blue", "linewidth":2},
    "medianprops": {"color": "red", "linewidth":2},
    "whiskerprops": {"color":"black", "linestyle":"--", "linewidth":1.5},
    "capprops": {"color":"black", "linewidth":1.5},
    "flierprops": {"marker":"+", "markeredgecolor":"red", "markersize":7}
}

for idx, col in enumerate(plot_cols):
    ax = axes[idx]
    data_groups = [df_plot[df_plot["DX_bl"]==g][col].dropna().values for g in cat_order]
    ax.boxplot(data_groups, labels=cat_order, **box_style)
    ax.set_title(plot_titles[idx], fontsize=20)
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=16)
    ax.grid(False)

plt.tight_layout()
plt.savefig("./result_figure/ADNI_data_analysis.png", dpi=300, bbox_inches='tight')
plt.show()
print("\n✅箱线图已保存: ./boxplot_csf_groups.png")








# # ===================== 你要改的配置 =====================
# file1 = "seq_init_relaxed.csv"
# file2 = "seq_init_relaxed_on_joint.csv"
# file3 = "sequential_global_relaxed.csv"
# file4 = "sequential_init_55origin.csv"
# file5 = "sequential_init_55update.csv"
#
# adni_raw_file = "CSF Biomarker_update_more2.csv"
# output_path = "merged_params_dxbl_grouped.csv"
# dx_write_order = ["CN", "EMCI", "LMCI", "AD"]
# # ======================================================
#
# keep_cols = [
#     "RID",
#     "a0", "a1", "x0_55",
#     "b0", "b1", "b2", "b3",
#     "e", "c1", "y0_55", "z0_55"
# ]



import pandas as pd

# ===================== 你要改的配置 =====================
file1 = "result_figure/20/pinn_result_20_AD.csv"
file2 = "result_figure/20/pinn_result_20_CN.csv"
file3 = "result_figure/20/pinn_result_20_EMCI.csv"
file4 = "result_figure/20/pinn_result_20_LMCI.csv"
file5 = "result_figure/30/pinn_result_30_AD.csv"
file6 = "result_figure/30/pinn_result_30_CN.csv"
file7 = "result_figure/30/pinn_result_30_EMCI.csv"
file8 = "result_figure/30/pinn_result_30_LMCI.csv"

adni_raw_file = "CSF Biomarker_update_more2.csv"
output_path = "final_params.csv"
dx_write_order = ["CN","LMCI", "AD"]
# ======================================================

# 原始参数列 + 新增RE三列
keep_cols = [
    "RID",
    "a0", "a1", "x0_55_scipy",
    "b0", "b1", "b2", "b3",
    "e", "c1", "y0_55_scipy", "z0_55_scipy",
    "RE_Abeta(%)", "RE_tau_o(%)", "RE_tau_p(%)"   # 新增RE误差列
]
param_cols = keep_cols[1:-3]   # 参数列，去掉RID，去掉最后3个RE
re_cols = ["RE_Abeta(%)", "RE_tau_o(%)", "RE_tau_p(%)"]  # RE指标列表

# 1.合并参数表 + RID去重
df1 = pd.read_csv(file1, usecols=keep_cols)
df2 = pd.read_csv(file2, usecols=keep_cols)
df3 = pd.read_csv(file3, usecols=keep_cols)
df4 = pd.read_csv(file4, usecols=keep_cols)
df5 = pd.read_csv(file5, usecols=keep_cols)
df6 = pd.read_csv(file6, usecols=keep_cols)
df7 = pd.read_csv(file7, usecols=keep_cols)
df8 = pd.read_csv(file8, usecols=keep_cols)

df_merged = pd.concat([df1, df2, df3, df4,
                       df5, df6, df7, df8
                       ], ignore_index=True)
df_deduplicated = df_merged.drop_duplicates(subset=["RID"], keep="first")
print(f"合并去重后总RID数：{len(df_deduplicated)}")

# 2.匹配DX_bl
df_adni_raw = pd.read_csv(adni_raw_file, usecols=["RID", "DX_bl"])
df_dxbl_map = df_adni_raw.drop_duplicates(subset=["RID"], keep="first")

df_final = pd.merge(
    df_deduplicated,
    df_dxbl_map,
    on="RID",
    how="left"
)
df_final["DX_bl"] = df_final["DX_bl"].fillna("Unknown")

dx_count = df_final["DX_bl"].value_counts()
print("\n===== 各诊断类别样本数量 =====")
for dx, cnt in dx_count.items():
    print(f"{dx}: {cnt} 个RID")

# 3.打印每组 参数 mean ± std + RE(%) mean ± std
df_valid = df_final[df_final["DX_bl"].isin(dx_write_order)].copy()

print("\n" + "="*80)
print("每组参数 & RE误差统计结果 (mean ± std，样本标准差 ddof=1)")
print("="*80)

for dx_label in dx_write_order:
    g = df_valid[df_valid["DX_bl"] == dx_label]
    n = len(g)
    print(f"\n【{dx_label}】 n = {n}")
    print("---- 参数 ----")
    for p in param_cols:
        m = g[p].mean()
        s = g[p].std(ddof=1)
        print(f"  {p:<12s}: {m:.4f} ± {s:.4f}")
    # 新增打印RE三列
    print("---- RE 相对误差(%) ----")
    for re_col in re_cols:
        m_re = g[re_col].mean()
        s_re = g[re_col].std(ddof=1)
        print(f"  {re_col:<14s}: {m_re:.4f} ± {s_re:.4f}")

# 4.排序输出csv，RE三列一并写入输出文件
df_final["sort_weight"] = df_final["DX_bl"].map(
    lambda x: dx_write_order.index(x) if x in dx_write_order else 999
)
df_sorted = df_final.sort_values(by=["sort_weight", "RID"], ascending=[True, True])
df_out = df_sorted[["DX_bl", "RID"] + param_cols + re_cols]

df_out.to_csv(output_path, index=False)
print(f"\n✅ CSV已保存：{output_path}（原始参数+RE三列）")

