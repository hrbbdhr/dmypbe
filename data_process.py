import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')




# ----------------------
# 1. 读取两个文件
# ----------------------
Biomarker_df = pd.read_csv(r"CSF Biomarker.csv")
ADNIMERGE_df = pd.read_csv(r"ADNIMERGE Customized CSF.csv")


# ----------------------
# 2. 提取 Biomarker 中的所有 RID
# ----------------------
rid_list = Biomarker_df["RID"].unique()  # 去重，避免重复RID
print(f"从 Biomarker 提取到 {len(rid_list)} 个唯一 RID")

# ----------------------
# 3. 筛选出 ADNIMERGE 中对应的 RID，并取出 DX_bl
# ----------------------
# 只保留匹配的RID行，只保留 RID 和 DX_bl 两列
result = ADNIMERGE_df[ADNIMERGE_df["RID"].isin(rid_list)][["RID", "DX_bl", 'AGE', 'PTGENDER']]

# ----------------------
# 4. 去重 + 排序（保证每个RID只对应一个DX_bl）
# ----------------------
result = result.drop_duplicates(subset=["RID"]).sort_values("RID").reset_index(drop=True)

# ==============================================================================
# 👇 👇 👇 【严格从这里开始，接着你的代码写】👇 👇 👇
# ==============================================================================

# 5. 把 result 里的 DX_bl 匹配回原 Biomarker_df，新增一列
Biomarker_df = Biomarker_df.merge(result, on="RID", how="left")

# 6. ✅ 核心：每个 RID 只保留 BATCH == MEDIAN 的那一行
Biomarker_df = Biomarker_df[Biomarker_df["BATCH"] == "MEDIAN"].copy()

Biomarker_df = Biomarker_df.drop(columns=["update_stamp", 'ABETA_RAW', "TAU_RAW", "PTAU_RAW"], errors="ignore")


# 7. 把VISCODE转成时间（单位：月）
def viscode_to_time(viscode):
    if viscode == "bl":
        return 0
    elif viscode.startswith("m"):
        return int(viscode[1:])
    else:
        return np.nan

Biomarker_df["time"] = Biomarker_df["VISCODE"].apply(viscode_to_time)

# # 检查 time 空
# print("=== time 为空的行 ===")
# print(Biomarker_df[Biomarker_df["time"].isna()][["RID", "VISCODE", "time"]])
#
# # 检查 ABETA 空
# print("\n=== ABETA 为空的行 ===")
# print(Biomarker_df[Biomarker_df["ABETA"].isna()][["RID", "VISCODE", "ABETA"]])
#
# # 检查 TAU 空
# print("\n=== TAU 为空的行 ===")
# print(Biomarker_df[Biomarker_df["TAU"].isna()][["RID", "VISCODE", "TAU"]])
#
# # 检查 PTAU 空
# print("\n=== PTAU 为空的行 ===")
# print(Biomarker_df[Biomarker_df["PTAU"].isna()][["RID", "VISCODE", "PTAU"]])

# 去除时间为空的行
Biomarker_df = Biomarker_df.dropna(subset=["time", "ABETA", "TAU", "PTAU"])



# 8. 统计每个 RID 出现的次数，只保留 >=2 次的 RID
rid_count = Biomarker_df['RID'].value_counts()
valid_rids = rid_count[rid_count >= 2].index

# 只保留出现次数 ≥2 的 RID 数据
Biomarker_df1 = Biomarker_df[Biomarker_df['RID'].isin(valid_rids)].reset_index(drop=True)

#  保存成新的 CSV 文件（原数据 + 新列 DX_bl）
# Biomarker_df1.to_csv("CSF Biomarker_update_more2.csv", index=False, encoding="utf-8-sig")
# print("\n✅ 文件已保存：CSF Biomarker_update_more2.csv")



# 9. 统计每个 RID 出现的次数，只保留 >=3 次的 RID
rid_count = Biomarker_df['RID'].value_counts()
valid_rids = rid_count[rid_count >= 3].index

# 只保留出现次数 ≥3 的 RID 数据
Biomarker_df2 = Biomarker_df[Biomarker_df['RID'].isin(valid_rids)].reset_index(drop=True)

#  保存成新的 CSV 文件（原数据 + 新列 DX_bl）
# Biomarker_df2.to_csv("CSF Biomarker_update_more3.csv", index=False, encoding="utf-8-sig")
# print("\n✅ 文件已保存：CSF Biomarker_update_more3.csv")




# 先把DX_bl映射成和图中一致的三组：CN / LMCI / AD
# （你需要根据你数据里实际的DX_bl值修改下面的映射）
# 常见ADNI的DX_bl值：'CN', 'MCI', 'AD', 'EMCI', 'LMCI' 等
# 这里假设你要按 正常CN / 晚期MCI(LMCI) / AD 来分组
# 先查看一下你实际的DX_bl值：
print("当前DX_bl的取值：", Biomarker_df['DX_bl'].unique())


# ----------------------
# 这里根据你的实际情况映射分组，我先按常见情况写好，你可以直接改
# ----------------------
def map_dx_group(dx):
    if dx == 'CN':
        return 'CN'
    elif dx == 'EMCI':
        return 'EMCI'
    elif dx == 'LMCI':
        return 'LMCI'
    elif dx == 'AD':
        return 'AD'
    else:
        return np.nan  # 其他类型丢弃


Biomarker_df['GROUP'] = Biomarker_df['DX_bl'].apply(map_dx_group)
# 只保留我们需要的三组数据
plot_df = Biomarker_df.dropna(subset=['GROUP']).copy()

# ----------------------
# 准备绘图数据（对应你图里的四个指标：Age, ABeta, p-Tau, ADAS）
# 这里假设你数据里的列名：
# - AGE：年龄
# - ABETA：脑脊液Aβ
# - PTAU：脑脊液p-tau
# - ADAS13：ADAS评分（如果你的列名不一样，要改！）
# ----------------------
# 先检查列名
print("当前可用列名：", plot_df.columns.tolist())

# 如果你列名不一样，把下面的列名改成你实际的列名
columns_to_plot = ['AGE', 'ABETA', 'TAU', 'PTAU']
labels = ['Age', 'ABeta', 'Tau', 'p-Tau']

# 分组顺序
groups_order = ["CN", "EMCI", "LMCI", "AD"]

# ----------------------
# 开始画图（1行4个子图，和你论文的图完全一致）
# ----------------------
plt.figure(figsize=(16, 6))  # 宽一点，四个子图并排

for i, (col, title) in enumerate(zip(columns_to_plot, labels)):
    plt.subplot(1, 4, i + 1)

    # 准备每个组的数据
    data_to_plot = []
    for group in groups_order:
        group_data = plot_df[plot_df['GROUP'] == group][col].dropna()
        data_to_plot.append(group_data)

    # 画箱线图（蓝色箱体，红色中位数线，带异常值）
    bp = plt.boxplot(
        data_to_plot,
        patch_artist=True,
        labels=groups_order,
        medianprops={'color': 'red'},  # 中位数红线
        whiskerprops={'linestyle': '--', 'color': 'black'},
        capprops={'color': 'black'},
        flierprops={'marker': '+', 'markeredgecolor': 'red', 'markersize': 8}  # 异常值红+号
    )

    # 箱体颜色设为蓝色
    for patch in bp['boxes']:
        patch.set_facecolor('white')
        patch.set_edgecolor('blue')

    plt.title(title, fontsize=16)
    plt.grid(False)

# plt.suptitle("Box plots for the different groups of patient data", y=0.02, fontsize=14)
plt.tight_layout()
# 保存高清图片
plt.savefig("./result_figure/ADNI_data_analysis.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ 图已保存为 ADNI_boxplots.png")



