from sklearn.metrics import classification_report, confusion_matrix, f1_score
from collections import Counter
import pandas as pd
import numpy as np
import os
import shap
from sklearn.metrics import accuracy_score
import torch




# 3. SHAP特征重要性分析
def shap_analysis(model, X_test):
    # x = X_test[:100]
    explainer = shap.DeepExplainer(model, X_test[:50])  # 使用子集加速计算
    shap_values = explainer.shap_values(X_test)
    return shap_values


# 4. 排列重要性分析
def permutation_importance(model, X_test, y_test, metric=accuracy_score):
    baseline = metric(y_test, model(X_test).round())
    importance = []

    for i in range(X_test.shape[1]):
        X_perturbed = X_test.clone()
        X_perturbed[:, i] = X_perturbed[torch.randperm(X_perturbed.shape[0]), i]
        perturbed_score = metric(y_test, model(X_perturbed).round())
        importance.append(baseline - perturbed_score)

    return np.array(importance)

# def unify_column_names(df):
#
#     """
#     去除DataFrame列名中的.数字后缀
#     参数:
#         df: 输入的Pandas DataFrame
#     返回:
#         处理后的DataFrame副本
#     """
#     # 创建列名映射字典
#     new_columns = {
#         col: col.split('.')[0]
#         for col in df.columns
#         if '.' in col and col.split('.')[1].isdigit()
#     }
#
#     # 应用列名重命名
#     return df.rename(columns=new_columns)
#
# def encode_gender(series):
#     """
#     将包含'男性'/'女性'的Series转换为数值编码
#     参数:
#         series: pandas Series对象
#     返回:
#         编码后的Series
#     """
#     encoding_map = {'男性': 1, '女性': 2}
#     return series.map(encoding_map)

def safe_horizontal_concat(df_list, len_people_index0, lenght_common_columns):
    """
    安全地按列拼接多个DataFrame

    参数:
    df_list -- 包含多个DataFrame的列表

    返回:
    拼接后的DataFrame (252,210)
    """
    # # 基础检查
    # if len(df_list) != 7:
    #     raise ValueError("需要7个DataFrame进行拼接")

    # 统一重置索引（关键步骤）
    df_list = [df.reset_index(drop=True) for df in df_list]

    # 维度验证
    for i, df in enumerate(df_list):
        if df.shape != (len_people_index0, lenght_common_columns):
            raise ValueError(f"第{i + 1}个DataFrame形状应为(252,30)，实际为{df.shape}")

    # 执行拼接
    result = pd.concat(df_list, axis=1)

    # 结果验证
    if result.shape != (len_people_index0, lenght_common_columns*1):
        raise RuntimeError(f"拼接异常，预期(252,210)，实际得到{result.shape}")

    return result

# def get_data(df, filepath0, label):
#
#     prefix = os.path.splitext(filepath0)[0]
#     filtered_data0 = df[df['class'] == label]
#     people0 = filtered_data0['患者编号'].values
#
#     df1 = pd.read_csv(filepath0)
#     df1 = df1[df1['患者编号'].isin(people0)]
#     # df1.to_csv(f'患者数据的基线/{label}类患者{prefix}.csv')
#     df1.to_csv(f'患者数据的基线6/{label}类患者{prefix}.csv')
#
#     return df1, people0

def get_data(df, filepath0, label):

    prefix = os.path.splitext(filepath0)[0]
    filtered_data0 = df[df['class'] == label]
    people0 = filtered_data0['患者编号'].values

    df1 = pd.read_csv(f'data/{filepath0}')
    # df1 = pd.read_csv(filepath0)
    df1 = df1[df1['患者编号'].isin(people0)]
    # df1.to_csv(f'基线+1_9/{label}类患者{prefix}.csv')

    return df1, people0

def merge_data(df0, column, label):

    common_columns = column

    # 筛选df2中列名与df1索引匹配的列
    # common_columns = [col for col in df1_1.columns if col in df1.columns]
    df1_0 = df0[common_columns]
    # df1_1 = df1[common_columns]
    # df1_2 = df2[common_columns]
    # df1_3 = df3[common_columns]
    # df1_4 = df4[common_columns]
    # df1_5 = df5[common_columns]
    # df1_6 = df6[common_columns]

    people_index0 = list(set(df1_0['患者编号'].values))
    len_people_index0 = len(people_index0)
    lenght_common_columns = len(common_columns)

    df1_0_select = df1_0[df1_0['患者编号'].isin(people_index0)]
    # df1_1_select = df1_1[df1_1['患者编号'].isin(people_index0)]
    # df1_2_select = df1_2[df1_2['患者编号'].isin(people_index0)]
    # df1_3_select = df1_3[df1_3['患者编号'].isin(people_index0)]
    # df1_4_select = df1_4[df1_4['患者编号'].isin(people_index0)]
    # df1_5_select = df1_5[df1_5['患者编号'].isin(people_index0)]
    # df1_6_select = df1_6[df1_6['患者编号'].isin(people_index0)]

    df_list = [df1_0_select]

    merged_df = safe_horizontal_concat(df_list, len_people_index0, lenght_common_columns)
    # 按列名出现频率排序（高频列名优先相邻）
    col_counts = Counter(merged_df.columns)
    sorted_cols = sorted(merged_df.columns, key=lambda x: -col_counts[x])
    merged_df = merged_df[sorted_cols]
    merged_df = merged_df.iloc[:, 0:210]

    gander_series = df0[df0['患者编号'].isin(people_index0)]['性别']
    age_series = df0[df0['患者编号'].isin(people_index0)]['年龄']
    group_series = merged_df['患者组别']
    number_series = merged_df['患者编号']

    merged_df = merged_df.drop(columns=['患者组别', '患者编号', '性别'])
    # merged_df = merged_df.fillna(0)
    merged_df = merged_df.replace(['ND'], 0)

    # filename = f"class{i}.csv"
    print(f"成功拼接: {merged_df.shape}")
    # merged_df.to_csv(f"患者数据的基线6class/class{label}.csv")

    return merged_df, gander_series, age_series, number_series


import re


def clean_numeric_str(val):
    """
    清洗带符号/特殊字符的数值字符串，转为浮点型或NaN
    处理场景：>2500、<100、≥500、≤1000、空值、非数值字符串等
    """
    # 处理空值/空字符串
    if pd.isna(val) or val in ['', ' ', '--', '无', '未检测']:
        return np.nan

    # 转为字符串并去除首尾空格
    val_str = str(val).strip()

    # 移除单位（如U/L、ng/mL等，按需扩展）
    val_str = re.sub(r'[a-zA-Z/]+', '', val_str)

    # 匹配带<、>、≤、≥的数值，提取数字部分
    pattern = r'^[<>≤≥]?(\d+\.?\d*)$'
    match = re.match(pattern, val_str)
    if match:
        return float(match.group(1))

    # 兜底：尝试直接转换为浮点型，失败则返回NaN
    try:
        return float(val_str)
    except:
        return np.nan


def encode_gender(gender_series):
    """示例：性别编码（需根据你的实际逻辑调整）"""
    # 假设性别是'男'/'女'，转为0/1
    gender_map = {'男': 0, '女': 1, '未知': np.nan}
    return gender_series.map(gender_map).fillna(-1)  # 未知值填充-1


def data_process(merged_df0, gander_series, age_series):
    """
    处理数据：提取首尾非零值、计算差值，拼接性别/年龄/标签
    参数:
        merged_df0: 合并后的原始DataFrame
        gander_series: 性别序列
        age_series: 年龄序列
    返回:
        raw_data_initial, raw_data_last, raw_data_dx, label
    """
    print(f"成功拼接: {merged_df0.shape}")
    # 统一列名（保留你的原有逻辑）
    class1_df = unify_column_names(merged_df0)

    # ------------------- 核心修正：先清洗所有数值列 -------------------
    # 逐列清洗非数值字符串，转为浮点型
    class1_df = class1_df.map(clean_numeric_str)

    raw_data_initial = pd.DataFrame()
    raw_data_last = pd.DataFrame()
    raw_data_dx = pd.DataFrame()

    for col in class1_df.columns.unique():
        # 获取当前列名的所有列
        cols = class1_df.loc[:, class1_df.columns == col]

        # 修正：清洗后已确保是浮点型，无需重复astype(float)（避免二次报错）
        # cols = cols.astype(float)  # 注释掉，因为clean_numeric_str已处理

        # 计算每行的非零首尾值（改用notna()兼容NaN，避免0和NaN混淆）
        def get_first_non_zero(row):
            non_zero_vals = row[(row != 0) & (row.notna())]
            return non_zero_vals.iloc[0] if len(non_zero_vals) > 0 else np.nan

        def get_last_non_zero(row):
            non_zero_vals = row[(row != 0) & (row.notna())]
            return non_zero_vals.iloc[-1] if len(non_zero_vals) > 0 else np.nan

        first_non_zero = cols.apply(get_first_non_zero, axis=1)
        last_non_zero = cols.apply(get_last_non_zero, axis=1)

        # 计算差值（处理NaN，避免运算报错）
        dx = first_non_zero - last_non_zero
        dx = dx.fillna(0)  # 无有效值时差值填0（可根据需求调整）

        # 赋值到结果DF
        initial_name = 'initial' + col
        last_name = 'last' + col
        dx_name = 'd' + col

        raw_data_initial[initial_name] = first_non_zero
        raw_data_last[last_name] = last_non_zero
        raw_data_dx[dx_name] = dx

    # ------------------- 拼接性别和年龄 -------------------
    # 性别编码（确保是数值型）
    gander = encode_gender(gander_series)

    # 填充性别/年龄（处理可能的长度不匹配）
    raw_data_initial['性别'] = gander.values[:raw_data_initial.shape[0]]
    raw_data_initial['年龄'] = age_series.values[:raw_data_initial.shape[0]]

    raw_data_last['性别'] = gander.values[:raw_data_last.shape[0]]
    raw_data_last['年龄'] = age_series.values[:raw_data_last.shape[0]]

    raw_data_dx['性别'] = gander.values[:raw_data_dx.shape[0]]
    raw_data_dx['年龄'] = age_series.values[:raw_data_dx.shape[0]]

    # ------------------- 修正标签生成逻辑（原代码错误：fill_value=merged_df0） -------------------
    # 原代码错误：fill_value=merged_df0（DataFrame），应传入具体的类别值（如0/1/2...）
    # 假设merged_df0对应的类别是0（需根据你的业务逻辑修改！）
    target_class = 0  # 这里改为你的实际类别值，比如classes0/classes1等
    l = raw_data_dx.shape[0]
    label = np.full(shape=l, fill_value=target_class)

    return raw_data_initial, raw_data_last, raw_data_dx, label


# ------------------- 补充：缺失的unify_column_names函数（示例） -------------------
def unify_column_names(df):
    """统一列名（需根据你的实际需求调整）"""
    # 示例：去除列名空格、统一小写、替换特殊字符
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    return df


def get_feature(raw_data_inital, raw_data_last, raw_data_dx):
    # 将DataFrame转换为numpy数组
    arr1 = raw_data_inital.values
    arr2 = raw_data_last.values
    arr3 = raw_data_dx.values

    # 沿第三个维度(stack axis=2)拼接
    result = np.stack([arr1, arr2, arr3], axis=2)

    # 验证结果形状
    print(result.shape)

    return result


def replace_nan_with_mean(arr):
    """
    将ndarray每列中的NaN替换为该列的均值
    参数:
        arr: 输入的ndarray（支持2维数组）
    返回:
        处理后的ndarray
    """
    if arr.ndim != 2:
        raise ValueError("输入应为2维数组")

    arr = arr.astype(float)  # 确保为浮点类型以处理NaN
    col_means = np.nanmean(arr, axis=0)  # 计算每列均值（忽略NaN）

    # 找到NaN位置并用均值替换
    nan_indices = np.where(np.isnan(arr))
    arr[nan_indices] = np.take(col_means, nan_indices[1])

    return arr

def calculate_class_weights(labels):
    """计算类别权重"""
    class_counts = Counter(labels)
    total_samples = len(labels)
    weights = [total_samples / (len(class_counts) * class_counts[i]) for i in range(len(class_counts))]
    return torch.tensor(weights, dtype=torch.float)