# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np

# 加载数据
file_path = "./data/max_6.csv"  # 数据文件路径
data = pd.read_csv(file_path)

# 确保 'date' 列不被插值
date_column = 'date'
if date_column in data.columns:
    dates = data[date_column]
    data = data.drop(columns=[date_column])


# 定义插值函数
def increase_time_granularity(df, dates, factor=24): #factor = 插入的个数 = a-1
    """
    对数据进行插值处理，并重新生成 date 列。
    :param df: 原始数据框，不包含日期列
    :param dates: 原始日期列
    :param factor: 每两个点之间插入的点数
    :return: 插值后的数据框（包含日期列）
    """
    # 创建新的索引
    new_index = np.linspace(0, len(df) - 1, (len(df) - 1) * (factor + 1) + 1)

    # 插值数据
    interpolated_df = pd.DataFrame(index=new_index)
    for column in df.columns:
        interpolated_df[column] = np.interp(new_index, np.arange(len(df)), df[column])

    # 生成插值后的日期
    interpolated_dates = pd.date_range(
        start=pd.to_datetime(dates.iloc[0]),
        end=pd.to_datetime(dates.iloc[-1]),
        periods=len(interpolated_df)
    )
    interpolated_df[date_column] = interpolated_dates

    return interpolated_df


# 对数据进行插值并添加 date 列
interpolated_data = increase_time_granularity(data, dates, factor=24)#factor=插入的个数=a-1



# 保存结果
output_file = "data/max_upsampled_25.csv"
interpolated_data.to_csv(output_file, index=False)

print(f"插值后的数据已保存至 {output_file}")

