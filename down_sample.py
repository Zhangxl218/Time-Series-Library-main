# -*- coding: utf-8 -*-

import pandas as pd

# 读取数据
file_path = 'data/before_down_sample/FEDformer_max_15.csv'
data = pd.read_csv(file_path)

# 删除的列名
data = data.drop(range(20))  # =13=保留的第一列的num 13 6 20
#保留的第一列的num
# data = data.drop([0,1,2,3,4,5,6,7,8,9,10,11,12])==data = data.drop(range(13))  # 删除前 13 行（索引 0 到 12）
#0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19

# 选择需要保留的行：每隔10行保留一行，保留第1、11、21等行
# 删除了前两行后，实际需要保留的是原始的第1、11、21行，对应的索引是 0、10、20 等
indices_to_keep = list(range(0, len(data), 15))#倍数

# 只保留这些行
filtered_data = data.iloc[indices_to_keep]

# 保存新的数据文件
output_file = 'data/after_down_sample/FEDformer_max_15.csv'
filtered_data.to_csv(output_file, index=False)

print(f"筛选后的数据已保存至 {output_file}")
