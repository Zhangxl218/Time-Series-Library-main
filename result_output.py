import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 设置图的宽度和高度
plt.figure(figsize=(12, 6))  # 宽度12英寸，高度6英寸

# 加载预测值和真实值
preds = np.load(
    './results/long_term_forecast_test_FEDformer_max_6_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy')
trues = np.load(
    './results/long_term_forecast_test_FEDformer_max_6_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/true.npy')

# 提取预测值和真实值（假设 preds 和 trues 是三维数组，提取最后一个时间步的预测值）
preds_flat = preds[:, 0, -1].reshape(-1)  # 提取并展平为一维数组
trues_flat = trues[:, 0, -1].reshape(-1)  # 提取并展平为一维数组

# 打印数据形状
print("Preds shape:", preds.shape)
print("Trues shape:", trues.shape)
print("Preds flat shape:", preds_flat.shape)
print("Trues flat shape:", trues_flat.shape)


# 计算指标
def calculate_metrics(true, pred):
    # MAE（平均绝对误差）
    mae = mean_absolute_error(true, pred)

    # MSE（均方误差）
    mse = mean_squared_error(true, pred)

    # RMSE（均方根误差）
    rmse = np.sqrt(mse)

    # R²（决定系数）
    r2 = r2_score(true, pred)

    return mae, mse, rmse, r2


# 计算指标
mae, mse, rmse, r2 = calculate_metrics(trues_flat, preds_flat)

# 打印指标
print(f"MAE: {mae:.3f}")
print(f"MSE: {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2: {r2:.3f}")

# 绘制预测值和真实值曲线
plt.plot(preds_flat, label='Prediction', linestyle='-', color='red', linewidth=1)
plt.plot(trues_flat, label='GroundTruth', linestyle='--', color='blue', linewidth=1)

# 添加图例
plt.legend()

# 显示图形
plt.show()
predict = pd.DataFrame(preds[:,0,-1].reshape(-1))
tr = pd.DataFrame(trues[:,0,-1].reshape(-1))

writer = pd.ExcelWriter('D:/new/other_model/FEDformer/FEDformer_max.xlsx')  # 写入Excel文件

predict.to_excel(writer, 'sheet1')  # ‘page_1’是写入excel的sheet名
tr.to_excel(writer,'sheet2')
writer.save()
writer.close()





