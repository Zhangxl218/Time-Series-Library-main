
# the prediction will be saved in ./results/{setting}/real_prediction.npy
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

#
# def inverse_transform_col(scaler,y,n_col):
#     '''scaler是对包含多个feature的X拟合的,y对应其中一个feature,n_col为y在X中对应的列编号.返回y的反归一化结果'''
#     y = y.copy()
#     y -= scaler.min_[n_col]
#     y /= scaler.scale_[n_col]
#     return y
#
#
# scaler = StandardScaler()
# series = pd.read_csv('./data/ETT/SSA_fill_data.csv', usecols=['RC2'])
# data = scaler.fit(series.values.reshape(-1, 1)).reshape(-1)
# #data = scaler.fit_transform(series.values.reshape(-1, 1)).reshape(-1)
# def inverse_transform(data):
#     return scaler.inverse_transform(data)
#prediction = np.load('./results/ourdata_10_5_Transformer_multi_nozero_data_ftMS_sl20_ll10_pl5_dm256_nh4_el2_dl1_df256_fc1_ebtimeF_dtTrue_test_0/real_prediction.npy')
#preds = np.load('./results/SSA_10_5_ns_Transformer_SSA_data_process_ftS_sl10_ll5_pl1_dm256_nh4_el2_dl1_df256_fc1_ebtimeF_dtTrue_test_0/pred.npy')
#trues = np.load('./results/SSA_10_5_ns_Transformer_SSA_data_process_ftS_sl10_ll5_pl1_dm256_nh4_el2_dl1_df256_fc1_ebtimeF_dtTrue_test_0/true.npy')
# preds = np.load('./results/long_term_forecast_invert_iTransformer_12_6_iTransformer_SSA_fill_data_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy')
# trues = np.load('./results/long_term_forecast_invert_iTransformer_12_6_iTransformer_SSA_fill_data_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/true.npy')
preds = np.load('./results/long_term_forecast_test_FEDformer_max_6_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy')
trues = np.load('./results/long_term_forecast_test_FEDformer_max_6_ftMS_sl12_ll6_pl1_dm512_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/true.npy')
#trues = pd.read_csv('./data/ETT/data.csv', usecols=['max'])
print(preds.shape)
print(preds.reshape(-1))
print('true:')
#print(trues[:,0,-1].reshape(-1))
# preds = inverse_transform(preds.reshape(-1))
# trues = inverse_transform(trues.reshape(-1))
#print(pre)
# plt.figure()
# plt.plot(prediction[0,:,-1])
# plt.show()
# plt.figure()

plt.figure(figsize=(10, 6))  # 图像大小

# 先画预测线，zorder 小一点
plt.plot(preds[:, 0, -1].reshape(-1), 'r-', linewidth=1, label='Prediction', zorder=1)

# 后画真实值，zorder 大一点，显示在上面
plt.plot(trues[:, 0, -1].reshape(-1), 'b--', linewidth=1, label='Ground Truth', zorder=2)

plt.legend()
plt.tight_layout()
plt.show()


# plt.plot(trues[:,0,-1].reshape(-1), label='GroundTruth')
# plt.plot(preds[:,0,-1].reshape(-1), label='Prediction')
# #plt.plot(trues, label='GroundTruth')
# # plt.plot(preds, label='Prediction')
# plt.legend()
# plt.show()

our = np.array(preds)
truth = np.array(trues)
print(truth)
##注：返回的不是真实值

#指标计算
def I_MSE(our, truth):
    return np.mean(np.square(truth-our))
def RMSE(our, truth):
    return np.sqrt(np.mean(np.square(truth-our)))
def MAE(our, truth):
    return np.mean(np.abs(truth-our))
def r2_score_4(truth, our):
    return 1-testScore1/np.var(truth)

testScore1 = I_MSE(our, truth)
testScore2 = RMSE(our, truth)
testScore3 = MAE(our, truth)
testScore4 = r2_score_4(truth, our)

print('Test Score: %f MSE' % (testScore1))
print('Test Score: %f REMS' % (testScore2))
# 平均绝对误差
print('Test Score: %f MAE' % (testScore3))
print('Test Score: %f R2' % (testScore4))