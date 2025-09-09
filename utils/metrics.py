import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


# def p_peak(pred, true):
#     """计算P Peak指标"""
#     # 计算 P_peak
#     q_75 = np.percentile(true, 75)  # 第 75 百分位数
#     peak_indices = np.where(true > q_75)[0]  # 筛选真实值大于 Q_75 的峰值点索引
#     k = len(peak_indices)  # 峰值点数量
#     if k > 0:  # 确保有峰值点
#         relative_errors = np.abs(pred[peak_indices] - true[peak_indices]) / true[peak_indices]
#         p_peak = (1 - np.mean(relative_errors)) * 100
#     else:
#         p_peak = np.nan  # 如果没有峰值点，返回 NaN
#     return p_peak

def TIC(pred, true):
    """计算TIC指标"""
    return np.mean(np.abs(pred - true)) / np.mean(np.abs(true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    tic = TIC(pred, true)

    return mae, mse, rmse, mape, mspe, tic

