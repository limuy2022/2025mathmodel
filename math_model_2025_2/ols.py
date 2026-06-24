import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib import pyplot as plt
import math

def get_rate2(model, X_train, y_train) -> float:
    y_pred = model.predict(X_train)
    sum_ = 0
    for i in range(len(y_train)):
        sum_ += abs(y_pred[i] - y_train[i])
    return sum_ / len(y_train)


def get_rate1(res, data_without_first_column, y_data):
    p = res.predict(data_without_first_column)
    cnt = 0
    for i in range(len(y_data)):
        if abs(p[i] - y_data[i]) <= 10:
            cnt += 1
    return cnt / len(y_data)


def draw(X_data, actual, fit, file_name):
    plt.plot(X_data, fit, label="Fitted")
    plt.plot(X_data, actual, label="Actual", color="red")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.savefig(file_name)


def main():
    # 读取数据
    data = pd.read_csv("archive/diabetes_binary_health_indicators_BRFSS2015.csv")
    del data["number"]
    del data["class"]
    del data["id"]
    del data["noon_sleep_start"]
    del data["noon_sleep_end"]
    del data["night_sleep_start"]
    del data["night_sleep_end"]
    y_data = data["subjects_scores"].values
    # data["night_duration"] = data["night_duration"].apply(lambda x: math.log(x))
    # data["noon_duration"] = data["noon_duration"].apply(lambda x: math.log(x))
    del data["subjects_scores"]
    del data["rank"]
    data_numpy = data.to_numpy()
    print(data_numpy)
    # 创建线性回归模型
    data_numpy = sm.add_constant(data_numpy)
    model = sm.OLS(y_data, data_numpy)
    res = model.fit()

    print("train rate:", get_rate1(res, data_numpy, y_data))
    print("train rate2:", get_rate2(res, data_numpy, y_data))

    test_data_num = int(len(data_numpy) * 0.2)
    test_idx = np.random.choice(
        len(data_numpy), test_data_num, replace=False
    )
    test_x = data_numpy[test_idx]
    test_y = y_data[test_idx]
    print("test rate:", get_rate1(res, test_x, test_y))
    print("test rate2:", get_rate2(res, test_x, test_y))
    print(
        [str(i) for i in res.params],
    )
    test_x = test_x[:100]
    test_y = test_y[:100]
    draw(range(len(test_x)), test_y, res.predict(test_x), "ols.png")
    print(res.summary())


if __name__ == "__main__":
    main()
