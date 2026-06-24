import pandas as pd


def main():
    data = pd.read_csv("/home/limuy/桌面/math_model/math_model_2025_2/archive/diabetes_binary_health_indicators_BRFSS2015.csv")
    cnt = len(data["Diabetes_binary"][data["Diabetes_binary"] == 1])
    print(len(data), cnt, 1 - cnt / len(data))



if __name__ == "__main__":
    main()