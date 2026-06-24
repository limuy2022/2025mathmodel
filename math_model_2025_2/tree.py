import random
import seaborn as sns  # [新增]
import numpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

def get_rate1(res, data_without_first_column, y_data):
    p = res.predict(data_without_first_column)
    cnt = 0
    for i in range(len(y_data)):
        if int(p[i]) == int(y_data[i]):
            cnt += 1
    return cnt / len(y_data)

def get_rate2(res, data_without_first_column, y_data):
    p = res.predict(data_without_first_column)
    cnt = 0
    all = 0
    for i in range(len(y_data)):
        if int(y_data[i]) == 1:
            all += 1
            if int(p[i]) == 1:
                cnt += 1
    return cnt / all

def main():
    # gen_data()
    # 读取数据
    data = pd.read_csv("/home/limuy/桌面/math_model/math_model_2025_2/archive/diabetes_binary_health_indicators_BRFSS2015.csv")
    y_data = data["Diabetes_binary"].values
    del data["Diabetes_binary"]
    data = data.to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        data, y_data, test_size=0.2, random_state=42
    )
    # 创建模型
    model = DecisionTreeRegressor()
    res = model.fit(X_train, y_train)
    # 1. 特征重要性图
    features = ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income']
    importances = res.feature_importances_
    indices = np.argsort(importances)[::-1]  # 按重要性排序
    
    plt.figure(figsize=(12, 6))
    plt.title("特征重要性排序", fontsize=14, fontproperties='SimHei')
    plt.bar(range(len(importances)), importances[indices], align="center", color='#66b3ff')
    plt.xticks(range(len(importances)), [features[i] for i in indices], rotation=90, fontproperties='SimHei')
    plt.xlabel("特征名称", fontproperties='SimHei')
    plt.ylabel("重要性得分", fontproperties='SimHei')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)  # 保存图片
    plt.close()

    # 2. 决策树结构图（仅展示前3层）
    plt.figure(figsize=(20, 10))
    plot_tree(res, 
              feature_names=features,
              class_names=['健康', '糖尿病'],  # 对应0/1分类
              filled=True, 
              rounded=True,
              max_depth=3,  # 限制深度避免过于复杂
              fontsize=10,
              proportion=True)
    plt.title("决策树前3层结构", fontsize=14, fontproperties='SimHei')
    plt.savefig('decision_tree_structure.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. 混淆矩阵热力图
    y_pred = res.predict(X_test).round().astype(int)  # 预测结果四舍五入为0/1
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=['predicted_sick', 'predicted_healthy'], 
                yticklabels=['actual_sick', 'actual_healthy'])
    plt.title("混淆矩阵", fontsize=14, fontproperties='SimHei')
    plt.xlabel("预测标签", fontproperties='SimHei')
    plt.ylabel("真实标签", fontproperties='SimHei')
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()
    print("train rate:", get_rate1(res, data, y_data))
    print("train rate2:", get_rate2(res, data, y_data))
    test_data_num = int(len(data) * 0.2)
    test_idx = np.random.choice(
        len(data), test_data_num, replace=False
    )
    test_x = data[test_idx]
    test_y = y_data[test_idx]
    print("test rate:", get_rate1(res, test_x, test_y))
    print("test rate2:", get_rate2(res, test_x, test_y))
    with open("final.txt", "w") as f:
        f.write(export_text(res, feature_names=['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income']))
    # print(res.summary())


if __name__ == "__main__":
    main()
