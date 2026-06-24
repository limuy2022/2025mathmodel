# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import os

# --------------------- Data Preparation ---------------------
try:
    df = pd.read_csv("diabetes_binary_5050split_health_indicators_BRFSS2015.csv", encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv("diabetes_binary_5050split_health_indicators_BRFSS2015.csv", encoding='gbk')

# --------------------- Data Preprocessing ---------------------
features = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
]
X = df[features]
y = df['Diabetes_binary']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42
)

# --------------------- Neural Network Architecture ---------------------
model = Sequential(name="Diabetes_5Layer_Model")
model.add(Dense(100, activation='relu', input_dim=X_train.shape[1], name="Hidden1"))
model.add(Dropout(0.3))
model.add(Dense(100, activation='relu', name="Hidden2"))
model.add(Dense(100, activation='relu', name="Hidden3"))
model.add(Dense(100, activation='relu', name="Hidden4"))
model.add(Dense(100, activation='relu', name="Hidden5"))
model.add(Dense(1, activation='sigmoid', name="Output"))

# --------------------- Model Configuration ---------------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --------------------- Training ---------------------
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=512,
    validation_split=0.2,
    verbose=1
)

# --------------------- SPSSAU-style Report ---------------------
print("\n" + "="*50)
print(" SPSSAU Neural Network Analysis Report ".center(50, '='))
print("="*50)

# 1. Model Overview
print("\n[Model Configuration]")
print(f"- Input features: {X_train.shape[1]}")
print(f"- Network structure: 5 hidden layers (100 neurons/layer)")
print(f"- Regularization: Dropout(0.3)")
print(f"- Activation: ReLU (hidden), Sigmoid (output)")
print(f"- Optimizer: Adam (lr=0.001)")

# 2. Training Process
print("\n[Training Process]")
print(f"- Total epochs completed: {len(history.epoch)}")
print(f"- Final training accuracy: {history.history['accuracy'][-1]:.3f}")
print(f"- Final validation accuracy: {history.history['val_accuracy'][-1]:.3f}")

# 3. Validation Results
print("\n[Validation Metrics]")
y_pred = (model.predict(X_test) > 0.5).astype(int)
y_proba = model.predict(X_test)
print(f"- AUC Score: {roc_auc_score(y_test, y_proba):.3f}")
print(f"- Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("- Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Non-Diabetic", "Diabetic"]))

# 4. Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,6))
plt.imshow(cm, cmap=plt.cm.Blues)
plt.title("Confusion Matrix", fontsize=12)
plt.colorbar()
plt.xticks([0,1], ["Predicted Negative", "Predicted Positive"])
plt.yticks([0,1], ["Actual Negative", "Actual Positive"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{cm[i,j]}\n({cm[i,j]/cm.sum()*100:.1f}%)",
                ha="center", va="center", color="red")
plt.tight_layout()

# 5. Training Curves
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy Curves', fontsize=12)
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss Curves', fontsize=12)
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.tight_layout()

# --------------------- Save Results ---------------------
output_dir = os.path.join(os.path.expanduser("~"), "Desktop/SPSSAU_Report")
os.makedirs(output_dir, exist_ok=True)

# Save model and history
model.save(os.path.join(output_dir, "diabetes_model.h5"))
pd.DataFrame(history.history).to_csv(os.path.join(output_dir, "training_history.csv"), index=False)

# Save visualizations
plt.figure(1)
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.figure(2)
plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=300, bbox_inches='tight')

# Generate text report
with open(os.path.join(output_dir, "analysis_report.txt"), "w") as f:
    f.write("SPSSAU Neural Network Analysis Report\n")
    f.write("="*40 + "\n")
    f.write(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.3f}\n")
    f.write(f"AUC Score: {roc_auc_score(y_test, y_proba):.3f}\n")
    f.write("\nConfusion Matrix:\n")
    f.write(np.array2string(cm, separator='\t'))
    f.write("\n\nClassification Report:\n")
    f.write(classification_report(y_test, y_pred, target_names=["Non-Diabetic", "Diabetic"]))

print("\n" + "="*50)
print(f"Results saved to: {output_dir}")
print("Contains:")
print("- diabetes_model.h5      : Trained model")
print("- training_history.csv   : Training metrics")
print("- confusion_matrix.png   : Confusion matrix")
print("- training_curves.png    : Training progress")
print("- analysis_report.txt    : Full text report")
print("="*50)