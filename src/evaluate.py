import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os

def evaluate_model(model, X_test, y_test, model_name="KNN", save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name}_confusion_matrix.png")
    plt.close()

    # Classification Report
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    plt.figure(figsize=(6,4))
    sns.heatmap(report_df.iloc[:-1, :-1], annot=True, cmap='Greens', fmt=".2f")
    plt.title(f"{model_name} - Classification Report")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name}_classification_report.png")
    plt.close()

    print(f"=== {model_name} ===")
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print(f"Accuracy: {acc:.4f}")
