import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier

def plot_decision_boundaries(original_model, X, y, feature_names, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    # Use only first two features for visualization
    X_plot = X[:, :2]
    h = .02  # step size in mesh

    # Retrain a temporary model on only first 2 features
    model = KNeighborsClassifier(n_neighbors=original_model.n_neighbors)
    model.fit(X_plot, y)

    # Meshgrid
    x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Predictions
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3)
    scatter = plt.scatter(X_plot[:, 0], X_plot[:, 1], c=y, edgecolor='k')
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title(f"KNN Decision Boundaries (using {feature_names[0]} & {feature_names[1]})")
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.savefig(f"{save_dir}/knn_decision_boundaries.png")
    plt.close()
