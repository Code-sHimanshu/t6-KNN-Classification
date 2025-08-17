from src.preprocess import load_and_preprocess_data
from src.train import train_knn
from src.evaluate import evaluate_model
from src.visualize import plot_decision_boundaries
from src.utils import tune_k

if __name__ == "__main__":
    # Load Data
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()

    # Tune k
    best_k = tune_k(X_train, X_test, y_train, y_test)

    # Train best model
    model = train_knn(X_train, y_train, k=best_k)

    # Evaluate
    evaluate_model(model, X_test, y_test, model_name=f"KNN_k{best_k}")

    # Visualize Decision Boundary (first 2 features only)
    plot_decision_boundaries(model, X_train, y_train, feature_names)
