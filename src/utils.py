from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

def tune_k(X_train, X_test, y_train, y_test, k_range=range(1, 21)):
    best_k = 1
    best_acc = 0
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        if acc > best_acc:
            best_acc = acc
            best_k = k
    print(f"Best k = {best_k} with accuracy = {best_acc:.4f}")
    return best_k
