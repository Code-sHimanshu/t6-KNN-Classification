import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data():
    try:
        df = pd.read_csv("data/iris.csv")
        X = df.drop(columns=["species"])
        y = df["species"]
    except:
        iris = load_iris(as_frame=True)
        X = iris.data
        y = iris.target

    # Normalize features (important for KNN)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, X.columns
