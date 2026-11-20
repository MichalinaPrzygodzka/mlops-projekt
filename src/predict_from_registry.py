import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from mlflow import MlflowClient

client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
client.set_registered_model_alias(
    name="model",  
    alias="champion",
    version=1,
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Ładowanie modelu z rejestru za pomocą aliasu
model = mlflow.sklearn.load_model("models:/model@champion")

X, y = load_breast_cancer(return_X_y=True)
predictions = model.predict(X[:10])
print(f"Predykcje dla pierwszych dziesieciu próbek: {predictions}")