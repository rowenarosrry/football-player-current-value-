from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

class FootballModel:
    """Class to handle model training."""
    def __init__(self):
        self.model = RandomForestRegressor(random_state=42)

    def train(self, X_train, y_train):
        """Fits the Random Forest model."""
        print("Training Random Forest Regressor...")
        self.model.fit(X_train, y_train)
        return self.model

    def predict(self, X_test):
        """Generates predictions."""
        return self.model.predict(X_test)