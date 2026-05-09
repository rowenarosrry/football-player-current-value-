from sklearn.metrics import mean_absolute_error, r2_score

class Evaluator:
    """Class to evaluate model performance."""
    @staticmethod
    def show_metrics(y_test, predictions):
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        print(f"Mean Absolute Error: {mae}")
        print(f"R2 Score: {r2}")
        return mae, r2