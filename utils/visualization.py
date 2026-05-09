import matplotlib.pyplot as plt
import seaborn as sns
from mne import Report

class Visualizer:
    @staticmethod
    def plot_correlation(df):
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df.corr(), annot=True, cmap="viridis", ax=ax)
        plt.title("Correlation Heatmap")
        return fig

    @staticmethod
    def plot_predictions(y_test, predictions):
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x=y_test, y=predictions, ax=ax)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel("Actual Value")
        plt.ylabel("Predicted Value")
        plt.title("Actual vs Predicted Player Values")
        return fig

    @staticmethod
    def generate_mne_report(df, y_test, predictions, mae, r2):
        """Creates a professional HTML report using MNE-Python."""
        report = Report(title="Football Player Value Prediction Report")
        
        # Add a description
        report.add_html(f"<h3>Model Metrics</h3><p>MAE: {mae}<br>R2 Score: {r2}</p>", title="Summary")
        
        # Add the plots we created
        fig_corr = Visualizer.plot_correlation(df)
        report.add_figure(fig_corr, title="Feature Correlation")
        
        fig_preds = Visualizer.plot_predictions(y_test, predictions)
        report.add_figure(fig_preds, title="Prediction Accuracy")
        
        # Save the report
        report.save("football_prediction_report.html", overwrite=True, open_browser=False)
        print("MNE Report generated: football_prediction_report.html")