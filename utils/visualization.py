import matplotlib.pyplot as plt
import seaborn as sns

class Visualizer:
    """Utility class for generating plots."""
    @staticmethod
    def plot_correlation(df):
        plt.figure(figsize=(12,12))
        sns.heatmap(df.corr(), annot=True, cmap="viridis")
        plt.title("Correlation Heatmap")
        plt.show()

    @staticmethod
    def plot_position_counts(df):
        sns.countplot(x="position_encoded", data=df)
        plt.title("Player Positions Distribution")
        plt.show()