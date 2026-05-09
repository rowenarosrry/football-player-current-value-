import pandas as pd

class DataPreprocessor:
    """Class for cleaning and feature engineering."""
    def __init__(self, df):
        self.df = df.copy()

    def clean_data(self):
        """Removes unnecessary columns and rounds values."""
        # Dropping columns that don't affect prediction
        cols_to_drop = ['player', 'team', 'name', 'position']
        self.df = self.df.drop(columns=cols_to_drop)
        
        # Rounding age and height
        self.df['age'] = self.df['age'].round(0)
        self.df['height'] = self.df['height'].round(0)
        return self.df

    def split_data(self):
        """Splits data into features and target."""
        from sklearn.model_selection import train_test_split
        y = self.df["current_value"]
        X = self.df.drop(columns=["current_value"])
        return train_test_split(X, y, test_size=0.25, random_state=42)