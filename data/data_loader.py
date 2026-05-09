import pandas as pd

class DataLoader:
    """Class to handle data extraction."""
    def __init__(self, file_path):
        self.file_path = file_path

    def load_csv(self):
        """Loads the football dataset."""
        print(f"Loading data from {self.file_path}...")
        return pd.read_csv(self.file_path)