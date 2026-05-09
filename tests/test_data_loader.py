import unittest
import pandas as pd
from data.data_loader import DataLoader

class TestDataLoader(unittest.TestCase):
    def test_csv_loading(self):
        # Test if the loader returns a DataFrame
        loader = DataLoader("data/final_data.csv")
        df = loader.load_csv()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)

if __name__ == '__main__':
    unittest.main()