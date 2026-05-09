import unittest
import numpy as np
from evaluation.evaluation import Evaluator

class TestEvaluation(unittest.TestCase):
    def setUp(self):
        """Set up dummy data for testing metrics."""
        self.y_true = np.array([100, 200, 300, 400])
        self.y_pred = np.array([110, 190, 310, 390])

    def test_metrics_output_types(self):
        """Check if MAE and R2 are returning numeric values."""
        mae, r2 = Evaluator.show_metrics(self.y_true, self.y_pred)
        
        # Verify that the outputs are floats (numbers)
        self.assertIsInstance(mae, float)
        self.assertIsInstance(r2, float)
        
    def test_r2_range(self):
        """R2 score should generally be <= 1."""
        _, r2 = Evaluator.show_metrics(self.y_true, self.y_pred)
        self.assertLessEqual(r2, 1.0)

if __name__ == '__main__':
    unittest.main()