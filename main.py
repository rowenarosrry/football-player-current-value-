from data.data_loader import DataLoader
from preprocessing.preprocessing import DataPreprocessor
from models.ml_models import FootballModel
from evaluation.evaluation import Evaluator
from utils.visualization import Visualizer

def main():
    # 1. Load Data
    loader = DataLoader("data/final_data.csv")
    df = loader.load_csv()

    # 2. Preprocess
    preprocessor = DataPreprocessor(df)
    df_cleaned = preprocessor.clean_data()
    X_train, X_test, y_train, y_test = preprocessor.split_data()

    # 3. Train Model
    trainer = FootballModel()
    trainer.train(X_train, y_train)

    # 4. Predict & Evaluate
    predictions = trainer.predict(X_test)
    Evaluator.show_metrics(y_test, predictions)

    # 5. Visualize & Generate Report
    mae, r2 = Evaluator.show_metrics(y_test, predictions)
    
    print("Generating MNE Report...")
    Visualizer.generate_mne_report(df_cleaned, y_test, predictions, mae, r2)

if __name__ == "__main__":
    main()
    