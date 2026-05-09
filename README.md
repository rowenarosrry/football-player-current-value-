# Football Player Current Values Prediction

## Project Overview
This project is a decomposed and restructured version of a machine learning workflow originally found on Kaggle. The goal is to predict the market value of football players based on various performance and physical attributes using a Random Forest Regressor.

## Coursework Requirements Fulfilled
- **Modularity:** Code is broken down into a hierarchical folder system (data, preprocessing, models, evaluation, utils).
- **OOP & Abstraction:** The project is built using Python classes to demonstrate Object-Oriented Programming principles.
- **Codespaces Ready:** Includes a `requirements.txt` for easy environment setup.

## Folder Structure
- `data/`: Contains the `DataLoader` class and the dataset.
- `preprocessing/`: Contains the `DataPreprocessor` for cleaning and feature engineering.
- `models/`: Contains the `FootballModel` class for training the Random Forest.
- `evaluation/`: Contains the `Evaluator` class for performance metrics (MAE, R2).
- `utils/`: Contains the `Visualizer` class for data analysis plots.
- `main.py`: The entry point script to run the entire pipeline.

## How to Run in GitHub Codespaces
1. Open this repository in a **GitHub Codespace**.
2. Wait for the environment to initialize.
3. Install dependencies by running:
   ```bash
   pip install -r requirements.txt