# Dream11 Fantasy Cricket Team Predictor

## Overview

This project is a full-stack web application designed to help users create winning fantasy cricket teams for IPL matches on the Dream11 platform. It leverages a machine learning model to predict individual player performance and an optimization solver to select the best possible 11-player team based on a variety of constraints.

The application takes a standard Cricsheet-style match data file as input and outputs a recommended team, complete with a detailed breakdown of the budget, team rules, and the rationale behind each player's selection.

## Key Features

-   **ML-Based Performance Prediction**: A LightGBM model predicts the expected fantasy points for each player before the match begins.
-   **Optimal Team Selection**: A constraints solver finds the highest-scoring team that adheres to budget (≤ 100 credits), role composition, and team player limits.
-   **Model Explainability**: Each player recommendation is accompanied by a rationale derived from SHAP (SHapley Additive exPlanations), showing which features contributed most to their predicted score.
-   **Simple Web Interface**: A clean and easy-to-use web application built with Flask allows users to upload a match file and instantly view the results.

## Tech Stack

-   **Backend**: Python, Flask
-   **Machine Learning**: Pandas, NumPy, Scikit-learn, LightGBM, SHAP
-   **Optimization**: PuLP
-   **Frontend**: HTML, CSS

## How to Run Locally

This project is configured to run in a clean, isolated virtual environment.

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git](https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git)
    cd YOUR-REPOSITORY-NAME
    ```

2.  **Create a Virtual Environment**
    ```bash
    python3 -m venv venv
    ```

3.  **Activate the Environment**
    ```bash
    source venv/bin/activate
    ```
    *(On Windows, use `venv\Scripts\activate`)*

4.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Run the Web Application**
    ```bash
    python3 app.py
    ```

6.  **View the App**
    Open your web browser and navigate to `http://127.0.0.1:5000`.

## Project Structure
dream11-team-predictor/
├── model_artifacts/
│   ├── ProductUI_Model.pkl
├── outputs/
│   └── eval_summary.csv
│
├── Product_Selection_Camp_2025/
│   ├── Input_Matches_DATA/
│   │   └── ... (1000+ match JSON files)
│   ├── player_roles_by_season.csv
│   └── player_roles_global.csv
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── venv/
│
├── app.py                      # Main Flask web server
├── predictor.py                  # Core logic for prediction and team solving
├── model_trainer.py              # Script to train and save the ML model
├── feature_creator.py            # Logic for data aggregation and feature/credit creation
├── match_processor.py            # Logic to parse a single match JSON for ground truth points
├── generate_evaluation.py        # Script to generate the final eval_summary.csv
├── requirements.txt              # Project dependencies
├── README.md                     # This file
├── Model_README.md               # Details of the ML model
└── Challenges_USP_README.md      # Project challenges and unique selling points