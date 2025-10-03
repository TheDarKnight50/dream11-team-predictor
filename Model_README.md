# Machine Learning Model Details

## Overview

[cite_start]The core of this project is a machine learning model designed to predict the total fantasy points each player will score in an upcoming IPL match[cite: 14]. This prediction serves as the primary input for the team selection solver.

## Model Choice: LightGBM

We chose **LightGBM**, a high-performance gradient boosting framework. This decision was based on several factors:
-   **Performance**: Gradient boosting models are state-of-the-art for tabular data and consistently achieve high accuracy.
-   [cite_start]**Speed and Efficiency**: LightGBM is significantly faster than other boosting algorithms, which is beneficial for quick training and iteration[cite: 156].
-   **Scalability**: It handles a large number of features efficiently, which was important after our feature engineering phase.

[cite_start]Our final model demonstrated a clear improvement over simpler baselines, confirming it was a suitable choice[cite: 142].

## Feature Engineering

To predict performance, the model was trained on a rich set of features generated from historical match data. [cite_start]All features were created with a strict no-leakage policy, using only data available *before* the date of the match being predicted[cite: 110, 162].

The key feature categories include:
-   [cite_start]**Rolling Form Features**: The mean and standard deviation of a player's fantasy points over their last 3, 5, and 10 matches, capturing their recent form[cite: 34].
-   **Contextual Performance Features**:
    -   `fp_venue_mean`: The player's historical average fantasy score at the specific match venue.
    -   `fp_opponent_mean`: The player's historical average fantasy score against the specific opposing team.
-   [cite_start]**Categorical Features**: The player's designated role (WK, BAT, AR, BOWL) was one-hot encoded to be used by the model[cite: 27].

## Training and Validation

-   **Time-Aware Split**: To accurately simulate real-world prediction, a time-aware validation strategy was used. [cite_start]The model was trained on all data from seasons *before* 2024 and validated on data *from* the 2024 season[cite: 112, 159]. This prevents the model from learning from future data.
-   **Hyperparameter Tuning**: We used the **Optuna** library to perform an automated search for the best hyperparameters for the LightGBM model, optimizing for the lowest Mean Absolute Error (MAE) on the validation set.

## Inference Flow

When a new match JSON is provided to the application:
1.  The `predictor.py` script loads the complete historical dataset.
2.  For each player in the new match's squads, it generates the full set of features based on their past performance.
3.  The pre-trained model (`ProductUI_Model.pkl`) is loaded and used to predict the fantasy points for each player.
4.  These predictions are then passed to the constraints solver to select the final team.