import pandas as pd
import numpy as np
import os
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pickle

# Import our data processing class from the previous step
from feature_creator import FeatureCreator

class ModelTrainer:
    def __init__(self, historical_df, roles_season_df, roles_global_df):
        self.historical_df = historical_df
        self.roles_season_df = roles_season_df
        self.roles_global_df = roles_global_df
        self.model = None
        self.features = []

    def create_features(self):
        """
        Creates a rich set of features from the historical data for model training.
        """
        print("Creating model features...")
        df = self.historical_df.copy()
        df = df.sort_values(by=['player_id', 'match_date'])

        # --- Rolling Fantasy Points Features ---
        grouped = df.groupby('player_id')['total_points']
        for w in [3, 5, 10]:
            df[f'fp_roll_mean_{w}'] = grouped.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            df[f'fp_roll_std_{w}'] = grouped.rolling(w, min_periods=1).std().reset_index(level=0, drop=True)
        
        # --- Expanding Features (Career Averages) ---
        df['career_fp_mean'] = grouped.expanding(1).mean().reset_index(level=0, drop=True)
        df['career_fp_std'] = grouped.expanding(1).std().reset_index(level=0, drop=True)
        
        # Shift features to prevent data leakage (use stats from *before* the current match)
        feature_cols = [col for col in df.columns if 'roll' in col or 'career' in col]
        df[feature_cols] = df.groupby('player_id')[feature_cols].shift(1)
        
        # Fill NaNs that result from shifting/rolling
        df.fillna(0, inplace=True)

        # --- Categorical Features ---
        df['season'] = df['match_date'].dt.year
        # We need a function to get roles for each row
        df['role'] = df.apply(lambda row: self._get_player_role(row['player_id'], row['season']), axis=1)

        # One-Hot Encode categorical features
        df = pd.get_dummies(df, columns=['role'], prefix='role')

        return df
        
    def _get_player_role(self, player_id, season):
        # Helper function to get roles (can be copied from FeatureCreator)
        seasonal_role = self.roles_season_df[(self.roles_season_df['player_id'] == player_id) & (self.roles_season_df['season'] == season)]
        if not seasonal_role.empty:
            return seasonal_role['role'].iloc[0]
        global_role = self.roles_global_df[self.roles_global_df['player_id'] == player_id]
        if not global_role.empty:
            return global_role['role'].iloc[0]
        return 'BAT'

    def train(self):
        """
        Trains the LightGBM model using a time-based split.
        """
        model_df = self.create_features()
        
        # Define features (X) and target (y)
        self.features = [col for col in model_df.columns if 'roll' in col or 'career' in col or 'role_' in col]
        target = 'total_points'

        X = model_df[self.features]
        y = model_df[target]

        # --- Time-Aware Validation Split ---
        # Train on data before 2024, validate on 2024 data.
        # Note: Your dataset might have different years, adjust VALIDATION_YEAR if needed.
        VALIDATION_YEAR = 2024 
        train_df = model_df[model_df['season'] < VALIDATION_YEAR]
        val_df = model_df[model_df['season'] == VALIDATION_YEAR]

        if val_df.empty:
            print(f"Warning: No data found for validation year {VALIDATION_YEAR}. Using a random split as fallback.")
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        else:
            X_train, y_train = train_df[self.features], train_df[target]
            X_val, y_val = val_df[self.features], val_df[target]
        
        print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples.")

        # --- Model Training ---
        lgb_params = {
            'objective': 'regression_l1', # MAE
            'metric': 'mae',
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 1,
            'verbose': -1,
            'n_jobs': -1,
            'seed': 42
        }

        self.model = lgb.LGBMRegressor(**lgb_params)

        self.model.fit(X_train, y_train,
                       eval_set=[(X_val, y_val)],
                       eval_metric='mae',
                       callbacks=[lgb.early_stopping(100, verbose=False)])

        # --- Evaluation ---
        preds = self.model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        print(f"\nValidation Mean Absolute Error (MAE): {mae:.2f} fantasy points")

    def save_model(self, path='model_artifacts'):
        """
        Saves the trained model and feature list to the specified path.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call .train() first.")
        
        os.makedirs(path, exist_ok=True)
        file_path = os.path.join(path, 'ProductUI_Model.pkl')

        # We save the model and the list of feature columns together
        model_payload = {
            'model': self.model,
            'features': self.features
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_payload, f)
        
        print(f"Model saved successfully to {file_path}")


if __name__ == '__main__':
    # --- Configuration ---
    BASE_DIR = 'Product_Selection_Camp_2025'
    DATA_DIR = os.path.join(BASE_DIR, 'Input_Matches_DATA')
    ROLES_SEASON_PATH = os.path.join(BASE_DIR, 'player_roles_by_season.csv')
    ROLES_GLOBAL_PATH = os.path.join(BASE_DIR, 'player_roles_global.csv')

    # 1. Load data using our feature creator
    # This might take a minute as it processes all JSONs
    creator = FeatureCreator(DATA_DIR, ROLES_SEASON_PATH, ROLES_GLOBAL_PATH)
    
    # 2. Initialize and run the trainer
    trainer = ModelTrainer(creator.historical_df, creator.roles_season_df, creator.roles_global_df)
    trainer.train()

    # 3. Save the final model artifact
    trainer.save_model()