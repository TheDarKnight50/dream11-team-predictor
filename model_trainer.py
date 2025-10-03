import pandas as pd
import numpy as np
import os
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import pickle
import re # Import the regular expression library
import optuna

from feature_creator import FeatureCreator

class ModelTrainer:
    def __init__(self, historical_df, roles_season_df, roles_global_df):
        self.historical_df = historical_df
        self.roles_season_df = roles_season_df
        self.roles_global_df = roles_global_df
        self.model = None
        self.features = []

    def create_features(self):
        # This is the updated method from the previous step
        print("Creating advanced model features...")
        df = self.historical_df.copy()
        df = df.sort_values(by=['player_id', 'match_date'])
        
        grouped_player = df.groupby('player_id')['total_points']
        for w in [3, 5, 10]:
            df[f'fp_roll_mean_{w}'] = grouped_player.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            df[f'fp_roll_std_{w}'] = grouped_player.rolling(w, min_periods=1).std().reset_index(level=0, drop=True)
        
        grouped_venue = df.groupby(['player_id', 'venue'])['total_points']
        df['fp_venue_mean'] = grouped_venue.expanding(1).mean().reset_index(level=[0,1], drop=True)

        grouped_opponent = df.groupby(['player_id', 'opponent'])['total_points']
        df['fp_opponent_mean'] = grouped_opponent.expanding(1).mean().reset_index(level=[0,1], drop=True)
        
        feature_cols = [col for col in df.columns if 'roll' in col or 'mean' in col or 'std' in col]
        df[feature_cols] = df.groupby('player_id')[feature_cols].shift(1)
        df.fillna(0, inplace=True)

        df['season'] = df['match_date'].dt.year
        df['role'] = df.apply(lambda row: self._get_player_role(row['player_id'], row['season']), axis=1)

        top_venues = df['venue'].value_counts().nlargest(20).index
        df['venue'] = df['venue'].where(df['venue'].isin(top_venues), 'Other')

        top_opponents = df['opponent'].value_counts().nlargest(20).index
        df['opponent'] = df['opponent'].where(df['opponent'].isin(top_opponents), 'Other')
        
        df = pd.get_dummies(df, columns=['role', 'venue', 'opponent'], prefix=['role', 'venue', 'opp'])

        return df
        
    def _get_player_role(self, player_id, season):
        seasonal_role = self.roles_season_df[(self.roles_season_df['player_id'] == player_id) & (self.roles_season_df['season'] == season)]
        if not seasonal_role.empty:
            return seasonal_role['role'].iloc[0]
        global_role = self.roles_global_df[self.roles_global_df['player_id'] == player_id]
        if not global_role.empty:
            return global_role['role'].iloc[0]
        return 'BAT'

    def tune_and_train(self):
        """
        Uses Optuna to find the best hyperparameters and then trains the final model.
        """
        model_df = self.create_features()
        
        # --- FIX: Clean the column names before training ---
        # LightGBM does not like special characters in feature names
        original_columns = model_df.columns.tolist()
        cleaned_columns = [re.sub(r'[^A-Za-z0-9_]+', '', col) for col in original_columns]
        model_df.columns = cleaned_columns
        # ---------------------------------------------------
        
        self.features = [col for col in model_df.columns if any(p in col for p in ['roll', 'mean', 'std', 'role_', 'venue_', 'opp_'])]
        target = 'total_points'

        VALIDATION_YEAR = 2024
        train_df = model_df[model_df['season'] < VALIDATION_YEAR]
        val_df = model_df[model_df['season'] == VALIDATION_YEAR]
        
        X_train, y_train = train_df[self.features], train_df[target]
        X_val, y_val = val_df[self.features], val_df[target]
        
        print(f"Tuning on {len(X_train)} samples, validating on {len(X_val)} samples.")

        def objective(trial):
            params = {
                'objective': 'regression_l1', 'metric': 'mae', 'n_estimators': 1000,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'max_depth': trial.suggest_int('max_depth', -1, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'verbose': -1, 'n_jobs': -1, 'seed': 42
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            preds = model.predict(X_val)
            return mean_absolute_error(y_val, preds)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=20)

        print("\nBest trial found:")
        print(f"  Validation MAE: {study.best_value}")
        print("  Best Params: ")
        for key, value in study.best_params.items():
            print(f"    {key}: {value}")

        # Train final model with best params and save it
        final_params = study.best_params
        final_params['n_estimators'] = 1000 # Use a high number and let early stopping find the best
        self.model = lgb.LGBMRegressor(**final_params)
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                       callbacks=[lgb.early_stopping(50, verbose=True)])
        
    def save_model(self, path='model_artifacts'):
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call .train() first.")
        os.makedirs(path, exist_ok=True)
        file_path = os.path.join(path, 'ProductUI_Model.pkl')
        model_payload = {'model': self.model, 'features': self.features}
        with open(file_path, 'wb') as f:
            pickle.dump(model_payload, f)
        print(f"\nModel saved successfully to {file_path}")

if __name__ == '__main__':
    BASE_DIR = 'Product_Selection_Camp_2025'
    DATA_DIR = os.path.join(BASE_DIR, 'Input_Matches_DATA')
    ROLES_SEASON_PATH = os.path.join(BASE_DIR, 'player_roles_by_season.csv')
    ROLES_GLOBAL_PATH = os.path.join(BASE_DIR, 'player_roles_global.csv')

    creator = FeatureCreator(DATA_DIR, ROLES_SEASON_PATH, ROLES_GLOBAL_PATH)
    trainer = ModelTrainer(creator.historical_df, creator.roles_season_df, creator.roles_global_df)
    trainer.tune_and_train()
    trainer.save_model()