import pandas as pd
import os
import pickle
from pulp import LpProblem, LpMaximize, LpVariable, lpSum, PULP_CBC_CMD
import shap # Import the SHAP library
import json

from feature_creator import FeatureCreator

class Predictor:
    """
    Encapsulates the entire pipeline from match data to final team recommendation.
    """
    def __init__(self, model_path='model_artifacts/ProductUI_Model.pkl'):
        print("Initializing the predictor...")
        
        with open(model_path, 'rb') as f:
            model_payload = pickle.load(f)
            self.model = model_payload['model']
            self.model_features = model_payload['features']
        print("Model loaded successfully.")
        
        # --- NEW: Initialize SHAP Explainer ---
        # We create the explainer once and reuse it for performance.
        self.explainer = shap.TreeExplainer(self.model)
        print("SHAP explainer initialized.")

        base_dir = 'Product_Selection_Camp_2025'
        data_dir = os.path.join(base_dir, 'Input_Matches_DATA')
        roles_season_path = os.path.join(base_dir, 'player_roles_by_season.csv')
        roles_global_path = os.path.join(base_dir, 'player_roles_global.csv')
        
        self.feature_creator = FeatureCreator(data_dir, roles_season_path, roles_global_path)
        print("FeatureCreator initialized.")

    def _create_inference_features(self, target_player_ids, target_date):
        """
        Generates the features for the squads of an upcoming match.
        """
        past_df = self.feature_creator.historical_df[self.feature_creator.historical_df['match_date'] < target_date].copy()
        if past_df.empty:
            return pd.DataFrame(0, index=target_player_ids, columns=self.model_features)

        latest_stats = past_df.groupby('player_id').last()
        inference_df = pd.DataFrame(index=target_player_ids)
        inference_df = inference_df.join(latest_stats)

        season = target_date.year
        inference_df['role'] = inference_df.index.map(lambda pid: self.feature_creator.get_player_role(pid, season))
        inference_df = pd.get_dummies(inference_df, columns=['role'], prefix='role')
        
        # --- FIX IS HERE ---
        # Instead of filling NaNs on the whole dataframe, we will select
        # only the columns the model needs, and then fill NaNs.
        
        # Ensure all required model features are present, adding any that are missing
        for col in self.model_features:
            if col not in inference_df.columns:
                inference_df[col] = 0
        
        # Select only the feature columns and then fill any remaining NaNs
        final_features_df = inference_df[self.model_features].fillna(0)
        
        return final_features_df

    def predict_fantasy_points(self, target_match_json_path):
        """
        Predicts fantasy points and returns both predictions and the features used.
        """
        credits_df = self.feature_creator.calculate_credits_for_match(target_match_json_path)
        
        with open(target_match_json_path, 'r') as f:
            match_info = json.load(f)['info']
        target_date = pd.to_datetime(match_info['dates'][0])
        target_player_ids = credits_df['player_id'].tolist()
        
        features_df = self._create_inference_features(target_player_ids, target_date)
        
        predictions = self.model.predict(features_df)
        credits_df['predicted_fp'] = predictions
        
        player_id_map = {name: pid for name, pid in match_info['registry']['people'].items()}
        team1, team2 = match_info['teams']
        team1_players = {player_id_map.get(name) for name in match_info['players'][team1]}
        credits_df['team'] = credits_df['player_id'].apply(lambda pid: team1 if pid in team1_players else team2)

        # --- MODIFIED: Return both the predictions and the features ---
        return credits_df, features_df

    def solve_for_best_xi(self, players_df, objective_col='predicted_fp'):
        """
        Uses PuLP to select the optimal 11 players based on constraints.
        Now accepts an 'objective_col' to maximize either predicted or actual points.
        """
        players = players_df.set_index('player_id')
        player_ids = players.index.tolist()

        prob = LpProblem("FantasyTeamOptimization", LpMaximize)
        player_vars = LpVariable.dicts("Player", player_ids, 0, 1, 'Binary')
        
        # --- MODIFIED: Use the objective_col parameter ---
        prob += lpSum(
            players.loc[i, objective_col] * player_vars[i] -
            0.001 * players.loc[i, 'credits'] * player_vars[i] +
            0.0001 * (1 if players.loc[i, 'role'] == 'AR' else 0) * player_vars[i]
            for i in player_ids
        )

        prob += lpSum([player_vars[i] for i in player_ids]) == 11
        prob += lpSum([players.loc[i, 'credits'] * player_vars[i] for i in player_ids]) <= 100
        
        for role, min_val, max_val in [('WK', 1, 4), ('BAT', 3, 6), ('AR', 1, 4), ('BOWL', 3, 6)]:
            prob += lpSum([player_vars[i] for i in player_ids if players.loc[i, 'role'] == role]) >= min_val
            prob += lpSum([player_vars[i] for i in player_ids if players.loc[i, 'role'] == role]) <= max_val
            
        for team in players['team'].unique():
            prob += lpSum([player_vars[i] for i in player_ids if players.loc[i, 'team'] == team]) <= 7
            prob += lpSum([player_vars[i] for i in player_ids if players.loc[i, 'team'] == team]) >= 1

        prob.solve(PULP_CBC_CMD(msg=0))
        
        selected_ids = [i for i in player_ids if player_vars[i].varValue == 1]
        return players.loc[selected_ids].reset_index()

    def generate_recommendation(self, target_match_json_path):
        """
        Runs the full pipeline, including SHAP explanations, and returns the final team.
        """
        print(f"\nGenerating recommendation for {os.path.basename(target_match_json_path)}...")
        
        all_players_predictions, features_df = self.predict_fantasy_points(target_match_json_path)
        
        # --- MODIFIED: Explicitly pass the objective column ---
        recommended_xi = self.solve_for_best_xi(all_players_predictions, objective_col='predicted_fp')
        
        selected_features_df = features_df.loc[recommended_xi['player_id']]
        shap_values = self.explainer.shap_values(selected_features_df)
        
        rationales = []
        for i, player_id in enumerate(recommended_xi['player_id']):
            shap_series = pd.Series(shap_values[i], index=selected_features_df.columns)
            top_features = shap_series.abs().nlargest(3).index
            summary_parts = []
            for feature in top_features:
                val = shap_series[feature]
                summary_parts.append(f"{feature} ({val:+.1f} pts)")
            rationales.append(" | ".join(summary_parts))

        recommended_xi['rationale'] = rationales
        
        return recommended_xi.sort_values(by=['role', 'predicted_fp'], ascending=[True, False])

if __name__ == '__main__':
    predictor = Predictor()
    last_match_date = predictor.feature_creator.historical_df['match_date'].max()
    last_match_id = predictor.feature_creator.historical_df[predictor.feature_creator.historical_df['match_date'] == last_match_date]['match_id'].iloc[0]
    target_match_path = os.path.join('Product_Selection_Camp_2025/Input_Matches_DATA', f"{last_match_id}.json")

    final_team = predictor.generate_recommendation(target_match_path)

    print("\n--- Recommended XI ---")
    # Display the new rationale column
    print(final_team[['player_name', 'role', 'credits', 'predicted_fp', 'rationale']].to_string())