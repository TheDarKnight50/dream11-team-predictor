import pandas as pd
import os
import pickle
from pulp import LpProblem, LpMaximize, LpVariable, lpSum, PULP_CBC_CMD
import json

from feature_creator import FeatureCreator

class Predictor:
    """
    Encapsulates the entire pipeline from match data to final team recommendation.
    """
    def __init__(self, model_path='model_artifacts/ProductUI_Model.pkl'):
        print("Initializing the predictor...")
        
        # --- 1. Load the trained model and feature list ---
        with open(model_path, 'rb') as f:
            model_payload = pickle.load(f)
            self.model = model_payload['model']
            self.model_features = model_payload['features']
        print("Model loaded successfully.")

        # --- 2. Initialize the data and feature creator ---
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
        
        inference_df.fillna(0, inplace=True)
        
        for col in self.model_features:
            if col not in inference_df.columns:
                inference_df[col] = 0
        
        return inference_df[self.model_features]

    def predict_fantasy_points(self, target_match_json_path):
        """
        Predicts fantasy points for all players in a given match.
        """
        credits_df = self.feature_creator.calculate_credits_for_match(target_match_json_path)
        
        with open(target_match_json_path, 'r') as f:
            match_info = json.load(f)['info']
        target_date = pd.to_datetime(match_info['dates'][0])
        target_player_ids = credits_df['player_id'].tolist()
        
        features_df = self._create_inference_features(target_player_ids, target_date)
        
        predictions = self.model.predict(features_df)
        credits_df['predicted_fp'] = predictions
        
        # --- FIX IS HERE ---
        # Create the player_id_map from the target match's own registry
        player_id_map = {name: pid for name, pid in match_info['registry']['people'].items()}
        
        # Now, use this local map to assign teams
        team1, team2 = match_info['teams']
        team1_players = {player_id_map.get(name) for name in match_info['players'][team1]}
        
        credits_df['team'] = credits_df['player_id'].apply(lambda pid: team1 if pid in team1_players else team2)

        return credits_df

    def solve_for_best_xi(self, players_df):
        """
        Uses PuLP to select the optimal 11 players based on constraints.
        """
        players = players_df.set_index('player_id')
        player_ids = players.index.tolist()

        prob = LpProblem("FantasyTeamOptimization", LpMaximize)
        player_vars = LpVariable.dicts("Player", player_ids, 0, 1, 'Binary')
        
        prob += lpSum(
            players.loc[i, 'predicted_fp'] * player_vars[i] -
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

        # Solve the problem without showing console output from the solver
        prob.solve(PULP_CBC_CMD(msg=0))
        
        selected_ids = [i for i in player_ids if player_vars[i].varValue == 1]
        return players.loc[selected_ids].reset_index()

    def generate_recommendation(self, target_match_json_path):
        """
        Runs the full pipeline and returns the final recommended team.
        """
        print(f"\nGenerating recommendation for {os.path.basename(target_match_json_path)}...")
        all_players_predictions = self.predict_fantasy_points(target_match_json_path)
        recommended_xi = self.solve_for_best_xi(all_players_predictions)
        
        return recommended_xi.sort_values(by=['role', 'predicted_fp'], ascending=[True, False])


if __name__ == '__main__':
    predictor = Predictor()

    last_match_date = predictor.feature_creator.historical_df['match_date'].max()
    last_match_id = predictor.feature_creator.historical_df[predictor.feature_creator.historical_df['match_date'] == last_match_date]['match_id'].iloc[0]
    target_match_path = os.path.join('Product_Selection_Camp_2025/Input_Matches_DATA', f"{last_match_id}.json")

    final_team = predictor.generate_recommendation(target_match_path)

    print("\n--- Recommended XI ---")
    print(final_team[['player_name', 'team', 'role', 'credits', 'predicted_fp']].to_string(index=False))
    
    print("\n--- Team Stats ---")
    total_credits = final_team['credits'].sum()
    total_predicted_fp = final_team['predicted_fp'].sum()
    role_counts = final_team['role'].value_counts()
    team_counts = final_team['team'].value_counts()

    print(f"Total Credits: {total_credits:.2f} / 100")
    print(f"Total Predicted Points: {total_predicted_fp:.2f}")
    print("\nRole Distribution:")
    print(role_counts.to_string())
    print("\nTeam Distribution:")
    print(team_counts.to_string())