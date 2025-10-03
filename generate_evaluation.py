import pandas as pd
import os
import json
from tqdm import tqdm
from predictor import Predictor
from match_processor import MatchProcessor

def generate_evaluation_summary():
    """
    Generates the eval_summary.csv file by comparing Predicted XI vs Dream XI
    for a set of validation matches.
    """
    print("Initializing predictor to generate evaluation summary...")
    predictor = Predictor()
    
    # --- 1. Select matches to evaluate on (e.g., the 2024 season) ---
    VALIDATION_YEAR = 2024
    historical_df = predictor.feature_creator.historical_df
    validation_matches = historical_df[historical_df['match_date'].dt.year == VALIDATION_YEAR]['match_id'].unique()
    
    if len(validation_matches) == 0:
        print(f"No matches found for validation year {VALIDATION_YEAR}. Using last 20 matches as fallback.")
        validation_matches = historical_df['match_id'].unique()[-20:]

    evaluation_results = []
    
    print(f"Generating evaluation for {len(validation_matches)} matches...")
    for match_id in tqdm(validation_matches):
        match_path = os.path.join('Product_Selection_Camp_2025/Input_Matches_DATA', f"{match_id}.json")
        
        # --- 2. Get Predicted XI ---
        predicted_xi_df = predictor.generate_recommendation(match_path)
        
        # --- 3. Get Ground Truth (Actual Points) for all players ---
        processor = MatchProcessor(match_path)
        ground_truth_df = processor.calculate_fantasy_points()
        
        # --- 4. Get Dream XI (Optimal team based on actual points) ---
        # We need to combine ground truth points with credits and roles
        credits_df, _ = predictor.predict_fantasy_points(match_path)
        
        # Merge ground truth points into the dataframe that has credits, roles, teams
        dream_xi_input_df = credits_df.merge(ground_truth_df[['player_id', 'total_points']], on='player_id', how='left').fillna(0)

        # Now solve for the best team using the 'total_points' (actuals) column
        dream_xi_df = predictor.solve_for_best_xi(dream_xi_input_df, objective_col='total_points')
        
        # --- 5. Calculate Metrics ---
        # Get actual points for the players in the predicted team
        predicted_xi_actual_points = predicted_xi_df.merge(ground_truth_df[['player_id', 'total_points']], on='player_id')['total_points'].sum()
        dream_xi_total_points = dream_xi_df['total_points'].sum()
        ae_team_total = abs(dream_xi_total_points - predicted_xi_actual_points)
        
        # --- 6. Format data for the CSV row ---
        with open(match_path, 'r') as f:
            info = json.load(f)['info']
        
        # Sort by points and get names
        predicted_xi_df = predicted_xi_df.sort_values(by='predicted_fp', ascending=False)
        dream_xi_df = dream_xi_df.sort_values(by='total_points', ascending=False)

        row = {
            'match_id': match_id,
            'match_date': info['dates'][0],
            'team1': info['teams'][0],
            'team2': info['teams'][1],
            'predicted_xi': ', '.join(predicted_xi_df['player_name'].tolist()),
            'dream_xi': ', '.join(dream_xi_df['player_name'].tolist()),
            'predicted_points_per_player': ', '.join(map(str, predicted_xi_df['predicted_fp'].round(2).tolist())),
            'ae_team_total': round(ae_team_total, 2)
        }
        evaluation_results.append(row)

    # --- 7. Create and save the final CSV ---
    summary_df = pd.DataFrame(evaluation_results)
    os.makedirs('outputs', exist_ok=True)
    output_path = 'outputs/eval_summary.csv'
    summary_df.to_csv(output_path, index=False)
    
    print(f"\nEvaluation summary saved successfully to {output_path}")
    print(f"Mean Absolute Error (Team Total) across validation set: {summary_df['ae_team_total'].mean():.2f}")


if __name__ == '__main__':
    generate_evaluation_summary()