import pandas as pd
import numpy as np
import os
import json
from tqdm import tqdm
from match_processor import MatchProcessor

class FeatureCreator:
    def __init__(self, data_dir, roles_season_path, roles_global_path):
        self.data_dir = data_dir
        self.roles_season_df = pd.read_csv(roles_season_path)
        self.roles_global_df = pd.read_csv(roles_global_path)
        self.historical_df = self._process_all_matches()

    def _process_all_matches(self):
        """
        Uses MatchProcessor to process all JSON files and aggregate the results.
        (Updated to include venue and opponent)
        """
        all_match_files = [f for f in os.listdir(self.data_dir) if f.endswith('.json')]
        all_match_dfs = []

        print("Processing all historical match files (with extra info)...")
        for match_file in tqdm(all_match_files):
            file_path = os.path.join(self.data_dir, match_file)
            try:
                with open(file_path, 'r') as f:
                    info = json.load(f)['info']
                    if 'dates' not in info or not info['dates']: continue
                    
                    match_date = pd.to_datetime(info['dates'][0])
                    venue = info.get('venue', 'Unknown Venue')
                    teams = info['teams']
                    
                    # Create opponent mapping
                    opponent_map = {teams[0]: teams[1], teams[1]: teams[0]}
                    
                    # Create player-to-team mapping for this match
                    player_team_map = {}
                    for team in teams:
                        for player_name in info['players'][team]:
                            player_id = info['registry']['people'].get(player_name)
                            if player_id:
                                player_team_map[player_id] = team

                processor = MatchProcessor(file_path)
                match_df = processor.calculate_fantasy_points()
                match_df['match_date'] = match_date
                match_df['venue'] = venue
                
                # Add team and opponent columns
                match_df['team'] = match_df['player_id'].map(player_team_map)
                match_df['opponent'] = match_df['team'].map(opponent_map)
                
                all_match_dfs.append(match_df)
            except Exception as e:
                print(f"Warning: Could not process file {match_file}. Error: {e}")

        if not all_match_dfs:
            raise FileNotFoundError("No valid match JSON files could be processed.")
        
        full_df = pd.concat(all_match_dfs, ignore_index=True)
        full_df = full_df.sort_values(by='match_date').reset_index(drop=True)
        return full_df

    def get_player_role(self, player_id, season):
        seasonal_role = self.roles_season_df[(self.roles_season_df['player_id'] == player_id) & (self.roles_season_df['season'] == season)]
        if not seasonal_role.empty:
            return seasonal_role['role'].iloc[0]
        global_role = self.roles_global_df[self.roles_global_df['player_id'] == player_id]
        if not global_role.empty:
            return global_role['role'].iloc[0]
        return 'BAT'

    def calculate_credits_for_match(self, target_match_json_path):
        with open(target_match_json_path, 'r') as f:
            match_info = json.load(f)['info']
        target_date = pd.to_datetime(match_info['dates'][0])
        season = target_date.year
        target_teams = match_info['teams']
        player_registry = match_info['registry']['people']
        id_to_name_map = {pid: name for name, pid in player_registry.items()}
        squad_players = match_info['players']
        all_player_names = squad_players[target_teams[0]] + squad_players[target_teams[1]]
        target_player_ids = {player_registry[name] for name in all_player_names if name in player_registry}
        past_df = self.historical_df[self.historical_df['match_date'] < target_date].copy()

        if past_df.empty:
            latest_stats = pd.DataFrame()
        else:
            grouped = past_df.groupby('player_id')['total_points']
            rolling_mean = grouped.rolling(10, min_periods=1).mean()
            rolling_std = grouped.rolling(10, min_periods=1).std()
            past_df['mu_fp_10'] = rolling_mean.reset_index(level=0, drop=True)
            past_df['std_fp_10'] = rolling_std.reset_index(level=0, drop=True)
            
            # --- FIX for FutureWarning ---
            # Instead of inplace=True on a slice, we assign it back.
            past_df['std_fp_10'] = past_df['std_fp_10'].fillna(0)

            latest_stats = past_df.groupby('player_id').last()
            appearance_counts = past_df['player_id'].value_counts().rename('appearances')
            latest_stats = latest_stats.join(appearance_counts)
            latest_stats['appearances'] = latest_stats['appearances'].fillna(0)
            latest_stats['composite_score'] = 0.7 * latest_stats['mu_fp_10'] + 0.3 * (latest_stats['mu_fp_10'] - latest_stats['std_fp_10'])
        
        if not latest_stats.empty:
            latest_stats['role'] = latest_stats.index.map(lambda pid: self.get_player_role(pid, season))

        experienced_players = latest_stats[latest_stats['appearances'] >= 10] if not latest_stats.empty else pd.DataFrame()
        role_percentiles = {}
        role_median_credits = {}
        for role in ['WK', 'BAT', 'AR', 'BOWL']:
            role_subset = experienced_players[experienced_players['role'] == role] if not experienced_players.empty else pd.DataFrame()
            if not role_subset.empty:
                p90, p70, p30 = role_subset['composite_score'].quantile([0.9, 0.7, 0.3])
                role_percentiles[role] = {'p90': p90, 'p70': p70, 'p30': p30}
                temp_credits = role_subset['composite_score'].apply(
                    lambda x: self._interpolate_credits(x, role, role_percentiles.get(role))
                )
                role_median_credits[role] = temp_credits.median()
            else:
                role_median_credits[role] = 7.5
                
        final_credits = []
        for pid in target_player_ids:
            player_role = self.get_player_role(pid, season)
            if pid in latest_stats.index and latest_stats.loc[pid, 'appearances'] >= 10:
                score = latest_stats.loc[pid, 'composite_score']
                credits = self._interpolate_credits(score, player_role, role_percentiles.get(player_role))
            else:
                credits = role_median_credits.get(player_role, 7.5)
            final_credits.append({
                'player_id': pid,
                'player_name': id_to_name_map.get(pid, 'Unknown Player'),
                'role': player_role,
                'credits': np.clip(round(credits, 2), 4.0, 11.0)
            })
        return pd.DataFrame(final_credits)

    def _interpolate_credits(self, score, role, percentiles):
        if percentiles is None or pd.isna(percentiles.get('p90')):
            return 8.0
        p90, p70, p30 = percentiles['p90'], percentiles['p70'], percentiles['p30']
        epsilon = 1e-6
        if score >= p90:
            pos = (score - p90) / ((p90 * 1.2) - p90 + epsilon)
            return 10.5 + min(pos, 1.0) * (11.0 - 10.5)
        elif score >= p70:
            pos = (score - p70) / (p90 - p70 + epsilon)
            return 9.0 + pos * (10.0 - 9.0)
        elif score >= p30:
            pos = (score - p30) / (p70 - p30 + epsilon)
            return 7.0 + pos * (8.5 - 7.0)
        else:
            pos = score / (p30 + epsilon)
            return 4.0 + min(pos, 1.0) * (6.5 - 4.0)

if __name__ == '__main__':
    BASE_DIR = 'Product_Selection_Camp_2025'
    DATA_DIR = os.path.join(BASE_DIR, 'Input_Matches_DATA')
    ROLES_SEASON_PATH = os.path.join(BASE_DIR, 'player_roles_by_season.csv')
    ROLES_GLOBAL_PATH = os.path.join(BASE_DIR, 'player_roles_global.csv')

    creator = FeatureCreator(DATA_DIR, ROLES_SEASON_PATH, ROLES_GLOBAL_PATH)

    print("\nFull historical data processed.")
    print(f"Total matches: {creator.historical_df['match_id'].nunique()}")
    print(f"Total player performances recorded: {len(creator.historical_df)}")

    last_match_date = creator.historical_df['match_date'].max()
    last_match_id = creator.historical_df[creator.historical_df['match_date'] == last_match_date]['match_id'].iloc[0]
    
    target_match_path = os.path.join(DATA_DIR, f"{last_match_id}.json")
    
    print(f"\nCalculating credits for simulated upcoming match: {os.path.basename(target_match_path)}")
    
    credits_df = creator.calculate_credits_for_match(target_match_path)
    
    print("\n--- Calculated Credits for Squad Players ---")
    print(credits_df.sort_values(by='credits', ascending=False).to_string())