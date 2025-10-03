import json
import os
import pandas as pd
from collections import defaultdict

class MatchProcessor:
    """
    Processes a single Cricsheet-style JSON match file to calculate Dream11 fantasy points.
    """
    
    def __init__(self, match_file_path):
        """
        Initializes the processor with the path to a match JSON file.
        """
        self.match_file_path = match_file_path
        with open(self.match_file_path, 'r') as f:
            self.data = json.load(f)
        
        # Extract basic match info
        self.match_id = os.path.splitext(os.path.basename(match_file_path))[0]
        self.teams = self.data['info']['teams']
        self.player_id_map = {name: pid for name, pid in self.data['info']['registry']['people'].items()}
        self.player_name_map = {pid: name for name, pid in self.player_id_map.items()}
        
        # Initialize data structures to hold player stats for the match
        self.player_stats = defaultdict(lambda: defaultdict(int))

    def _get_player_id(self, name):
        return self.player_id_map.get(name)

    def process_deliveries(self):
        """
        Iterates through all deliveries in the match to accumulate raw player stats.
        """
        for inning_data in self.data['innings']:
            for over in inning_data['overs']:
                # Maiden over check requires tracking runs per over per bowler
                bowler_id_for_over = self._get_player_id(over['deliveries'][0]['bowler'])
                runs_in_over_conceded = 0
                
                for delivery in over['deliveries']:
                    batter_id = self._get_player_id(delivery['batter'])
                    bowler_id = self._get_player_id(delivery['bowler'])

                    # --- Batting Stats ---
                    runs_scored = delivery['runs']['batter']
                    self.player_stats[batter_id]['runs'] += runs_scored
                    if delivery['runs']['batter'] == 4:
                        self.player_stats[batter_id]['fours'] += 1
                    if delivery['runs']['batter'] == 6:
                        self.player_stats[batter_id]['sixes'] += 1
                    
                    is_wide = delivery.get('extras', {}).get('wides', 0) > 0
                    if not is_wide:
                        self.player_stats[batter_id]['balls_faced'] += 1

                    # --- Bowling Stats ---
                    is_noball = delivery.get('extras', {}).get('noballs', 0) > 0
                    if not is_wide and not is_noball:
                        self.player_stats[bowler_id]['legal_balls_bowled'] += 1

                    runs_conceded = delivery['runs']['batter'] + \
                                    delivery.get('extras', {}).get('wides', 0) + \
                                    delivery.get('extras', {}).get('noballs', 0)
                    self.player_stats[bowler_id]['runs_conceded'] += runs_conceded
                    # For maiden check, only batter_runs + wides + noballs count
                    runs_in_over_conceded += runs_conceded
                    
                    # --- Wickets and Fielding ---
                    if 'wickets' in delivery:
                        for wicket in delivery['wickets']:
                            player_out_id = self._get_player_id(wicket['player_out'])
                            self.player_stats[player_out_id]['is_dismissed'] = 1
                            
                            if wicket['kind'] != 'run out':
                                self.player_stats[bowler_id]['wickets'] += 1
                                if wicket['kind'] in ['lbw', 'bowled']:
                                    self.player_stats[bowler_id]['lbw_bowled_bonus'] += 1
                            
                            if 'fielders' in wicket:
                                for fielder in wicket['fielders']:
                                    fielder_id = self._get_player_id(fielder['name'])
                                    if wicket['kind'] == 'run out':
                                        if len(wicket['fielders']) == 1:
                                            self.player_stats[fielder_id]['run_out_direct'] += 1
                                        else:
                                            self.player_stats[fielder_id]['run_out_shared'] += 1
                                    elif wicket['kind'] == 'stumped':
                                        self.player_stats[fielder_id]['stumpings'] += 1
                                    else: # Assumed to be a catch
                                        self.player_stats[fielder_id]['catches'] += 1

                # A maiden over is one where zero runs are conceded from the bat, wides or no-balls
                if runs_in_over_conceded == 0 and self.player_stats[bowler_id_for_over]['legal_balls_bowled'] % 6 == 0:
                    self.player_stats[bowler_id_for_over]['maiden_overs'] += 1

    def calculate_fantasy_points(self):
        """
        Calculates fantasy points for each player based on accumulated stats.
        Returns a pandas DataFrame with the results.
        """
        self.process_deliveries()
        
        points_data = []

        # Get the full list of players from the registry to ensure everyone is included
        all_player_ids = self.player_name_map.keys()

        for player_id in all_player_ids:
            stats = self.player_stats[player_id] # Use defaultdict, so no key errors
            
            # --- Batting Points ---
            batting_pts = 0
            batting_pts += stats['runs']
            batting_pts += stats['fours']
            batting_pts += stats['sixes'] * 2

            # Duck (for anyone dismissed at 0)
            if stats['is_dismissed'] == 1 and stats['runs'] == 0:
                batting_pts -= 2
            
            # Strike Rate bonus (min 10 balls faced)
            if stats['balls_faced'] >= 10:
                sr = (stats['runs'] / stats['balls_faced']) * 100
                if sr >= 170: batting_pts += 6
                elif 150 <= sr < 170: batting_pts += 4
                elif 130 <= sr < 150: batting_pts += 2
                elif 50 <= sr < 70: batting_pts -= 2
                elif sr < 50: batting_pts -= 4

            # --- Bowling Points ---
            bowling_pts = 0
            bowling_pts += stats['wickets'] * 25
            bowling_pts += stats['lbw_bowled_bonus'] * 8
            bowling_pts += stats['maiden_overs'] * 12

            # Wicket haul bonus
            if stats['wickets'] >= 5: bowling_pts += 16
            elif stats['wickets'] == 4: bowling_pts += 10
            elif stats['wickets'] == 3: bowling_pts += 6

            # Economy Rate bonus (min 2 overs / 12 legal balls)
            if stats['legal_balls_bowled'] >= 12:
                overs_bowled = stats['legal_balls_bowled'] / 6
                er = stats['runs_conceded'] / overs_bowled
                if er <= 5.0: bowling_pts += 6
                elif 5.0 < er <= 6.5: bowling_pts += 4
                elif 6.5 < er <= 8.0: bowling_pts += 2
                elif 10.0 < er <= 11.0: bowling_pts -= 2
                elif er > 11.0: bowling_pts -= 4

            # --- Fielding Points ---
            fielding_pts = 0
            fielding_pts += stats['catches'] * 8
            if stats['catches'] >= 3:
                fielding_pts += 4
            fielding_pts += stats['stumpings'] * 12
            fielding_pts += stats['run_out_direct'] * 12
            fielding_pts += stats['run_out_shared'] * 6
            
            total_pts = batting_pts + bowling_pts + fielding_pts
            
            points_data.append({
                'match_id': self.match_id,
                'player_id': player_id,
                'player_name': self.player_name_map.get(player_id, 'Unknown'),
                'total_points': total_pts,
                'batting_points': batting_pts,
                'bowling_points': bowling_pts,
                'fielding_points': fielding_pts,
                **stats
            })

        df = pd.DataFrame(points_data).fillna(0)
        return df

# --- Example Usage ---
if __name__ == '__main__':
    DATA_DIR = 'Product_Selection_Camp_2025/Input_Matches_DATA'
    sample_match_file = os.path.join(DATA_DIR, '1082591.json')

    if os.path.exists(sample_match_file):
        print(f"Processing match file: {sample_match_file}")
        
        processor = MatchProcessor(match_file_path=sample_match_file)
        match_points_df = processor.calculate_fantasy_points()
        
        print("\n--- Fantasy Points Calculation Results ---")
        sorted_df = match_points_df.sort_values(by='total_points', ascending=False)
        
        display_cols = ['player_name', 'total_points', 'runs', 'balls_faced', 'wickets', 'catches']
        print(sorted_df[sorted_df['total_points'] != 0][display_cols].to_string())
    else:
        print(f"Error: Sample match file not found at '{sample_match_file}'")
        print("Please ensure your directory structure is correct.")