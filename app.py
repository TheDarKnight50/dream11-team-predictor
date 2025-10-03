import os
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from predictor import Predictor # Our main prediction engine

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'json'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Initialize our Predictor ---
# This is done only ONCE when the server starts.
# It will take about a minute to load everything.
print("Initializing the application, please wait...")
predictor = Predictor()
print("Initialization complete. Server is ready.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def index():
    """Renders the main upload page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the file upload and displays the prediction results."""
    if 'match_file' not in request.files:
        return redirect(request.url)
    
    file = request.files['match_file']

    if file.filename == '' or not allowed_file(file.filename):
        return redirect(request.url)

    if file:
        filename = secure_filename(file.filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # --- Run the main prediction pipeline ---
        final_team_df = predictor.generate_recommendation(file_path)

        # --- Prepare data for the results page ---
        team_list = final_team_df.to_dict(orient='records')
        
        # Calculate stats for the budget panel
        stats = {
            'total_credits': round(final_team_df['credits'].sum(), 2),
            'total_predicted_fp': round(final_team_df['predicted_fp'].sum(), 2),
            'role_counts': final_team_df['role'].value_counts().to_dict(),
            'team_counts': final_team_df['team'].value_counts().to_dict()
        }
        
        # TODO: Implement Explainability
        # For each player in team_list, you would generate a SHAP plot
        # and save it to the static/ directory, then pass the image path to the template.
        # For now, we will use a placeholder.
        for player in team_list:
            player['explain_placeholder'] = f"SHAP/LIME plot for {player['player_name']}"
            player['predicted_fp'] = round(player['predicted_fp'], 2)

        return render_template('result.html', team=team_list, stats=stats)

if __name__ == '__main__':
    # TODO: Implement user authentication and dashboard functionality
    # For this project, we run the app directly.
    app.run(debug=True)