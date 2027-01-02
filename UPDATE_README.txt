FRIS — Position-specific live predictor update

INSTALL
Extract this ZIP into your existing GitHub project folder (the folder
that already contains app.py, data/, results/ and .streamlit/).
Replace app.py, FRIS_Analysis.ipynb and requirements.txt.
Copy the new models/ and results/ files into their corresponding folders.
Do not delete or replace the contents of your existing data/, results/,
or .streamlit/ directories. Keep the existing colour palette.

The ZIP includes the original model as well as the new role models. You
do not need to install the preceding predictor update first.

Run locally with Python 3.12:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

PREDICT VALUE
Choose Forward, Midfielder, Defender or Goalkeeper.
Edit the age, appearances, minutes and performance sliders. All inputs
are season totals, not per-90 rates. Click Predict & save result.
Every input is passed to the corresponding trained Gradient Boosting model.

- Forward: goals, assists, xG, xA, shots and shots on target.
- Midfielder: goals, assists, xG, xA, tackles, interceptions and shots.
- Defender: tackles, interceptions, cards, goals, assists, xG and xA.
- Goalkeeper: saves, goals conceded, clean sheets, save %, penalty saves
  and shots on target faced.

The predictor shows the most recent result in the right-hand card.
Saved prediction results appear in a table, with all input statistics
available in the expander and CSV. Each browser session gets a separate
results/predictions_<session-id>.csv file to avoid mixing users' inputs.
On Streamlit Cloud, server files may disappear on restart; download the
CSV to keep it. The app blocks inconsistent inputs (e.g. more minutes
than appearances allow).

DATA AND MODEL
The original market-value model, estimates and regression results remain
unchanged. The new position models use distinct held-out test sets.
Outfield advanced statistics are from the existing separate snapshot:
match unique normalized name, league and position, use only its
performance statistics and the main dataset's age and recent valuation
labels. The advanced snapshot's exact collection date is unverified,
so the models are historical estimates, not live-season forecasts.
Goalkeepers use only the original season dataset. Missing required stats
are excluded, never fabricated. Notebook section 10 reproduces the
role training and exports the files. All four models were tested.
The role results are shown separately in the Model results page.

DEPLOY
After checking locally, commit only the intended project files:

    git add app.py FRIS_Analysis.ipynb requirements.txt models/valuation_model.joblib models/position_value_models.joblib results/predictor_model_metrics.csv results/predictor_ranges.csv
    git commit -m "Add position-specific prediction sliders and saved results"
    git push

Streamlit Cloud will rebuild your existing app. Keep Python 3.12.
Do not commit session-specific prediction CSVs unless you actually want
to publish them. They are generated on the machine running the app.
