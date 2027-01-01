# FRIS — Simplified app edition

Two code files only:
- **FRIS_Analysis.ipynb**: EDA, preprocessing, nearest neighbors, PCA, K-means,
  regression training, evaluation and exporting similarity scores/results.
- **app.py**: the Streamlit dashboard. It only reads the exported data,
  applies filters, sorts values, and draws charts. No ML training in the app.

The notebook and dashboard use the same data and results. Training and
similarity calculations are done in the notebook, not again in the app.
The app uses stored scores for every pair of players within each position.

## Run on Windows

Extract the ZIP to a new folder. Open that folder in VS Code. Install Python
3.12 if necessary and the VS Code Python and Jupyter extensions.

    py -3.12 -m pip install -r requirements.txt
    py -3.12 -m streamlit run app.py

Open the notebook in VS Code using the Python 3.12 kernel. You can see its
saved outputs immediately. Run All regenerates the CSV results. You do NOT
need to run the notebook to demonstrate the app, because its exports are included.

If the Python launcher is unavailable but python points to Python 3.12,
replace py -3.12 with python. Streamlit can run any Python filename, so an
app.py name is a convention, not a requirement.

## Understand app.py

- At the top, read the player CSV using pandas.
- Use the sidebar to select one of six pages.
- Scouting reads a stored similarity table for the position and method.
  Filter candidates by age, observed value, club and league. Sort by similarity
  and display the closest matches. Euclidean is ascending; cosine is descending.
- Compare players uses saved percentiles and raw values. The other pages
  display the notebook's exported results.

During the viva, example: Erling Haaland (Manchester City), budget €40M,
maximum age 28, Euclidean, all leagues, exclude current club. Explain that
the model finds the closest performance profiles subject to the criteria.
The goalkeeper version remains separate from outfield players.

Data caveats: the notebook begins with the merged historical 2025/26 master
CSV; listed market value is not an actual transfer fee; xG/xA are from a
separate snapshot with an unverified collection date. No live feed.
