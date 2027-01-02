import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import joblib
from uuid import uuid4
from pathlib import Path
from textwrap import fill

# Read the datasets and results created in the notebook.
folder = Path(__file__).parent
players = pd.read_csv(folder / "data/FRIS_model_ready_2025_2026.csv")
players["Name"] = players["player"] + " - " + players["club"]
value = "market_value_million_eur"

# Dashboard colour palette.
BG = "#F6F3EB"
PANEL = "#F6F3EB"
GRID = "#C9CAAC"
ACCENT = "#7F2020"
TEXT = "#392E2B"
COLORS = [ACCENT, "#869B7E", "#53664C"]

st.set_page_config(page_title="FRIS", layout="wide")
# Load the dashboard styling.
css = (folder / ".streamlit/style.css").read_text()
st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)

# Common chart settings. These apply to every Matplotlib chart.
plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "grid.color": GRID,
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 22,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
    "figure.dpi": 150,
})


def load_result(filename):
    return pd.read_csv(folder / "results" / filename)


def select_player(group, label):
    name = st.selectbox(label, group["Name"])
    return group[group["Name"] == name].iloc[0]


def show_table(frame):
    # HTML tables allow us to control the text size reliably.
    table = frame.round(3).to_html(index=False, escape=True, na_rep="—")
    st.markdown('<div class="fris-table">' + table + '</div>',
                unsafe_allow_html=True)


def bar_chart(values, xlabel):
    # Horizontal bars keep even long category names easy to read.
    fig, ax = plt.subplots(figsize=(12, max(3.4, len(values) * 0.52)))
    ax.barh(values.index.astype(str), values, color=ACCENT, height=0.65)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    left, chart_column, right = st.columns([1, 3, 1])
    chart_column.pyplot(fig, use_container_width=True)
    plt.close(fig)


def radar_chart(chart):
    # Use percentile ranks (0–100) on all radar axes.
    chart = chart.dropna()
    if len(chart) < 3:
        st.info("Not enough shared metrics for a radar chart.")
        return

    labels = [fill(c.replace("_per90", " / 90").replace("_pct", " (%)").replace("_", " ").title(), 20)
              for c in chart.index]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles = np.append(angles, angles[0])

    fig, ax = plt.subplots(figsize=(12, 7.5), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([])
    # Place each metric outside the web with its text facing outward.
    for angle, label in zip(angles[:-1], labels):
        horizontal = "left" if np.sin(angle) > 0.15 else "right" if np.sin(angle) < -0.15 else "center"
        vertical = "bottom" if np.cos(angle) > 0.5 else "top" if np.cos(angle) < -0.5 else "center"
        ax.text(angle, 109, label, ha=horizontal, va=vertical, fontsize=15, clip_on=False)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_rlabel_position(20)
    ax.tick_params(axis="y", labelsize=12)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True)
    ax.spines["polar"].set_visible(False)

    # Draw polygon rings to create the spider-web effect.
    for level in [20, 40, 60, 80, 100]:
        ax.plot(angles, [level] * len(angles), color=GRID, linewidth=1.5)

    for player, color in zip(chart.columns, COLORS):
        scores = chart[player].to_numpy()
        scores = np.append(scores, scores[0])
        ax.plot(angles, scores, color=color, linewidth=3, marker="o", label=player)
        ax.fill(angles, scores, color=color, alpha=0.18)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.subplots_adjust(top=0.84, bottom=0.25, left=0.24, right=0.76)
    left, chart_column, right = st.columns([1, 1, 1])
    chart_column.pyplot(fig, use_container_width=True)
    plt.close(fig)


def cluster_chart(profiles):
    fig, ax = plt.subplots(figsize=(12, 5))
    for color, (cluster, group) in zip(COLORS, profiles.groupby("cluster")):
        ax.scatter(group["pca_1"], group["pca_2"], color=color,
                   s=48, alpha=0.85, label="Cluster " + str(cluster))
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    left, chart_column, right = st.columns([1, 3, 1])
    chart_column.pyplot(fig, use_container_width=True)
    plt.close(fig)


st.title("FRIS - Football Recruitment Intelligence System")
st.caption("2025/26 season | Historical football data")

# Top navigation.
menu = ["Overview", "Scouting", "Compare players",
        "Market value", "Predict value", "Advanced stats", "Model results"]

if "page" not in st.session_state:
    st.session_state.page = "Overview"


def change_page(name):
    st.session_state.page = name


columns = st.columns(len(menu))
for column, name in zip(columns, menu):
    column.button(name, use_container_width=True, on_click=change_page,
                  args=(name,), type="primary" if st.session_state.page == name else "secondary")
page = st.session_state.page
st.divider()

# 1. Overview
if page == "Overview":
    st.subheader("Recruitment overview")

    # Style the four summary cards on this page.
    st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background: #C9CAAC;
        border: 1px solid #869B7E;
        border-radius: 12px;
        padding: 18px;
    }
    div[data-testid="stMetricValue"] {color: #7F2020;}
    </style>
    """, unsafe_allow_html=True)

    recent = players[players["valuation_training_eligible"]]
    positions = {"DF": "Defenders", "MF": "Midfielders",
                 "FW": "Forwards", "GK": "Goalkeepers"}

    a, b, c, d = st.columns(4)
    a.metric("Total players", f"{len(players):,}")
    b.metric("European leagues", players["league"].nunique())
    c.metric("Recent valuations", f"{len(recent):,}")
    d.metric("Position groups", players["primary_position"].nunique())

    st.divider()
    left, right = st.columns(2)

    # Player distribution donut chart.
    left.subheader("Players by position")
    counts = players["primary_position"].map(positions).value_counts()
    counts = counts.reindex(list(positions.values()), fill_value=0)
    colors = [ACCENT, "#869B7E", "#C9CAAC", "#53664C"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    wedges, _ = ax.pie(counts, colors=colors, startangle=90,
                       wedgeprops={"width": 0.38, "edgecolor": BG, "linewidth": 1.5})
    ax.text(0, 0, f"{len(players):,}", ha="center", va="center",
            fontsize=24, color=TEXT, fontweight="bold")
    legend = [f"{name}  {number}" for name, number in counts.items()]
    ax.legend(wedges, legend, loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=False, fontsize=13)
    fig.tight_layout()
    left.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Compact horizontal chart of league coverage.
    right.subheader("Players by league")
    counts = players["league"].str.replace(r"^[a-z]+ ", "", regex=True).value_counts()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(counts.index, counts, color=ACCENT, height=0.6)
    ax.bar_label(bars, fmt="%d", padding=5, fontsize=13, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.18)
    ax.set_xlabel("Players")
    ax.tick_params(labelsize=13)
    ax.grid(axis="x", alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    right.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()
    st.subheader("10 most valuable players")
    st.caption("Highest recent listed valuations within the FRIS scouting pool.")
    top = recent.sort_values(value, ascending=False).head(10).copy()
    top["primary_position"] = top["primary_position"].map(positions)
    top = top[["player", "club", "primary_position", "age", value]].rename(columns={
        "player": "Player", "club": "Club", "primary_position": "Position",
        "age": "Age", value: "Market value (€M)"
    })
    show_table(top)

# 2. Scouting
elif page == "Scouting":
    reference = select_player(players, "Reference player")
    budget = st.number_input("Budget (€M)", min_value=0.0, value=40.0)
    age = st.slider("Maximum age", 16, 45, 28)
    league = st.selectbox("League", ["All"] + sorted(players["league"].unique()))
    method = st.radio("Similarity method", ["euclidean", "cosine"])
    ignore_budget = st.checkbox("Ignore budget")
    exclude_club = st.checkbox("Exclude current club", value=True)
    number = st.slider("Number of matches", 1, 30, 10)

    # Load already calculated similarity scores.
    position = reference["primary_position"]
    filename = position + "_" + method + ".csv.gz"
    scores = pd.read_csv(folder / "results/similarity" / filename, index_col=0)
    player_scores = scores.loc[reference["identity_key"]]

    matches = players[players["primary_position"] == position].copy()
    matches["Score"] = matches["identity_key"].map(player_scores)
    matches = matches[matches["identity_key"] != reference["identity_key"]]
    matches = matches[matches["age"] <= age]
    if not ignore_budget:
        matches = matches[matches[value] <= budget]
    if exclude_club:
        matches = matches[matches["club"] != reference["club"]]
    if league != "All":
        matches = matches[matches["league"] == league]

    matches = matches.sort_values("Score", ascending=(method == "euclidean"))
    columns = ["player", "club", "league", "age", value, "Score"]
    table = matches[columns].head(number).rename(columns={
        "player": "Player", "club": "Club", "league": "League", "age": "Age", value: "Value (€M)"
    })
    st.caption("Lower Euclidean or higher cosine scores indicate closer players.")
    if table.empty:
        st.info("No matches. Increase the budget or widen the filters.")
    else:
        show_table(table)
        st.download_button("Download shortlist", table.to_csv(index=False), "shortlist.csv")

# 3. Compare two players
elif page == "Compare players":
    a = select_player(players, "Player A")
    group = players[players["primary_position"] == a["primary_position"]]
    b = select_player(group[group["identity_key"] != a["identity_key"]], "Player B")

    ids = [a["identity_key"], b["identity_key"]]
    percentiles = load_result("player_percentiles.csv").set_index("identity_key")
    chart = percentiles.loc[ids].dropna(axis=1, how="all").T
    chart.columns = [a["Name"], b["Name"]]

    st.subheader("Performance comparison")
    radar_chart(chart)
    st.caption("Position-specific percentiles from 0–100. Higher means more of the metric, "
               "not always better. Metrics missing for either player are omitted from the radar.")

    raw = players.set_index("identity_key").loc[ids, chart.index].T
    raw.columns = chart.columns
    raw.index = raw.index.str.replace("_", " ").str.title()
    show_table(raw.rename_axis("Metric").reset_index())

# 4. Market value
elif page == "Market value":
    player = select_player(players, "Player")
    estimates = load_result("valuation_estimates.csv")
    row = estimates[estimates["identity_key"] == player["identity_key"]].iloc[0]
    a, b = st.columns(2)
    a.metric("Model estimate (€M)", round(row["estimated_market_value_million_eur"], 2))
    b.metric("Observed market value (€M)", "Unknown" if pd.isna(row[value]) else row[value])
    st.write("Valuation date:", player["valuation_date"] if pd.notna(player["valuation_date"]) else "Unknown")
    st.write("Estimate type:", row["estimate_source"].replace("_", " "))
    st.caption("Historical listed market value, not a guaranteed transfer fee.")

# 5. Position-specific live market value prediction
elif page == "Predict value":
    st.subheader("Player value calculator")
    st.caption("Create a player profile, adjust season totals, and run the trained model.")

    position_names = {"FW": "Forward", "MF": "Midfielder",
                      "DF": "Defender", "GK": "Goalkeeper"}
    position = st.radio("Player position", list(position_names),
                        format_func=position_names.get, horizontal=True,
                        key="predict_position")

    # Each role has its own trained pipeline and its own slider settings.
    model = joblib.load(folder / "models/position_value_models.joblib")[position]
    metrics = load_result("predictor_model_metrics.csv").set_index("position")
    ranges = load_result("predictor_ranges.csv")
    ranges = ranges[ranges["position"] == position].set_index("feature")

    labels = {
        "age": "Age (years)", "appearances": "Appearances",
        "minutes": "Minutes played", "goals": "Goals scored", "assists": "Assists",
        "expected_goals": "Expected goals (xG)", "expected_assists": "Expected assists (xA)",
        "shots": "Total shots", "shots_on_target": "Shots on target",
        "tackles": "Tackles", "interceptions": "Interceptions",
        "yellow_cards": "Yellow cards", "red_cards": "Red cards",
        "saves": "Saves", "goals_conceded": "Goals conceded",
        "clean_sheets": "Clean sheets", "gk_save_pct": "Save percentage (%)",
        "penalty_saves": "Penalty saves", "shots_on_target_faced": "Shots on target faced"
    }

    # Build all statistic sliders from the training-data ranges.
    def stat_slider(column, feature):
        row = ranges.loc[feature]
        if feature in ["expected_goals", "expected_assists", "gk_save_pct"]:
            maximum = max(0.1, np.ceil(row["maximum"] * 10) / 10)
            return column.slider(labels[feature], 0.0, float(maximum),
                                 round(float(row["default"]), 1), step=0.1)
        minimum = {"age": 16, "appearances": 10, "minutes": 900}.get(feature, 0)
        maximum = max(minimum + 1, int(row["maximum"]))
        return column.slider(labels[feature], minimum, maximum,
                             int(round(row["default"])), step=1)

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
        st.session_state.prediction_file = "predictions_" + uuid4().hex[:12] + ".csv"

    form_column, result_column = st.columns([2, 1])

    with form_column:
        with st.form("position_prediction_" + position):
            st.markdown("### Player details")
            st.caption("Slider defaults come from the selected position's training data.")
            # Only leagues seen by this position model are offered.
            leagues = model.named_steps["prepare"].named_transformers_["league"].categories_[0]
            inputs = {"league": st.selectbox("League", sorted(leagues))}
            columns = st.columns(3)
            for i, feature in enumerate(["age", "appearances", "minutes"]):
                inputs[feature] = stat_slider(columns[i], feature)

            st.divider()
            st.markdown("### " + {
                "FW": "Finishing & creation", "MF": "Creation & ball recovery",
                "DF": "Defending & discipline", "GK": "Goalkeeping performance"
            }[position])
            st.caption("Use season totals, not per-90 statistics.")
            columns = st.columns(2)
            for i, feature in enumerate(ranges.index[3:]):
                inputs[feature] = stat_slider(columns[i % 2], feature)

            predict = st.form_submit_button("Predict & save result", type="primary",
                                            use_container_width=True)

    if predict:
        # Check obvious conflicts between the entered statistics.
        problem = None
        if inputs["minutes"] > inputs["appearances"] * 90:
            problem = "Minutes cannot exceed appearances multiplied by 90."
        elif position == "FW" and inputs["shots_on_target"] > inputs["shots"]:
            problem = "Shots on target cannot exceed total shots."
        elif position == "FW" and inputs["goals"] > inputs["shots_on_target"]:
            problem = "Goals cannot exceed shots on target."
        elif position == "MF" and inputs["goals"] > inputs["shots"]:
            problem = "Goals cannot exceed total shots."
        elif position == "GK" and inputs["clean_sheets"] > inputs["appearances"]:
            problem = "Clean sheets cannot exceed appearances."
        elif position == "GK" and inputs["saves"] > inputs["shots_on_target_faced"]:
            problem = "Saves cannot exceed shots on target faced."
        elif position == "GK" and inputs["penalty_saves"] > inputs["saves"]:
            problem = "Penalty saves cannot exceed total saves."

        if problem:
            st.warning(problem)
        else:
            # Live inference: pass the editable inputs directly to the fitted model.
            new_player = pd.DataFrame([inputs], columns=model.feature_names_in_)
            prediction = max(0.0, float(model.predict(new_player)[0]))

            outside_range = any(
                inputs[f] < ranges.loc[f, "minimum"] or
                inputs[f] > ranges.loc[f, "maximum"] for f in ranges.index
            )

            record = {
                "prediction_id": len(st.session_state.prediction_history) + 1,
                "position": position_names[position],
                "estimated_market_value_million_eur": round(prediction, 2),
                "within_training_ranges": not outside_range,
                "model_source": metrics.loc[position, "source"],
                **inputs
            }
            st.session_state.prediction_history.append(record)
            history = pd.DataFrame(st.session_state.prediction_history)

            # A separate results CSV per session prevents mixing users' histories.
            try:
                history.to_csv(folder / "results" / st.session_state.prediction_file,
                               index=False)
                st.success("Prediction saved to the results folder.")
            except OSError:
                st.warning("Server file could not be saved. Download the CSV below.")

            if outside_range:
                st.warning("Some inputs are outside the observed training range. "
                           "Treat this prediction with extra caution.")

    with result_column:
        st.markdown("### Prediction result")
        with st.container(border=True):
            if st.session_state.prediction_history:
                latest = st.session_state.prediction_history[-1]
                st.caption("Latest saved prediction")
                st.markdown(
                    "<div style='background:#7F2020;color:#F6F3EB;padding:24px;"
                    "border-radius:12px;font-size:16px;'>Estimated market value<br>"
                    f"<strong style='font-size:38px;'>€{latest['estimated_market_value_million_eur']:.2f}M</strong>"
                    "</div>", unsafe_allow_html=True)
                st.write(latest["position"] + " · " + latest["league"])
                a, b = st.columns(2)
                a.metric("Age", latest["age"])
                b.metric("Minutes", latest["minutes"])
            else:
                st.info("Adjust the sliders and select Predict & save result.")
            st.caption("Model estimate, not a guaranteed transfer fee.")
        st.markdown("### Model information")
        st.write(position_names[position] + " · Gradient Boosting")
        a, b = st.columns(2)
        a.metric("Training players", int(metrics.loc[position, "train_players"]))
        b.metric("Test MAE", f"€{metrics.loc[position, 'test_MAE_million_eur']:.2f}M")
        st.caption("MAE is the average absolute estimation error on the held-out test set.")
        if position == "GK":
            st.caption("Source: original season goalkeeper statistics.")
        else:
            st.caption("Source: separate advanced-stat snapshot; exact collection date "
                       "unverified. Age and recent valuation labels come from the main dataset.")

    st.divider()
    st.subheader("Saved prediction results")
    if st.session_state.prediction_history:
        history = pd.DataFrame(st.session_state.prediction_history)
        summary = history[["prediction_id", "position", "league", "age", "appearances",
                           "minutes", "estimated_market_value_million_eur"]].rename(columns={
            "prediction_id": "No.", "position": "Position", "league": "League",
            "age": "Age", "appearances": "Appearances", "minutes": "Minutes",
            "estimated_market_value_million_eur": "Estimated value (€M)"
        })
        show_table(summary)
        with st.expander("View all saved input statistics"):
            show_table(history)
        st.download_button("Download prediction results (CSV)", history.to_csv(index=False),
                           st.session_state.prediction_file, mime="text/csv")
        st.caption("Each successful prediction is saved in a session-specific CSV inside "
                   "results/. On Streamlit Cloud, files may disappear after a restart; "
                   "download your results to keep them permanently.")
    else:
        st.info("Your successful predictions will appear here.")

# 6. Advanced stats
elif page == "Advanced stats":
    stats = load_result("advanced_stats.csv")
    league = st.selectbox("League", ["All"] + sorted(stats["league"].unique()))
    position = st.selectbox("Position", ["All", "G", "D", "M", "F"])
    minutes = st.slider("Minimum minutes", 0, 3000, 900)
    stats = stats[stats["minutes_played"] >= minutes]
    if league != "All":
        stats = stats[stats["league"] == league]
    if position != "All":
        stats = stats[stats["position"] == position]
    columns = ["name", "league", "position", "minutes_played", "goals", "assists",
               "expected_goals", "expected_assists", "xG per 90", "xA per 90", "saves", "rating"]
    sort_by = st.selectbox("Sort by", ["rating", "expected_goals", "expected_assists", "minutes_played", "saves"])
    table = stats[columns].sort_values(sort_by, ascending=False)
    st.caption(f"{len(table):,} matching players | Separate snapshot; exact collection date unverified.")
    if table.empty:
        st.info("No matching players.")
    else:
        pages = (len(table) + 49) // 50
        page_number = st.selectbox("Table page", range(1, pages + 1))
        show_table(table.iloc[(page_number - 1) * 50 : page_number * 50])
        st.download_button("Download all matching players", table.to_csv(index=False), "advanced_stats.csv")

# 7. Model results
elif page == "Model results":
    st.subheader("Position-specific predictor results")
    enhanced = load_result("predictor_model_metrics.csv").rename(columns={
        "position": "Position", "players": "Players", "train_players": "Train",
        "test_players": "Test", "test_MAE_million_eur": "Test MAE (€M)",
        "test_RMSE_million_eur": "Test RMSE (€M)", "test_R2": "Test R²",
        "source": "Data source"
    })
    show_table(enhanced)
    st.caption("Four Gradient Boosting role models evaluated on 20% held-out data. "
               "These use different features and samples from the original models below.")
    st.divider()
    st.subheader("Original regression model comparison")
    metrics = load_result("regression_metrics.csv").rename(columns={
        "model": "Model", "CV_mean_MAE_million_eur": "CV MAE (€M)",
        "test_MAE_million_eur": "Test MAE (€M)", "test_RMSE_million_eur": "Test RMSE (€M)",
        "test_R2": "Test R²", "selected_by_cv": "Selected by CV"
    })
    metrics["Selected by CV"] = metrics["Selected by CV"].map({True: "Yes", False: "No"})
    show_table(metrics)
    st.caption("Best model selected by training cross-validation MAE.")

    st.subheader("PCA and K-means clusters")
    show_table(load_result("cluster_summary.csv").rename(columns={
        "position": "Position", "players": "Players", "clusters": "Clusters", "silhouette": "Silhouette"
    }))
    position = st.selectbox("Position", ["GK", "DF", "MF", "FW"])
    profiles = load_result("player_profiles.csv")
    profiles = profiles[profiles["primary_position"] == position]
    cluster_chart(profiles)

    st.subheader("Regression feature importance")
    importance = load_result("valuation_permutation_importance.csv")
    importance = importance.set_index("feature")["mean_MAE_increase_million_eur"]
    importance.index = importance.index.str.replace("_", " ").str.title()
    bar_chart(importance.sort_values(ascending=False), "Increase in test MAE (€M)")
