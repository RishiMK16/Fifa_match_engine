"""
World Cup Match Analytics Pro - Main Streamlit Application
Loads pre-trained models and displays an interactive prediction dashboard
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pickle
from pathlib import Path
from train_model import (
    load_matches, load_rankings, load_group_stage, match_result,
    add_home_away_goals_avg, add_home_away_conceded_avg, add_form,
    add_time_weight, merge_rankings, prepare_model_data
)


@st.cache_data
def load_dataset():
    df = load_matches()
    df['winning_team'] = df.apply(
        lambda row: match_result(row['home_team'], row['away_team'], row['home_score'], row['away_score']),
        axis=1
    )
    df = add_home_away_goals_avg(df)
    df = add_home_away_conceded_avg(df)
    df = add_form(df)
    df = add_time_weight(df)
    df['year'] = df['date'].dt.year
    rankings = load_rankings()
    df = merge_rankings(df, rankings)
    df = df.dropna(subset=['home_rank', 'away_rank']).copy()
    df['home_rank'] = pd.to_numeric(df['home_rank'], errors='coerce')
    df['away_rank'] = pd.to_numeric(df['away_rank'], errors='coerce')
    df = prepare_model_data(df)
    return df


@st.cache_data
def load_pretrained_models():
    models = {}
    model_files = sorted(Path('.').glob('model_*.pkl'))
    for file in model_files:
        try:
            with open(file, 'rb') as f:
                model, accuracy = pickle.load(f)
                model_name = file.stem.replace('model_', '').replace('_', ' ').title()
                models[model_name] = (model, accuracy)
        except Exception as e:
            st.warning(f'Could not load {file.name}: {e}')
    return models


def get_sports_glossary():
    return {
        'Goals Avg (5)': 'Average goals scored in the last 5 matches. Indicates offensive potency and recent form.',
        'Goals Conceded Avg (5)': 'Average goals conceded in the last 5 matches. Measures defensive strength.',
        'Form (5)': 'Rolling 5-match form score (W=1, D=0, L=-1). Captures momentum and recent performance.',
        'Rank Difference': 'FIFA ranking difference (Home Rank - Away Rank). Positive favors home team.',
        'Tournament Weight': 'Weighting factor (1.0 for competitive, 0.0 for friendlies). Reflects match importance.',
        'Time Weight': 'Exponential decay factor giving recent matches higher importance in predictions.',
        'Neutral': 'Binary flag indicating if match is at a neutral venue (1) or home advantage (0).',
        'Match Result': 'Target variable: 1=Home Win, 0=Draw, -1=Away Win.',
        'xG (Expected Goals)': 'Statistical measure of shot quality and quantity. Higher xG = better chances created.',
        'Possession %': 'Percentage of time a team had the ball. Not always indicative of quality.',
        'Pass Accuracy': 'Percentage of successful passes. Shows team control and precision.',
        'Shots on Target': 'Number of shots directed at goal within the frame. Direct indicator of threat level.',
        'Clean Sheet': 'Match where a team concedes zero goals. Key defensive metric.',
        'Win Rate': 'Percentage of matches won. Primary measure of team success.',
    }


def get_last_matches(df, team, date, n=10):
    date = pd.to_datetime(date)
    team = str(team).strip().lower()
    df_temp = df.copy()
    df_temp['home_team'] = df_temp['home_team'].astype(str).str.strip().str.lower()
    df_temp['away_team'] = df_temp['away_team'].astype(str).str.strip().str.lower()
    team_matches = df_temp[(df_temp['date'] < date) & ((df_temp['home_team'] == team) | (df_temp['away_team'] == team))]
    return team_matches.sort_values(by='date', ascending=False).head(n)


def get_latest_team_row(df, team):
    team = str(team).strip().lower()
    df_temp = df.copy()
    df_temp['home_team'] = df_temp['home_team'].astype(str).str.strip().str.lower()
    df_temp['away_team'] = df_temp['away_team'].astype(str).str.strip().str.lower()
    team_matches = df_temp[(df_temp['home_team'] == team) | (df_temp['away_team'] == team)]
    if team_matches.empty:
        return None, None
    latest_idx = team_matches['date'].idxmax()
    latest_match = team_matches.loc[latest_idx]
    if latest_match['home_team'] == team:
        return latest_match, 'home'
    return latest_match, 'away'


def row_for_matchup(df_clean, home, away):
    row = pd.DataFrame(np.zeros((1, 10)), columns=['neutral', 'home_goals_avg_5', 'away_goals_avg_5',
                                                  'home_goals_conceded_avg_5', 'away_goals_conceded_avg_5',
                                                  'home_form_5', 'away_form_5', 'rank_diff',
                                                  'tournament_weight', 'time_weight'])
    row['neutral'] = 1
    latest_home, home_place = get_latest_team_row(df_clean, home)
    latest_away, away_place = get_latest_team_row(df_clean, away)
    if latest_home is None or latest_away is None:
        return None
    if home_place == 'home':
        row['home_goals_avg_5'] = latest_home['home_goals_avg_5']
        row['home_goals_conceded_avg_5'] = latest_home['home_goals_conceded_avg_5']
        row['home_form_5'] = latest_home['home_form_5']
        home_rank = latest_home['home_rank']
    else:
        row['home_goals_avg_5'] = latest_home['away_goals_avg_5']
        row['home_goals_conceded_avg_5'] = latest_home['away_goals_conceded_avg_5']
        row['home_form_5'] = latest_home['away_form_5']
        home_rank = latest_home['away_rank']
    if away_place == 'home':
        row['away_goals_avg_5'] = latest_away['home_goals_avg_5']
        row['away_goals_conceded_avg_5'] = latest_away['home_goals_conceded_avg_5']
        row['away_form_5'] = latest_away['home_form_5']
        away_rank = latest_away['home_rank']
    else:
        row['away_goals_avg_5'] = latest_away['away_goals_avg_5']
        row['away_goals_conceded_avg_5'] = latest_away['away_goals_conceded_avg_5']
        row['away_form_5'] = latest_away['away_form_5']
        away_rank = latest_away['away_rank']
    row['rank_diff'] = home_rank - away_rank
    row['tournament_weight'] = 1.0
    row['time_weight'] = 1.0
    return row


def predict_match(model, row):
    if row is None:
        return None
    try:
        from xgboost import XGBClassifier
        if isinstance(model, XGBClassifier):
            probabilities = model.predict_proba(row)[0]
            classes = model.classes_
            predicted = classes[np.argmax(probabilities)] - 1
        else:
            probabilities = model.predict_proba(row)[0]
            classes = model.classes_
            predicted = classes[np.argmax(probabilities)]
        return predicted, dict(zip(classes, probabilities))
    except Exception:
        return None


def format_prediction_outcome(predicted, home, away):
    if predicted == 1:
        return f'🏠 {home} Win', '#00E5A0', 'Home Win'
    if predicted == -1:
        return f'✈️ {away} Win', '#FF6B35', 'Away Win'
    return '🤝 Draw', '#FFD700', 'Draw'


def build_prediction_summary(home, away, probs):
    home_prob = None
    draw_prob = None
    away_prob = None
    for cls, prob in probs.items():
        if cls == 1:
            home_prob = prob
        elif cls == 0:
            draw_prob = prob
        elif cls == -1:
            away_prob = prob
    return {'Home Win': home_prob, 'Draw': draw_prob, 'Away Win': away_prob}


def predict_knockout_winner(df_clean, home, away, model):
    row = row_for_matchup(df_clean, home, away)
    if row is None:
        return None, None
    result = predict_match(model, row)
    if result is None:
        return None, None
    predicted, probs = result
    if predicted == 1:
        return home, probs
    if predicted == -1:
        return away, probs
    home_prob = probs.get(1, 0)
    away_prob = probs.get(-1, 0)
    return (home if home_prob >= away_prob else away), probs


def predict_group_standings(df_clean, group_stage_data, model, group_labels=None):
    if group_labels is None:
        group_labels = sorted(group_stage_data['Group'].unique())
    ranking_rows = []
    for group in group_labels:
        teams = sorted(group_stage_data.query('Group == @group')['Team'].unique())
        scores = {team: 0 for team in teams}
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                home = teams[i]
                away = teams[j]
                winner, _ = predict_knockout_winner(df_clean, home, away, model)
                if winner == home:
                    scores[home] += 3
                elif winner == away:
                    scores[away] += 3
                else:
                    scores[home] += 1
                    scores[away] += 1
        sorted_teams = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        for position, (team, points) in enumerate(sorted_teams, start=1):
            ranking_rows.append({'Group': group, 'Position': position, 'Team': team, 'Points': points})
    return pd.DataFrame(ranking_rows)


def build_knockout_bracket(df_clean, group_stage_data, model):
    available_groups = sorted(group_stage_data['Group'].unique())
    groups = available_groups[:8]
    if len(groups) < 8:
        return None

    standings = predict_group_standings(df_clean, group_stage_data, model, group_labels=groups)
    top2 = {
        group: standings[standings['Group'] == group].sort_values(['Points', 'Team'], ascending=[False, True]).head(2)['Team'].tolist()
        for group in groups
    }

    round16 = []
    round16_mapping = [('A', 'B'), ('C', 'D'), ('E', 'F'), ('G', 'H')]
    for g1, g2 in round16_mapping:
        if g1 in top2 and g2 in top2:
            for home, away, match_label in [
                (top2[g1][0], top2[g2][1], f'{g1}1 vs {g2}2'),
                (top2[g2][0], top2[g1][1], f'{g2}1 vs {g1}2')
            ]:
                winner, probs = predict_knockout_winner(df_clean, home, away, model)
                confidence = f'{max(probs.values()):.1%}' if probs else 'N/A'
                round16.append({'Stage': 'Round of 16', 'Match': match_label, 'Home': home, 'Away': away, 'Winner': winner, 'Confidence': confidence})

    qf = []
    for i in range(0, len(round16), 2):
        m1 = round16[i]
        m2 = round16[i + 1]
        qf_winner, qf_probs = predict_knockout_winner(df_clean, m1['Winner'], m2['Winner'], model) if m1['Winner'] and m2['Winner'] else (None, None)
        qf.append({'Stage': 'Quarterfinal', 'Home': m1['Winner'], 'Away': m2['Winner'], 'Winner': qf_winner, 'Confidence': f'{max(qf_probs.values()):.1%}' if qf_probs else 'N/A'})

    sf = []
    for i in range(0, len(qf), 2):
        m1 = qf[i]
        m2 = qf[i + 1]
        sf_winner, sf_probs = predict_knockout_winner(df_clean, m1['Winner'], m2['Winner'], model) if m1['Winner'] and m2['Winner'] else (None, None)
        sf.append({'Stage': 'Semifinal', 'Home': m1['Winner'], 'Away': m2['Winner'], 'Winner': sf_winner, 'Confidence': f'{max(sf_probs.values()):.1%}' if sf_probs else 'N/A'})

    final = []
    final_winner, final_probs = predict_knockout_winner(df_clean, sf[0]['Winner'], sf[1]['Winner'], model) if sf[0]['Winner'] and sf[1]['Winner'] else (None, None)
    final.append({'Stage': 'Final', 'Home': sf[0]['Winner'], 'Away': sf[1]['Winner'], 'Winner': final_winner, 'Confidence': f'{max(final_probs.values()):.1%}' if final_probs else 'N/A'})

    champion = final[0]['Winner'] if final and final[0]['Winner'] else None
    return {'groups': standings, 'round16': round16, 'quarterfinals': qf, 'semifinals': sf, 'final': final, 'winner': champion}


def build_model_winner_table(df_clean, group_stage_data, models):
    results = []
    for model_name, (model, accuracy) in models.items():
        bracket = build_knockout_bracket(df_clean, group_stage_data, model)
        results.append({'Model': model_name, 'Accuracy': f'{accuracy:.1%}', 'Predicted Winner': bracket['winner'] if bracket else 'N/A'})
    return pd.DataFrame(results).sort_values(by='Accuracy', ascending=False)


def simulate_group_stage(df_clean, group_stage_data, model):
    points_table = group_stage_data[['Team', 'Group']].drop_duplicates().set_index('Team')
    points_table['points'] = 0
    for group in sorted(group_stage_data['Group'].unique()):
        teams = sorted(group_stage_data.query('Group == @group')['Team'].unique())
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                home = teams[i]
                away = teams[j]
                row = row_for_matchup(df_clean, home, away)
                if row is None:
                    continue
                result = predict_match(model, row)
                if result is None:
                    continue
                predicted, probs = result
                if predicted == 1:
                    points_table.loc[home, 'points'] += 3
                elif predicted == -1:
                    points_table.loc[away, 'points'] += 3
                else:
                    points_table.loc[home, 'points'] += 1
                    points_table.loc[away, 'points'] += 1
    return points_table.sort_values(['Group', 'points'], ascending=[True, False])


def display_glossary_section():
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">📚</span>
        <span>Analytics Dictionary</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Reference guide for key metrics and terminology used in this analysis.</p>', unsafe_allow_html=True)

    glossary = get_sports_glossary()
    selected_term = st.selectbox('Select a metric to explore', sorted(glossary.keys()))
    st.markdown(f"""
    <div class="glossary-card">
        <div class="glossary-term">{selected_term}</div>
        <div class="glossary-def">{glossary[selected_term]}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander('📖 View all terms'):
        for term, definition in sorted(glossary.items()):
            st.markdown(f"""
            <div class="glossary-item">
                <span class="glossary-label">{term}</span>
                <span class="glossary-text">{definition}</span>
            </div>
            """, unsafe_allow_html=True)


GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700;800;900&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-base: #060B14;
    --bg-surface: #0D1520;
    --bg-card: #111B2A;
    --bg-card-hover: #162235;
    --border: rgba(255,255,255,0.07);
    --border-accent: rgba(0,229,160,0.3);
    --accent-green: #00E5A0;
    --accent-orange: #FF6B35;
    --accent-gold: #FFD700;
    --accent-blue: #3B9EFF;
    --text-primary: #F0F4FF;
    --text-secondary: #8A9BB5;
    --text-muted: #4A5568;
    --font-display: 'Barlow Condensed', sans-serif;
    --font-body: 'DM Sans', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

/* Base overrides */
html, body, [class*="css"], .stApp {
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-body) !important;
}

.stApp { background: var(--bg-base) !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Inputs */
.stSelectbox > div > div,
.stTextInput > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}
.stSelectbox label, .stTextInput label,
.stRadio label, .stCheckbox label {
    color: var(--text-secondary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-green) 0%, #00C47A 100%) !important;
    color: #030B0A !important;
    font-family: var(--font-display) !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 2rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 0 20px rgba(0,229,160,0.2) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 30px rgba(0,229,160,0.4) !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-family: var(--font-body) !important;
}

/* Spinner */
.stSpinner > div { border-top-color: var(--accent-green) !important; }

/* Dataframe */
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 12px !important; overflow: hidden !important; }
.stDataFrame table { background: var(--bg-card) !important; }
.stDataFrame th { background: var(--bg-surface) !important; color: var(--accent-green) !important; font-family: var(--font-display) !important; font-size: 0.85rem !important; letter-spacing: 0.1em !important; text-transform: uppercase !important; border-bottom: 1px solid var(--border-accent) !important; }
.stDataFrame td { color: var(--text-primary) !important; border-bottom: 1px solid var(--border) !important; font-family: var(--font-body) !important; }

/* Metrics */
[data-testid="metric-container"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="metric-container"] label { color: var(--text-secondary) !important; font-size: 0.75rem !important; text-transform: uppercase !important; letter-spacing: 0.1em !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: var(--accent-green) !important; font-family: var(--font-display) !important; font-size: 1.8rem !important; font-weight: 700 !important; }

/* Alerts */
.stSuccess { background: rgba(0,229,160,0.1) !important; border-left: 3px solid var(--accent-green) !important; border-radius: 8px !important; color: var(--accent-green) !important; }
.stWarning { background: rgba(255,215,0,0.08) !important; border-left: 3px solid var(--accent-gold) !important; border-radius: 8px !important; }
.stError { background: rgba(255,107,53,0.1) !important; border-left: 3px solid var(--accent-orange) !important; border-radius: 8px !important; }
.stInfo { background: rgba(59,158,255,0.08) !important; border-left: 3px solid var(--accent-blue) !important; border-radius: 8px !important; }

/* --- CUSTOM COMPONENTS --- */

.hero-wrap {
    position: relative;
    background: linear-gradient(135deg, #060B14 0%, #0A1628 50%, #060B14 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 40px 44px;
    margin-bottom: 32px;
    overflow: hidden;
}
.hero-wrap::before {
    content: '⚽';
    position: absolute;
    right: 32px;
    top: 50%;
    transform: translateY(-50%);
    font-size: 7rem;
    opacity: 0.05;
    line-height: 1;
}
.hero-wrap::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        90deg,
        transparent,
        transparent 60px,
        rgba(0,229,160,0.015) 60px,
        rgba(0,229,160,0.015) 61px
    );
    pointer-events: none;
}
.hero-eyebrow {
    font-family: var(--font-display);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: var(--accent-green);
    margin-bottom: 10px;
}
.hero-title {
    font-family: var(--font-display);
    font-size: 3.4rem;
    font-weight: 900;
    line-height: 1;
    letter-spacing: 0.01em;
    text-transform: uppercase;
    color: var(--text-primary);
    margin: 0 0 10px 0;
}
.hero-title span { color: var(--accent-green); }
.hero-sub {
    font-family: var(--font-body);
    font-size: 0.95rem;
    color: var(--text-secondary);
    margin: 0;
}
.live-dot {
    display: inline-block;
    width: 8px; height: 8px;
    background: var(--accent-green);
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(0,229,160,0.4); }
    50% { opacity: 0.6; box-shadow: 0 0 0 6px rgba(0,229,160,0); }
}

.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.stat-card:hover { border-color: var(--border-accent); }
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent-green), transparent);
}
.stat-label {
    font-family: var(--font-display);
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.stat-value {
    font-family: var(--font-display);
    font-size: 2.8rem;
    font-weight: 900;
    color: var(--text-primary);
    line-height: 1;
    letter-spacing: -0.01em;
}
.stat-accent { color: var(--accent-green); }

.section-header {
    font-family: var(--font-display);
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-primary);
    margin: 28px 0 4px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-icon { font-size: 1.3rem; }
.section-sub {
    font-family: var(--font-body);
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin: 0 0 18px 0;
}

.prediction-result {
    border-radius: 16px;
    padding: 26px 28px;
    margin: 16px 0;
    position: relative;
    overflow: hidden;
}
.prediction-result::before {
    content: '';
    position: absolute;
    inset: 0;
    background: inherit;
    opacity: 0.12;
}
.prediction-outcome {
    font-family: var(--font-display);
    font-size: 2.2rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.prediction-meta {
    font-family: var(--font-body);
    font-size: 0.85rem;
    opacity: 0.8;
    margin-top: 6px;
}

.matchup-vs {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 16px;
    padding: 18px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    margin: 12px 0;
}
.matchup-team {
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-primary);
}
.matchup-sep {
    font-family: var(--font-display);
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-muted);
    letter-spacing: 0.15em;
}

.prob-bar-wrap { margin: 6px 0; }
.prob-bar-label {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-body);
    font-size: 0.82rem;
    color: var(--text-secondary);
    margin-bottom: 4px;
}
.prob-bar-track {
    height: 6px;
    background: var(--bg-surface);
    border-radius: 3px;
    overflow: hidden;
}
.prob-bar-fill { height: 100%; border-radius: 3px; }

.bracket-match {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 8px;
    font-family: var(--font-body);
    font-size: 0.82rem;
}
.bracket-winner {
    color: var(--accent-green);
    font-weight: 600;
    font-family: var(--font-display);
    font-size: 0.9rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.bracket-conf {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-muted);
}
.bracket-teams {
    color: var(--text-secondary);
    margin-bottom: 4px;
}

.champion-banner {
    background: linear-gradient(135deg, rgba(255,215,0,0.12) 0%, rgba(255,215,0,0.04) 100%);
    border: 1px solid rgba(255,215,0,0.3);
    border-radius: 16px;
    padding: 24px 28px;
    text-align: center;
    margin: 20px 0;
}
.champion-label {
    font-family: var(--font-display);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: var(--accent-gold);
    margin-bottom: 6px;
}
.champion-name {
    font-family: var(--font-display);
    font-size: 2.8rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--accent-gold);
}

.stage-label {
    font-family: var(--font-display);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--accent-blue);
    margin: 20px 0 8px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
}

.sidebar-logo {
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 900;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent-green);
    margin-bottom: 6px;
}
.sidebar-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 20px;
}

.nav-pill {
    display: inline-block;
    background: rgba(0,229,160,0.12);
    border: 1px solid var(--accent-green);
    border-radius: 20px;
    padding: 3px 12px;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--accent-green);
    margin-bottom: 16px;
    letter-spacing: 0.05em;
}

.glossary-card {
    background: var(--bg-card);
    border: 1px solid var(--border-accent);
    border-radius: 12px;
    padding: 20px 22px;
    margin: 12px 0 20px 0;
}
.glossary-term {
    font-family: var(--font-display);
    font-size: 1.2rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent-green);
    margin-bottom: 8px;
}
.glossary-def {
    font-family: var(--font-body);
    font-size: 0.9rem;
    color: var(--text-secondary);
    line-height: 1.6;
}
.glossary-item {
    display: flex;
    gap: 16px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
}
.glossary-label {
    font-family: var(--font-display);
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-primary);
    min-width: 160px;
}
.glossary-text {
    font-family: var(--font-body);
    font-size: 0.83rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 28px 0;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; }
</style>
"""


def plotly_theme():
    return dict(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#8A9BB5',
        font_family='DM Sans',
        coloraxis_colorbar=dict(tickfont=dict(color='#8A9BB5')),
    )


def main():
    st.set_page_config(page_title='⚽ World Cup Analytics Pro', layout='wide', initial_sidebar_state='expanded')
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    # Hero
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-eyebrow"><span class="live-dot"></span>FIFA World Cup 2026 · AI Analytics</div>
        <h1 class="hero-title">World Cup<br><span>Analytics</span> Hub</h1>
        <p class="hero-sub">Machine learning predictions · Group stage simulation · Knockout bracket · Sports intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data
    with st.spinner('Booting analytics engine…'):
        df = load_dataset()
        models = load_pretrained_models()
        group_stage_data = load_group_stage()

    if not models:
        st.error('❌ No trained models found. Run `train_model.py` first.')
        return

    # Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar-logo">⚽ WC Analytics</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">FIFA 2026 · AI Predictions</div>', unsafe_allow_html=True)
        st.markdown('---')
        tab_selection = st.radio('Navigate', ['Dashboard', 'Predictions', 'Simulation', 'Analytics Dictionary'], index=0, label_visibility='collapsed')
        st.markdown('---')
        st.markdown('<div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.15em;color:var(--text-muted);margin-bottom:10px;">Display Options</div>', unsafe_allow_html=True)
        show_preview = st.checkbox('Dataset preview', value=True)
        show_models = st.checkbox('Model comparison', value=True)
        show_advanced = st.checkbox('Advanced stats', value=False)
        st.markdown('---')
        best_model_entry = max(models.items(), key=lambda x: x[1][1])
        st.markdown(f"""
        <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.12em;color:var(--text-muted);margin-bottom:6px;">Top Model</div>
        <div style="font-family:var(--font-display);font-size:1rem;font-weight:800;color:var(--accent-green);">{best_model_entry[0]}</div>
        <div style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-secondary);">{best_model_entry[1][1]:.1%} accuracy</div>
        """, unsafe_allow_html=True)

    # ── DASHBOARD ──────────────────────────────────────────
    if tab_selection == 'Dashboard':
        st.markdown('<div class="nav-pill">Overview · Dashboard</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        best_model = max(models.items(), key=lambda x: x[1][1])

        for col, label, value, accent in [
            (c1, 'Home Teams', f'{df["home_team"].nunique():,}', False),
            (c2, 'Away Teams', f'{df["away_team"].nunique():,}', False),
            (c3, 'Matches Played', f'{len(df):,}', False),
            (c4, 'Best Model Acc.', f'{best_model[1][1]:.1%}', True),
        ]:
            val_class = 'stat-value stat-accent' if accent else 'stat-value'
            col.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="{val_class}">{value}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        col_viz1, col_viz2 = st.columns(2)
        with col_viz1:
            st.markdown("""<div class="section-header"><span class="section-icon">🏆</span>Top Tournaments</div>
            <p class="section-sub">By total match count in the dataset</p>""", unsafe_allow_html=True)
            top_tournaments = df['tournament'].value_counts().nlargest(10).reset_index()
            top_tournaments.columns = ['Tournament', 'Matches']
            fig1 = px.bar(top_tournaments, x='Matches', y='Tournament', orientation='h',
                         color='Matches', color_continuous_scale=[[0, '#1A2D3F'], [0.5, '#005F73'], [1, '#00E5A0']])
            fig1.update_layout(**plotly_theme(), height=380, margin=dict(l=0, r=0, t=10, b=0),
                               xaxis=dict(gridcolor='rgba(255,255,255,0.04)', tickfont=dict(color='#8A9BB5')),
                               yaxis=dict(gridcolor='rgba(255,255,255,0)', tickfont=dict(color='#8A9BB5')))
            fig1.update_traces(marker_line_width=0)
            st.plotly_chart(fig1, use_container_width=True)

        with col_viz2:
            st.markdown("""<div class="section-header"><span class="section-icon">⚡</span>Goal Average Leaders</div>
            <p class="section-sub">Top 10 nations by all-time goals-per-game</p>""", unsafe_allow_html=True)
            team_summary = pd.concat([
                df[['home_team', 'home_score']].rename(columns={'home_team': 'team', 'home_score': 'score'}),
                df[['away_team', 'away_score']].rename(columns={'away_team': 'team', 'away_score': 'score'})
            ], ignore_index=True)
            country_info = team_summary.groupby('team')['score'].mean().reset_index().rename(columns={'score': 'goal_avg'})
            top10 = country_info.nlargest(10, 'goal_avg').sort_values('goal_avg')
            fig2 = go.Figure(go.Bar(
                x=top10['goal_avg'], y=top10['team'], orientation='h',
                marker=dict(
                    color=top10['goal_avg'],
                    colorscale=[[0, '#1A2D3F'], [0.5, '#FF6B35'], [1, '#FFD700']],
                    line=dict(width=0)
                )
            ))
            fig2.update_layout(**plotly_theme(), height=380, margin=dict(l=0, r=0, t=10, b=0),
                               xaxis=dict(gridcolor='rgba(255,255,255,0.04)', tickfont=dict(color='#8A9BB5'), tickformat='.2f'),
                               yaxis=dict(gridcolor='rgba(255,255,255,0)', tickfont=dict(color='#8A9BB5')))
            st.plotly_chart(fig2, use_container_width=True)

        if show_models:
            st.markdown("""<div class="section-header"><span class="section-icon">🤖</span>Model Performance</div>
            <p class="section-sub">Accuracy comparison across trained classifiers</p>""", unsafe_allow_html=True)
            metrics_df = pd.DataFrame([
                {'Model': name, 'Accuracy': acc}
                for name, (_, acc) in models.items()
            ]).sort_values('Accuracy')
            fig_m = go.Figure(go.Bar(
                x=metrics_df['Accuracy'], y=metrics_df['Model'], orientation='h',
                text=[f'{a:.1%}' for a in metrics_df['Accuracy']],
                textposition='outside',
                textfont=dict(color='#00E5A0', family='JetBrains Mono', size=11),
                marker=dict(color='rgba(0,229,160,0.18)', line=dict(color='#00E5A0', width=1))
            ))
            fig_m.update_layout(**plotly_theme(), height=280, margin=dict(l=0, r=80, t=10, b=0),
                                xaxis=dict(gridcolor='rgba(255,255,255,0.04)', tickformat='.0%', tickfont=dict(color='#8A9BB5'), range=[0, max(metrics_df['Accuracy']) * 1.15]),
                                yaxis=dict(gridcolor='rgba(255,255,255,0)', tickfont=dict(color='#8A9BB5')))
            st.plotly_chart(fig_m, use_container_width=True)

        if show_advanced:
            st.markdown("""<div class="section-header"><span class="section-icon">🔬</span>Feature Correlation</div>
            <p class="section-sub">Heatmap of model input features</p>""", unsafe_allow_html=True)
            corr = df[['neutral','home_goals_avg_5','away_goals_avg_5','home_goals_conceded_avg_5',
                       'away_goals_conceded_avg_5','home_form_5','away_form_5','rank_diff',
                       'tournament_weight','time_weight']].corr()
            fig_c = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
            fig_c.update_layout(**plotly_theme(), margin=dict(l=0, r=0, t=10, b=0))
            fig_c.update_traces(textfont=dict(size=9, color='white'))
            st.plotly_chart(fig_c, use_container_width=True)

        if show_preview:
            with st.expander('📋 Dataset Sample'):
                st.dataframe(
                    df[['date','home_team','away_team','home_score','away_score','tournament','match_result']].head(20),
                    use_container_width=True
                )

    # ── PREDICTIONS ────────────────────────────────────────
    elif tab_selection == 'Predictions':
        st.markdown('<div class="nav-pill">AI Engine · Predictions</div>', unsafe_allow_html=True)
        st.markdown("""<div class="section-header"><span class="section-icon">🔮</span>Match Prediction Engine</div>
        <p class="section-sub">Select two nations and a model to generate a data-driven outcome forecast.</p>""", unsafe_allow_html=True)

        pred_col1, pred_col2 = st.columns([1, 1])

        with pred_col1:
            home_team = st.selectbox('🏠 Home / Team A', sorted(df['home_team'].unique()), key='home_select')
            away_team = st.selectbox('✈️ Away / Team B', sorted(df['away_team'].unique()), key='away_select')
            model_name = st.selectbox('🤖 Prediction Model', list(models.keys()), index=0)

            if home_team != away_team:
                st.markdown(f"""
                <div class="matchup-vs">
                    <span class="matchup-team">{home_team}</span>
                    <span class="matchup-sep">VS</span>
                    <span class="matchup-team">{away_team}</span>
                </div>
                """, unsafe_allow_html=True)

                if st.button('⚡ Generate Prediction', use_container_width=True, type='primary'):
                    row = row_for_matchup(df, home_team, away_team)
                    if row is None:
                        st.error('❌ No historical data for this matchup.')
                    else:
                        model, accuracy = models[model_name]
                        result = predict_match(model, row)
                        if result is None:
                            st.error('❌ Prediction generation failed.')
                        else:
                            predicted, probs = result
                            label, color, label_text = format_prediction_outcome(predicted, home_team, away_team)
                            prob_summary = build_prediction_summary(home_team, away_team, probs)

                            st.markdown(f"""
                            <div class="prediction-result" style="background:linear-gradient(135deg,{color}22,{color}06);border:1px solid {color}44;">
                                <div class="prediction-outcome" style="color:{color};">{label}</div>
                                <div class="prediction-meta" style="color:{color}BB;">
                                    Model: <strong>{model_name}</strong> &nbsp;·&nbsp; Accuracy: <strong>{accuracy:.1%}</strong>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            # Probability bars
                            bars = [
                                ('Home Win', prob_summary['Home Win'], '#00E5A0'),
                                ('Draw', prob_summary['Draw'], '#FFD700'),
                                ('Away Win', prob_summary['Away Win'], '#FF6B35'),
                            ]
                            for bar_label, bar_val, bar_color in bars:
                                if bar_val is not None:
                                    pct = int(bar_val * 100)
                                    st.markdown(f"""
                                    <div class="prob-bar-wrap">
                                        <div class="prob-bar-label">
                                            <span>{bar_label}</span>
                                            <span style="font-family:var(--font-mono);color:{bar_color};">{bar_val:.1%}</span>
                                        </div>
                                        <div class="prob-bar-track">
                                            <div class="prob-bar-fill" style="width:{pct}%;background:{bar_color};"></div>
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)

                            st.markdown('<div style="margin-top:16px;"></div>', unsafe_allow_html=True)
                            st.markdown(f"""
                            <div style="background:var(--bg-card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;font-family:var(--font-mono);font-size:0.78rem;color:var(--text-secondary);">
                                Rank Δ: <span style="color:var(--accent-blue);">{row.iloc[0]['rank_diff']:.1f}</span> &nbsp;·&nbsp;
                                Home Form: <span style="color:var(--accent-green);">{row.iloc[0]['home_form_5']:.1f}</span> &nbsp;·&nbsp;
                                Away Form: <span style="color:var(--accent-orange);">{row.iloc[0]['away_form_5']:.1f}</span>
                            </div>
                            """, unsafe_allow_html=True)
            else:
                st.warning('Select two different teams.')

        with pred_col2:
            if home_team != away_team:
                st.markdown("""<div class="section-header" style="font-size:1.1rem;"><span class="section-icon">📈</span>Team Momentum</div>""", unsafe_allow_html=True)
                for team, label in [(home_team, '🏠'), (away_team, '✈️')]:
                    stats = get_last_matches(df, team, df['date'].max(), n=5)
                    with st.expander(f'{label} {team} — Last 5 Matches'):
                        if not stats.empty:
                            st.dataframe(stats[['date','home_team','away_team','home_score','away_score']].head(10), use_container_width=True)
                        else:
                            st.info('No recent data.')

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("""<div class="section-header"><span class="section-icon">🏟️</span>Full Tournament Projection</div>
        <p class="section-sub">Simulate the complete bracket from group stage to the Final using your selected model.</p>""", unsafe_allow_html=True)

        if st.button('🏆 Simulate Full Bracket', use_container_width=True, type='primary'):
            model_nm = model_name if 'model_name' in dir() else list(models.keys())[0]
            bracket = build_knockout_bracket(df, group_stage_data, models[model_nm][0])
            if bracket is None:
                st.warning('At least 8 groups are required.')
            else:
                st.markdown(f"""
                <div class="champion-banner">
                    <div class="champion-label">🏆 Predicted World Cup Champion</div>
                    <div class="champion-name">{bracket['winner'] or 'TBD'}</div>
                </div>
                """, unsafe_allow_html=True)

                r16c, qfc, sfc, finc = st.columns(4)
                for col, stage_label in [(r16c, 'Round of 16'), (qfc, 'Quarterfinals'), (sfc, 'Semifinals'), (finc, 'Final')]:
                    data_map = {'Round of 16': bracket['round16'], 'Quarterfinals': bracket['quarterfinals'],
                                'Semifinals': bracket['semifinals'], 'Final': bracket['final']}
                    with col:
                        st.markdown(f'<div class="stage-label">{stage_label}</div>', unsafe_allow_html=True)
                        for m in data_map[stage_label]:
                            st.markdown(f"""
                            <div class="bracket-match">
                                <div class="bracket-teams">{m.get('Home','?')} vs {m.get('Away','?')}</div>
                                <div class="bracket-winner">→ {m.get('Winner','TBD')}</div>
                                <div class="bracket-conf">{m.get('Confidence','N/A')}</div>
                            </div>
                            """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("""<div class="section-header"><span class="section-icon">🧠</span>All Model Predictions</div>
        <p class="section-sub">Predicted World Cup winner per trained classifier</p>""", unsafe_allow_html=True)
        winner_table = build_model_winner_table(df, group_stage_data, models)
        st.dataframe(winner_table, use_container_width=True)

    # ── SIMULATION ──────────────────────────────────────────
    elif tab_selection == 'Simulation':
        st.markdown('<div class="nav-pill">Group Stage · Simulator</div>', unsafe_allow_html=True)
        st.markdown("""<div class="section-header"><span class="section-icon">🌍</span>2026 World Cup Group Stage</div>
        <p class="section-sub">Full group-stage simulation using the highest-accuracy model.</p>""", unsafe_allow_html=True)

        if not group_stage_data.empty:
            best_model_name = max(models.items(), key=lambda x: x[1][1])[0]
            best_model, _ = models[best_model_name]

            with st.spinner('Simulating all group matches…'):
                points_table = simulate_group_stage(df, group_stage_data, best_model)

            st.markdown("""<div class="section-header" style="font-size:1.1rem;"><span>📊</span>Predicted Group Standings</div>""", unsafe_allow_html=True)
            st.dataframe(points_table.style.highlight_max(subset=['points'], color='rgba(0,229,160,0.18)'), use_container_width=True)

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("""<div class="section-header" style="font-size:1.1rem;"><span>📋</span>Fixture Predictions</div>""", unsafe_allow_html=True)

            fixture_predictions = []
            for group in sorted(group_stage_data['Group'].unique()):
                teams = sorted(group_stage_data.query('Group == @group')['Team'].unique())
                for i in range(len(teams)):
                    for j in range(i + 1, len(teams)):
                        home = teams[i]
                        away = teams[j]
                        matchup_row = row_for_matchup(df, home, away)
                        if matchup_row is None:
                            continue
                        result = predict_match(best_model, matchup_row)
                        if result is None:
                            continue
                        predicted, probs = result
                        _, color, label_text = format_prediction_outcome(predicted, home, away)
                        fixture_predictions.append({
                            'Group': group, 'Home': home, 'Away': away,
                            'Prediction': label_text,
                            'Confidence': f'{max(probs.values()):.1%}'
                        })

            if fixture_predictions:
                st.dataframe(pd.DataFrame(fixture_predictions), use_container_width=True)
            else:
                st.info('No fixture predictions available.')

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("""<div class="section-header" style="font-size:1.1rem;"><span>🗂️</span>Group Composition</div>""", unsafe_allow_html=True)
            groups_info = group_stage_data[['Team', 'Group']].drop_duplicates()
            cols = st.columns(4)
            for idx, group in enumerate(sorted(groups_info['Group'].unique())):
                teams = groups_info[groups_info['Group'] == group]['Team'].tolist()
                with cols[idx % 4]:
                    st.markdown(f"""
                    <div class="stat-card" style="margin-bottom:12px;">
                        <div class="stat-label">Group {group}</div>
                        <div style="font-family:var(--font-body);font-size:0.85rem;color:var(--text-secondary);line-height:1.8;">
                            {'<br>'.join(teams)}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    # ── GLOSSARY ───────────────────────────────────────────
    elif tab_selection == 'Analytics Dictionary':
        st.markdown('<div class="nav-pill">Reference · Glossary</div>', unsafe_allow_html=True)
        display_glossary_section()

    # Footer
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;font-family:var(--font-mono);font-size:0.72rem;color:var(--text-muted);letter-spacing:0.1em;">
        ⚽ WORLD CUP ANALYTICS PRO &nbsp;·&nbsp; DATA-DRIVEN SPORTS INTELLIGENCE &nbsp;·&nbsp; BUILT WITH STREAMLIT & ML
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()