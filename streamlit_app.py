import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb


@st.cache_data
def load_matches(path='International_matches.csv'):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'], format='mixed', dayfirst=True, errors='coerce')
    df = df[df['date'] >= '2021-01-01'].copy()
    return df


@st.cache_data
def load_rankings(path='fifa_ranking_full.csv'):
    df = pd.read_csv(path)
    df['team'] = df['team'].astype(str).str.strip()
    return df


@st.cache_data
def load_group_stage(path='2026_world_cup_matchups.csv'):
    df = pd.read_csv(path)
    return df


def match_result(home_team, away_team, home_score, away_score):
    if home_score == away_score:
        return np.nan
    elif home_score < away_score:
        return away_team
    return home_team


def add_home_away_goals_avg(df):
    df_home = df[['date', 'home_team', 'home_score']].rename(columns={'home_team': 'team', 'home_score': 'goals'})
    df_away = df[['date', 'away_team', 'away_score']].rename(columns={'away_team': 'team', 'away_score': 'goals'})
    df_all = pd.concat([df_home, df_away]).sort_values(by='date')
    df_all['goals_avg_5'] = (
        df_all.groupby('team')['goals'].transform(lambda x: x.shift().rolling(5).mean())
    )
    df = df.merge(
        df_all[['date', 'team', 'goals_avg_5']],
        left_on=['date', 'home_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'goals_avg_5': 'home_goals_avg_5'}).drop(columns=['team'])
    df = df.merge(
        df_all[['date', 'team', 'goals_avg_5']],
        left_on=['date', 'away_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'goals_avg_5': 'away_goals_avg_5'}).drop(columns=['team'])
    return df


def add_home_away_conceded_avg(df):
    df_home = df[['date', 'home_team', 'away_score']].rename(columns={'home_team': 'team', 'away_score': 'goals'})
    df_away = df[['date', 'away_team', 'home_score']].rename(columns={'away_team': 'team', 'home_score': 'goals'})
    df_all = pd.concat([df_home, df_away]).sort_values(by='date')
    df_all['goals_avg_5'] = (
        df_all.groupby('team')['goals'].transform(lambda x: x.shift().rolling(5).mean())
    )
    df = df.merge(
        df_all[['date', 'team', 'goals_avg_5']],
        left_on=['date', 'home_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'goals_avg_5': 'home_goals_conceded_avg_5'}).drop(columns=['team'])
    df = df.merge(
        df_all[['date', 'team', 'goals_avg_5']],
        left_on=['date', 'away_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'goals_avg_5': 'away_goals_conceded_avg_5'}).drop(columns=['team'])
    return df


def add_form(df):
    df['home_result'] = np.where(
        df['home_score'] > df['away_score'], 1,
        np.where(df['home_score'] < df['away_score'], -1, 0)
    )
    df['away_result'] = -df['home_result']
    df_home = df[['date', 'home_team', 'home_result']].rename(columns={'home_team': 'team', 'home_result': 'result'})
    df_away = df[['date', 'away_team', 'away_result']].rename(columns={'away_team': 'team', 'away_result': 'result'})
    df_all = pd.concat([df_home, df_away]).sort_values(by=['team', 'date'])
    df_all['form_5'] = (
        df_all.groupby('team')['result'].transform(lambda x: x.shift().rolling(5, min_periods=1).sum())
    )
    df_all = df_all.drop_duplicates(subset=['team', 'date'], keep='last')
    df = df.merge(
        df_all[['date', 'team', 'form_5']],
        left_on=['date', 'home_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'form_5': 'home_form_5'}).drop(columns=['team'], errors='ignore')
    df = df.merge(
        df_all[['date', 'team', 'form_5']],
        left_on=['date', 'away_team'],
        right_on=['date', 'team'],
        how='left'
    ).rename(columns={'form_5': 'away_form_5'}).drop(columns=['team'], errors='ignore')
    return df


def add_time_weight(df):
    max_date = df['date'].max()
    df['days_diff'] = (max_date - df['date']).dt.days
    lambda_decay = 0.0015
    df['time_weight'] = np.exp(-lambda_decay * df['days_diff'])
    return df


def merge_rankings(df, rankings):
    df = df.assign(home_team_clean=df['home_team'].astype(str).str.strip())
    df = df.merge(
        rankings.assign(team_clean=rankings['team'].astype(str).str.strip()),
        left_on=['home_team_clean', 'year'],
        right_on=['team_clean', 'year'],
        how='left'
    ).rename(columns={'rank': 'home_rank'}).drop(columns=['team', 'team_clean', 'home_team_clean'], errors='ignore')
    df = df.assign(away_team_clean=df['away_team'].astype(str).str.strip())
    df = df.merge(
        rankings.assign(team_clean=rankings['team'].astype(str).str.strip()),
        left_on=['away_team_clean', 'year'],
        right_on=['team_clean', 'year'],
        how='left'
    ).rename(columns={'rank': 'away_rank'}).drop(columns=['team', 'team_clean', 'away_team_clean'], errors='ignore')
    return df


def prepare_model_data(df):
    df['rank_diff'] = df['home_rank'] - df['away_rank']
    df['match_result'] = np.where(
        df['winning_team'].isna(), 0,
        np.where(df['winning_team'] == df['home_team'], 1, -1)
    )
    df['tournament_weight'] = df['tournament'].apply(lambda x: 0.0 if x == 'Friendly' else 1.0)
    return df


@st.cache_data
def build_dataset():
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
def train_models(df):
    df_matches = df.copy()
    df_matches['neutral'] = df_matches['neutral'].astype(int)
    train = df_matches[df_matches['date'] < '2025-01-01'].fillna(0)
    test = df_matches[df_matches['date'] >= '2025-01-01'].fillna(0)
    x_cols = ['neutral', 'home_goals_avg_5', 'away_goals_avg_5', 'home_goals_conceded_avg_5',
              'away_goals_conceded_avg_5', 'home_form_5', 'away_form_5', 'rank_diff',
              'tournament_weight', 'time_weight']
    y_cols = ['match_result']
    X_train, y_train = train[x_cols], train[y_cols]
    X_test, y_test = test[x_cols], test[y_cols]
    models = {}

    lr = LogisticRegression(penalty='l1', solver='liblinear')
    lr.fit(X_train, y_train.values.ravel())
    models['Logistic Regression'] = (lr, accuracy_score(y_test, lr.predict(X_test)))

    dt = DecisionTreeClassifier(max_depth=16, max_features='sqrt')
    dt.fit(X_train, y_train.values.ravel())
    models['Decision Tree'] = (dt, accuracy_score(y_test, dt.predict(X_test)))

    nn = MLPClassifier(hidden_layer_sizes=(30, 30, 30), activation='logistic', solver='lbfgs', max_iter=500)
    nn.fit(X_train, y_train.values.ravel())
    models['MLP Neural Net'] = (nn, accuracy_score(y_test, nn.predict(X_test)))

    rf = RandomForestClassifier(max_depth=16, min_samples_leaf=1, min_samples_split=2,
                                n_estimators=100, random_state=12345)
    rf.fit(X_train, y_train.values.ravel())
    models['Random Forest'] = (rf, accuracy_score(y_test, rf.predict(X_test)))

    xg = xgb.XGBClassifier(n_estimators=1000, max_depth=8, use_label_encoder=False, eval_metric='mlogloss')
    y_train_xg = y_train.values.ravel() + 1
    y_test_xg = y_test.values.ravel() + 1
    xg.fit(X_train, y_train_xg)
    models['XGBoost'] = (xg, accuracy_score(y_test_xg, xg.predict(X_test)))

    return models, X_test, y_test, X_train, y_train


def get_last_matches(df, team, date, n=10):
    date = pd.to_datetime(date)
    team = str(team).strip().lower()
    df_temp = df.copy()
    df_temp['home_team'] = df_temp['home_team'].astype(str).str.strip().str.lower()
    df_temp['away_team'] = df_temp['away_team'].astype(str).str.strip().str.lower()
    team_matches = df_temp[(df_temp['date'] < date) & ((df_temp['home_team'] == team) | (df_temp['away_team'] == team))]
    return team_matches.sort_values(by='date', ascending=False).head(n)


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


def predict_match(model, row):
    if row is None:
        return None
    if isinstance(model, xgb.XGBClassifier):
        probabilities = model.predict_proba(row)[0]
        classes = model.classes_
        predicted = classes[np.argmax(probabilities)] - 1
    else:
        probabilities = model.predict_proba(row)[0]
        classes = model.classes_
        predicted = classes[np.argmax(probabilities)]
    return predicted, dict(zip(classes, probabilities))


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
        'Tackles Won': 'Number of successful defensive actions. Reflects defensive intensity.',
        'Clean Sheet': 'Match where a team concedes zero goals. Key defensive metric.',
        'Win Rate': 'Percentage of matches won. Primary measure of team success.',
    }


def display_glossary_section():
    st.subheader('📚 Sports Analytics Dictionary')
    st.markdown('Reference guide for key metrics and terminology used in this analysis.')
    glossary = get_sports_glossary()
    selected_term = st.selectbox('Select a metric to learn about', sorted(glossary.keys()))
    st.info(f'**{selected_term}**: {glossary[selected_term]}')
    with st.expander('View all terms'):
        for term, definition in sorted(glossary.items()):
            st.markdown(f'**{term}**: {definition}')


def main():
    st.set_page_config(page_title='⚽ World Cup Analytics Pro', layout='wide', initial_sidebar_state='expanded')
    
    with st.container():
        st.markdown("""
        <div style='text-align: center; padding: 20px;'>
            <h1 style='color: #1f77b4; font-size: 48px;'>⚽ World Cup Match Analytics Pro</h1>
            <p style='font-size: 18px; color: #555;'>AI-Powered Match Predictions & Performance Insights (2021-2026)</p>
        </div>
        """, unsafe_allow_html=True)

    df = build_dataset()
    models, X_test, y_test, X_train, y_train = train_models(df)

    with st.sidebar:
        st.markdown('## 🎛️ Dashboard Controls')
        tab_selection = st.radio('Select View:', ['Dashboard', 'Predictions', 'Simulation', 'Analytics Dictionary'], index=0)
        st.markdown('---')
        st.markdown('### Display Options')
        show_preview = st.checkbox('Show dataset preview', value=True)
        show_models = st.checkbox('Show model comparison', value=True)
        show_advanced = st.checkbox('Show advanced stats', value=False)

    if tab_selection == 'Dashboard':
        st.markdown('## 📊 Dashboard Overview')
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('📈 Total Matches', f'{len(df):,}', delta=None)
        with col2:
            st.metric('🎓 Training Samples', f'{len(X_train):,}', delta=None)
        with col3:
            st.metric('🧪 Test Samples', f'{len(X_test):,}', delta=None)
        with col4:
            best_model = max(models.items(), key=lambda x: x[1][1])
            st.metric('🏆 Best Model', best_model[0], delta=f"{best_model[1][1]:.1%}")

        st.markdown('---')
        
        col_viz1, col_viz2 = st.columns(2)
        
        with col_viz1:
            st.markdown('### 🏆 Top Tournaments by Match Count')
            top_tournaments = df['tournament'].value_counts().nlargest(10).reset_index()
            top_tournaments.columns = ['Tournament', 'Matches']
            fig1 = px.bar(top_tournaments, x='Matches', y='Tournament', orientation='h', 
                         color='Matches', color_continuous_scale='Blues',
                         title='', template='plotly_white')
            fig1.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col_viz2:
            st.markdown('### ⚡ Top Teams by Goal Average')
            team_summary = df[['home_team', 'home_score']].rename(columns={'home_team': 'team', 'home_score': 'score'})
            team_summary = pd.concat([team_summary, df[['away_team', 'away_score']].rename(columns={'away_team': 'team', 'away_score': 'score'})], ignore_index=True)
            country_info = team_summary.groupby('team')['score'].agg(['sum', 'count', 'mean']).reset_index().rename(columns={'sum': 'nb_goals', 'count': 'nb_matches', 'mean': 'goal_avg'})
            fig2 = px.bar(country_info.nlargest(10, 'goal_avg'), x='team', y='goal_avg',
                         color='goal_avg', color_continuous_scale='Reds',
                         title='', template='plotly_white')
            fig2.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig2, use_container_width=True)

        if show_models:
            st.markdown('### 🤖 Model Performance Comparison')
            metrics_df = pd.DataFrame([
                {'Model': name, 'Accuracy': acc}
                for name, (_, acc) in models.items()
            ]).sort_values(by='Accuracy', ascending=False)
            
            fig_metrics = px.bar(metrics_df, x='Accuracy', y='Model', orientation='h',
                                color='Accuracy', color_continuous_scale='Viridis',
                                title='', template='plotly_white')
            fig_metrics.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig_metrics, use_container_width=True)

        if show_advanced:
            st.markdown('### 🔬 Feature Correlation Heatmap')
            corr = df[['neutral', 'home_goals_avg_5', 'away_goals_avg_5', 'home_goals_conceded_avg_5',
                       'away_goals_conceded_avg_5', 'home_form_5', 'away_form_5', 'rank_diff',
                       'tournament_weight', 'time_weight']].corr()
            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                                title='', template='plotly_white', zmin=-1, zmax=1)
            st.plotly_chart(fig_corr, use_container_width=True)

        if show_preview:
            with st.expander('📋 View Dataset Sample'):
                st.dataframe(df[['date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'match_result']].head(20), use_container_width=True)

    elif tab_selection == 'Predictions':
        st.markdown('## 🔮 Match Prediction Engine')
        
        prediction_col1, prediction_col2 = st.columns([1, 1])
        
        with prediction_col1:
            st.markdown('### Select Teams')
            home_team = st.selectbox('🏠 Home Team', sorted(df['home_team'].unique()), key='home_select')
            away_team = st.selectbox('✈️ Away Team', sorted(df['away_team'].unique()), key='away_select')
            
            if home_team == away_team:
                st.warning('Please select different teams')
            else:
                st.markdown('### Choose Model')
                model_name = st.selectbox('🤖 Prediction Model', list(models.keys()), index=0, key='model_select')
                
                if st.button('🎯 Generate Prediction', use_container_width=True, type='primary'):
                    row = row_for_matchup(df, home_team, away_team)
                    if row is None:
                        st.error('❌ Could not find historical data for this matchup.')
                    else:
                        model, _ = models[model_name]
                        result = predict_match(model, row)
                        
                        if result is None:
                            st.error('❌ Prediction generation failed.')
                        else:
                            predicted, probs = result
                            
                            if predicted == 1:
                                outcome = f'🏆 {home_team} Wins'
                                color = '#00cc00'
                            elif predicted == -1:
                                outcome = f'🏆 {away_team} Wins'
                                color = '#ff6600'
                            else:
                                outcome = '🤝 Draw'
                                color = '#ffcc00'
                            
                            st.markdown(f'<h2 style="color: {color}; text-align: center;">{outcome}</h2>', unsafe_allow_html=True)
        
        with prediction_col2:
            if home_team != away_team:
                st.markdown('### Team Statistics')
                home_stats = get_last_matches(df, home_team, df['date'].max(), n=5)
                away_stats = get_last_matches(df, away_team, df['date'].max(), n=5)
                
                if not home_stats.empty:
                    st.markdown(f'**{home_team} - Last 5 Matches**')
                    st.dataframe(home_stats[['date', 'home_team', 'away_team', 'home_score', 'away_score']].head(), use_container_width=True)
                
                if not away_stats.empty:
                    st.markdown(f'**{away_team} - Last 5 Matches**')
                    st.dataframe(away_stats[['date', 'home_team', 'away_team', 'home_score', 'away_score']].head(), use_container_width=True)

    elif tab_selection == 'Simulation':
        st.markdown('## 🌍 2026 World Cup Group Stage Simulator')
        
        group_stage_data = load_group_stage()
        if not group_stage_data.empty:
            col_sim1, col_sim2 = st.columns([1.5, 1])
            
            with col_sim1:
                st.markdown('### Simulated Group Standings')
                points_table = simulate_group_stage(df, group_stage_data, models['Logistic Regression'][0])
                
                st.dataframe(points_table.style.highlight_max(subset=['points'], color='lightgreen'), use_container_width=True)
            
            with col_sim2:
                st.markdown('### Groups Overview')
                groups_info = group_stage_data[['Team', 'Group']].drop_duplicates()
                for group in sorted(groups_info['Group'].unique()):
                    teams = groups_info[groups_info['Group'] == group]['Team'].tolist()
                    st.markdown(f'**Group {group}**: {", ".join(teams)}')

    elif tab_selection == 'Analytics Dictionary':
        display_glossary_section()

    st.markdown('---')
    st.markdown('<div style="text-align: center; color: #999; font-size: 12px;">⚽ World Cup Analytics Pro | Data-Driven Sports Intelligence | Built with Streamlit & ML</div>', unsafe_allow_html=True)


def simulate_group_stage(df_clean, group_stage_data, model):
    points_table = group_stage_data[['Team', 'Group']].drop_duplicates().set_index('Team')
    points_table['points'] = 0
    predictions = []
    for group in sorted(group_stage_data['Group'].unique()):
        teams = sorted(group_stage_data.query('Group == @group')['Team'].unique())
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                home = teams[i]
                away = teams[j]
                row = row_for_matchup(df_clean, home, away)
                if row is None:
                    continue
                predicted, probs = predict_match(model, row)
                if predicted == 1:
                    points_table.loc[home, 'points'] += 3
                    result_text = f'{home} beats {away}'
                elif predicted == -1:
                    points_table.loc[away, 'points'] += 3
                    result_text = f'{away} beats {home}'
                else:
                    points_table.loc[home, 'points'] += 1
                    points_table.loc[away, 'points'] += 1
                    result_text = f'{home} draws {away}'
                predictions.append({'group': group, 'home': home, 'away': away, 'outcome': result_text, 'probabilities': probs})
    return points_table.sort_values(['Group', 'points'], ascending=[True, False])


if __name__ == '__main__':
    main()
