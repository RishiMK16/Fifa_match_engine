"""
Model Training Module
Handles data loading, preprocessing, and model training
Saves trained models as pickle files for use in the Streamlit app
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb


def load_matches(path='International_matches.csv'):
    """Load and filter international matches from 2021 onwards."""
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'], format='mixed', dayfirst=True, errors='coerce')
    df = df[df['date'] >= '2021-01-01'].copy()
    return df


def load_rankings(path='fifa_ranking_full.csv'):
    """Load FIFA rankings data."""
    df = pd.read_csv(path)
    df['team'] = df['team'].astype(str).str.strip()
    return df


def load_group_stage(path='2026_world_cup_matchups.csv'):
    """Load 2026 World Cup group stage matchups."""
    df = pd.read_csv(path)
    return df


def match_result(home_team, away_team, home_score, away_score):
    """Determine match winner."""
    if home_score == away_score:
        return np.nan
    elif home_score < away_score:
        return away_team
    return home_team


def add_home_away_goals_avg(df):
    """Add 5-match rolling average goals scored by home and away teams."""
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
    """Add 5-match rolling average goals conceded."""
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
    """Add 5-match rolling form score."""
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
    """Add exponential time decay feature."""
    max_date = df['date'].max()
    df['days_diff'] = (max_date - df['date']).dt.days
    lambda_decay = 0.0015
    df['time_weight'] = np.exp(-lambda_decay * df['days_diff'])
    return df


def merge_rankings(df, rankings):
    """Merge FIFA rankings with match data."""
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
    """Prepare data for model training."""
    df['rank_diff'] = df['home_rank'] - df['away_rank']
    df['match_result'] = np.where(
        df['winning_team'].isna(), 0,
        np.where(df['winning_team'] == df['home_team'], 1, -1)
    )
    df['tournament_weight'] = df['tournament'].apply(lambda x: 0.0 if x == 'Friendly' else 1.0)
    return df


def build_dataset():
    """Build complete processed dataset for training."""
    print('Loading raw match data...')
    df = load_matches()
    
    print('Processing match results...')
    df['winning_team'] = df.apply(
        lambda row: match_result(row['home_team'], row['away_team'], row['home_score'], row['away_score']),
        axis=1
    )
    
    print('Adding goal averages...')
    df = add_home_away_goals_avg(df)
    df = add_home_away_conceded_avg(df)
    
    print('Calculating form scores...')
    df = add_form(df)
    
    print('Adding time weights...')
    df = add_time_weight(df)
    
    print('Merging rankings...')
    df['year'] = df['date'].dt.year
    rankings = load_rankings()
    df = merge_rankings(df, rankings)
    
    print('Finalizing dataset...')
    df = df.dropna(subset=['home_rank', 'away_rank']).copy()
    df['home_rank'] = pd.to_numeric(df['home_rank'], errors='coerce')
    df['away_rank'] = pd.to_numeric(df['away_rank'], errors='coerce')
    df = prepare_model_data(df)
    
    return df


def train_models(df):
    """Train all models and return trained instances with accuracies."""
    print('\nPreparing training/test split...')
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
    
    print(f'Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}')
    models = {}

    print('\nTraining Logistic Regression...')
    lr = LogisticRegression(penalty='l1', solver='liblinear')
    lr.fit(X_train, y_train.values.ravel())
    acc_lr = accuracy_score(y_test, lr.predict(X_test))
    models['Logistic Regression'] = (lr, acc_lr)
    print(f'  Accuracy: {acc_lr:.4f}')

    print('Training Decision Tree...')
    dt = DecisionTreeClassifier(max_depth=16, max_features='sqrt')
    dt.fit(X_train, y_train.values.ravel())
    acc_dt = accuracy_score(y_test, dt.predict(X_test))
    models['Decision Tree'] = (dt, acc_dt)
    print(f'  Accuracy: {acc_dt:.4f}')

    print('Training MLP Neural Network...')
    nn = MLPClassifier(hidden_layer_sizes=(30, 30, 30), activation='logistic', solver='lbfgs', max_iter=500)
    nn.fit(X_train, y_train.values.ravel())
    acc_nn = accuracy_score(y_test, nn.predict(X_test))
    models['MLP Neural Net'] = (nn, acc_nn)
    print(f'  Accuracy: {acc_nn:.4f}')

    print('Training Random Forest...')
    rf = RandomForestClassifier(max_depth=16, min_samples_leaf=1, min_samples_split=2,
                                n_estimators=100, random_state=12345)
    rf.fit(X_train, y_train.values.ravel())
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    models['Random Forest'] = (rf, acc_rf)
    print(f'  Accuracy: {acc_rf:.4f}')

    print('Training XGBoost...')
    xg = xgb.XGBClassifier(n_estimators=1000, max_depth=8, use_label_encoder=False, eval_metric='mlogloss')
    y_train_xg = y_train.values.ravel() + 1
    y_test_xg = y_test.values.ravel() + 1
    xg.fit(X_train, y_train_xg)
    acc_xg = accuracy_score(y_test_xg, xg.predict(X_test))
    models['XGBoost'] = (xg, acc_xg)
    print(f'  Accuracy: {acc_xg:.4f}')

    return models, X_test, y_test, X_train, y_train


def save_models(models):
    """Save trained models to pickle files."""
    print('\nSaving trained models...')
    for model_name, (model, accuracy) in models.items():
        filename = f"model_{model_name.lower().replace(' ', '_')}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump((model, accuracy), f)
        print(f'  Saved: {filename}')


def load_models():
    """Load trained models from pickle files."""
    models = {}
    model_files = Path('.').glob('model_*.pkl')
    for file in model_files:
        with open(file, 'rb') as f:
            model, accuracy = pickle.load(f)
            model_name = file.stem.replace('model_', '').replace('_', ' ').title()
            models[model_name] = (model, accuracy)
    return models


def main():
    """Main training pipeline."""
    print('=' * 60)
    print('WORLD CUP MATCH PREDICTION MODEL TRAINING')
    print('=' * 60)
    
    # Build dataset
    df = build_dataset()
    print(f'\nDataset shape: {df.shape}')
    print(f'Date range: {df["date"].min()} to {df["date"].max()}')
    
    # Train models
    models, X_test, y_test, X_train, y_train = train_models(df)
    
    # Save models
    save_models(models)
    
    # Print summary
    print('\n' + '=' * 60)
    print('TRAINING COMPLETE')
    print('=' * 60)
    print('\nModel Performance Summary:')
    for model_name, (_, accuracy) in sorted(models.items(), key=lambda x: x[1][1], reverse=True):
        print(f'  {model_name}: {accuracy:.2%}')
    print('\n✅ All models saved as pickle files in current directory')


if __name__ == '__main__':
    main()
