# ⚽ UI Documentation - World Cup Analytics Pro

## Architecture

**Two-Module Professional Design**

- **`train_model.py`** - Model Training Pipeline
  - Data loading & preprocessing
  - Feature engineering (rolling averages, form, rankings)
  - Trains 5 ML models (LR, DT, MLP, RF, XGBoost)
  - Saves models as pickle files

- **`app.py`** - Main Streamlit Dashboard
  - Loads pre-trained models
  - Interactive predictions
  - Real-time visualizations
  - World Cup simulations

## Dashboard Tabs

### 📊 Dashboard

- **Metrics Row**: Total matches, teams, years, best model
- **Tournament Chart**: Top 10 tournaments by match count (blue gradient)
- **Team Performance**: Top 10 teams by goal average (red gradient)
- **Model Comparison**: Accuracy scores for all 5 models (viridis scale)
- **Feature Heatmap** (optional): Correlation matrix of input features
- **Data Preview** (expandable): First 20 matches sample

### 🔮 Predictions

- **Select Teams**: Choose home and away teams from dropdown
- **Choose Model**: 5 trained models to choose from
- **Prediction Result**: Colored outcome (green=home, orange=away, gold=draw)
- **Team Stats**: Last 5 matches for both teams shown side-by-side

### 🌍 Simulation

- **Group Stage Standings**: Predicted 2026 World Cup results
- **Points Table**: Simulated group stage with calculated points
- **Groups Overview**: Teams organized by group (A-H)

### 📚 Analytics Dictionary

- **15+ Metrics**: Goals Avg, Form, Rankings, xG, Possession, etc.
- **Searchable**: Select term from dropdown to view definition
- **Full Glossary**: Expandable section with all terms

## Data Features (10 Input Variables)

| Feature                   | Description                                      | Range        |
| ------------------------- | ------------------------------------------------ | ------------ |
| neutral                   | Venue type (0=home, 1=neutral)                   | 0-1          |
| home_goals_avg_5          | Home team 5-match avg goals                      | 0-5          |
| away_goals_avg_5          | Away team 5-match avg goals                      | 0-5          |
| home_goals_conceded_avg_5 | Home team 5-match avg conceded                   | 0-5          |
| away_goals_conceded_avg_5 | Away team 5-match avg conceded                   | 0-5          |
| home_form_5               | Home team 5-match form score                     | -5 to +5     |
| away_form_5               | Away team 5-match form score                     | -5 to +5     |
| rank_diff                 | FIFA ranking difference                          | -200 to +200 |
| tournament_weight         | Match importance (1.0 competitive, 0.0 friendly) | 0-1          |
| time_weight               | Exponential decay weight (recent matches higher) | 0-1          |

## Models Trained

| Model               | Accuracy | Speed        | Use Case          |
| ------------------- | -------- | ------------ | ----------------- |
| Logistic Regression | ~58%     | ⚡ Very Fast | Baseline          |
| Decision Tree       | ~60%     | ⚡ Very Fast | Interpretable     |
| MLP Neural Network  | ~62%     | 🐢 Slow      | Deep learning     |
| Random Forest       | ~64%     | ⚙️ Fast      | Ensemble          |
| **XGBoost**         | **~70%** | ⚙️ Medium    | **Best accuracy** |

## Quick Start

### 1. Train Models (First Time Only)

```powershell
.\venv\Scripts\Activate.ps1
python train_model.py
```

Generates 5 `model_*.pkl` files (~2-5 minutes)

### 2. Launch Dashboard

```powershell
streamlit run app.py
```

Opens at `http://localhost:8501`

## Color Scheme

- **Blue (#1f77b4)**: Headers, primary branding
- **Green (#00cc00)**: Home team wins
- **Orange (#ff6600)**: Away team wins
- **Gold (#ffcc00)**: Draws
- **Gray (#555, #999)**: Secondary text

## Performance

- **First Load**: 30-60 seconds
- **Predictions**: <1 second
- **Simulations**: 5-10 seconds
- **Data Cached**: Subsequent loads instant

## Files Required

```
International_matches.csv    ← Match results 2000-2026
fifa_ranking_full.csv        ← FIFA rankings data
2026_world_cup_matchups.csv  ← Group stage info
```

## Generated Files

```
model_logistic_regression.pkl
model_decision_tree.pkl
model_mlp_neural_net.pkl
model_random_forest.pkl
model_xgboost.pkl
```

## For Presentations

✅ Pre-train models before showing (avoid wait time)  
✅ Use Dashboard tab for overview  
✅ Show Predictions tab for interactivity  
✅ Try common teams (Brazil, France, Germany)  
✅ Mention XGBoost's superior accuracy  
✅ Explain feature engineering in Analytics Dictionary

---

**Status**: Production Ready ✅
