# 🚀 Run Guide - World Cup Analytics Pro

## Project Structure

```
majoproj/
├── app.py                          # Main Streamlit dashboard
├── train_model.py                  # Model training pipeline
├── requirements.txt                # Python dependencies
├── README_UI.md                    # UI documentation
├── run.md                          # This file
│
├── model_*.pkl                     # Trained models (generated after training)
│
├── International_matches.csv       # Match data (2021-2026)
├── fifa_ranking_full.csv          # FIFA rankings data
├── 2026_world_cup_matchups.csv    # World Cup group stage data
│
├── assets/                         # Images and static files
│   ├── stadium.jpg
│   ├── fifa_logo.png
│   └── bg.jpg
│
└── .venv/                          # Virtual environment
```

## Prerequisites

- Python 3.10+
- pip (Python package manager)
- 500MB free disk space

## Setup Instructions

### 1. Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If you get an execution policy error, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## Running the Application

### First Time: Train Models

```powershell
python train_model.py
```

**Expected output:**

- Training progress for 5 models (LR, DT, MLP, RF, XGBoost)
- Model accuracy scores
- Saved pickle files: `model_*.pkl`

**Typical training time:** 2-5 minutes

### Launch the Dashboard

```powershell
streamlit run app.py
```

The dashboard opens automatically at:

```
http://localhost:8501
```

## Features

### 📊 Dashboard Tab

- **Metrics Overview**: Total matches, teams, years covered, best model
- **Tournament Distribution**: Top 10 tournaments by match count
- **Team Performance**: Top 10 teams by goal average
- **Model Comparison**: Accuracy scores for all trained models
- **Advanced Stats**: Feature correlation heatmap (optional)
- **Data Preview**: Sample of processed dataset (optional)

### 🔮 Predictions Tab

- **Select Teams**: Choose home and away teams
- **Choose Model**: Select from 5 trained models
- **Generate Prediction**: Get match outcome with probabilities
- **Team Stats**: View last 5 matches for both teams

### 🌍 Simulation Tab

- **Group Stage Simulation**: Simulated 2026 World Cup standings
- **Points Calculation**: Based on best model predictions
- **Group Overview**: Teams organized by group

### 📚 Analytics Dictionary

- **15+ Metrics**: Definitions and explanations
- **Searchable**: Look up specific terms
- **Reference Guide**: For presentation and analysis

## Training Details

### Models Trained

1. **Logistic Regression** - Fast, interpretable baseline
2. **Decision Tree** - Rule-based predictions
3. **MLP Neural Network** - Deep learning approach
4. **Random Forest** - Ensemble of decision trees
5. **XGBoost** - Gradient boosting (usually best accuracy)

### Features Used (10 total)

- Neutral venue flag
- 5-match goal average (home/away)
- 5-match goals conceded average (home/away)
- 5-match form score (home/away)
- FIFA ranking difference
- Tournament importance weight
- Time decay weight

### Dataset

- **Time Period**: 2021-2026
- **Training Data**: Before 2025-01-01
- **Test Data**: 2025-01-01 onwards
- **Total Matches**: ~600+ international matches

## Troubleshooting

### Issue: "No trained models found"

**Solution**: Run `python train_model.py` first to train models

### Issue: "ModuleNotFoundError" when running app.py

**Solution**: Ensure virtual environment is activated and requirements installed

```powershell
python -m pip install -r requirements.txt
```

### Issue: "Port 8501 already in use"

**Solution**: Kill existing Streamlit process or specify different port

```powershell
streamlit run app.py --server.port 8502
```

### Issue: Models take too long to train

**Solution**: This is normal for first run. XGBoost takes 1-2 minutes alone. Subsequent runs use cached models.

### Issue: Prediction fails for a matchup

**Solution**: Not all team combinations have training data. Try common teams (Brazil, Germany, etc.)

## Tips for Presentation

1. **Pre-train Models**: Run `python train_model.py` before presentation to avoid wait time
2. **Familiarize with Controls**: Navigate through all tabs before presenting
3. **Try Common Teams**: Brazil, France, Germany, Argentina have best data coverage
4. **Use Dashboard Tab**: Starts with overview - best for introducing project
5. **Show Predictions Tab**: Interactive demo impresses audiences
6. **Mention Models**: XGBoost typically has highest accuracy

## Performance Notes

- **First Load**: 30-60 seconds (loads all data)
- **Predictions**: < 1 second per prediction (after initial load)
- **Simulations**: 5-10 seconds (predicts 16+ group stage matches)

## Files Generated During Training

```
model_logistic_regression.pkl
model_decision_tree.pkl
model_mlp_neural_net.pkl
model_random_forest.pkl
model_xgboost.pkl
```

## Deactivate Virtual Environment

When done, exit Streamlit (Ctrl+C) and deactivate:

```powershell
deactivate
```

---

**Last Updated**: May 8, 2026  
**Version**: 1.0  
**Status**: Production Ready ✅
