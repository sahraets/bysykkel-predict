
import pandas as pd
import pickle
import numpy as np

from sklearn import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor



TARGET = 'free_bikes_next_hour'

NUM_FEATURES = [
    "free_bikes", 
    "temperature", "wind_speed", 
    "precipitation", "dep_prev_hour", 
    "arr_prev_hour", "weekday",
    "bike_fill_ratio", 
    "hour_sin", "hour_cos",
    "is_rush", "is_weekend", "is_night",
    "month_sin", "month_cos", "is_winter"
]

CAT_FEATURES = ["station"]

def build_pipeline():
    preproc = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ("num", SimpleImputer(strategy="mean"), NUM_FEATURES)
],
    remainder="drop",
)
    gradient_b = GradientBoostingRegressor(
        n_estimators=500, 
        learning_rate=0.05, 
        max_depth=3, 
        random_state=0,
        )
    
    return make_pipeline(preproc, gradient_b)


def main(return_metrics: bool = False):
    SEED = 42
    np.random.seed(SEED)

    # 1. les inn data og sorter på hour
    df = pd.read_csv("model_ready.csv", parse_dates=["hour"])
    df = df.sort_values("hour").reset_index(drop=True)

    # 2.

    X = df[CAT_FEATURES + NUM_FEATURES].copy()
    y = df[TARGET].astype(float)
    
    # 3. splitte data, 70/15/15
    X_train, X_temp, y_train, y_temp = train_test_split(
          X, y, test_size=0.3, shuffle=False, random_state=0)
    
    X_val, X_test, y_val, y_test = train_test_split(
          X_temp, y_temp, test_size=0.5, shuffle=False, random_state=0)

    # 4. Preprosseserings-pipleine
    candidate = build_pipeline()
    candidate.fit(X_train, y_train)
    rmse_val = root_mean_squared_error(y_val, candidate.predict(X_val))
    

    # 5. Refit endelig modell på train+val og evaluer på test
    X_trval = pd.concat([X_train, X_val])
    y_trval = pd.concat([y_train, y_val])

    final_model = clone(candidate)
    final_model.fit(X_trval, y_trval)
    rmse_test = root_mean_squared_error(y_test, final_model.predict(X_test))
   
    
    # 6. Lagret modell
    with open("trained_model.pkl", "wb") as f:
          pickle.dump(final_model, f)

    if return_metrics:
          return {"val_rmse":rmse_val, "test_rmse":rmse_test}
    
    print(f"Validerings-RMSE: {rmse_val:.2f}")
    print(f"Test-RMSE: {rmse_test:.2f}")
    print("Lagret: trained_model.pkl")

if __name__ == "__main__":
        main()
