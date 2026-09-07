"""Predikerer antall ledige sykler én time frem for målstasjonene.

Kjøres fra prosjektrot med:  python -m src.predict
"""

import math
import pickle
import sys

import numpy as np
import pandas as pd

from src import config

TARGET_STATIONS = config.TARGET_STATIONS
FEATURE_COLS = config.FEATURE_COLS


# må runde opp tidspunkt til neste hele time i UTC, for å bruke til å finne timen vi bygger features for.
def round_up_to_next_hour(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.to_datetime(ts, utc=True)
    next_hour = (ts.floor("h") + pd.Timedelta(hours=1))
    return next_hour.tz_convert("UTC")

def main():

    # 1. laste inn filene
    config.require_raw_data()
    stations = pd.read_csv(config.STATIONS_CSV)
    trips = pd.read_csv(config.TRIPS_CSV)
    weather = pd.read_csv(config.WEATHER_CSV)


    # 2. finn siste tidsstempel på tvers av filene og rund opp
    ts = []
    if "timestamp" in stations.columns: ts.append(pd.to_datetime(stations["timestamp"], utc=True, errors="coerce").max())
    for c in ("started_at", "ended_at"):
        if c in trips.columns: 
            ts.append(pd.to_datetime(trips[c], utc=True, errors="coerce").max())
    if "timestamp" in weather.columns: 
        ts.append(pd.to_datetime(weather["timestamp"], utc=True, errors="coerce").max())

    ts = [t for t in ts if pd.notnull(t)]
    if not ts:
        print("Fant ingen gyldige tidsstempler.")
        sys.exit(1)
    
    latest = max(ts)
    origin = round_up_to_next_hour(latest)
    predict_for = origin + pd.Timedelta(hours=1) #origin + 1 time

    # 3. Bygg features ved origin tid
    stations["timestamp"] = pd.to_datetime(stations["timestamp"], utc=True, errors="coerce")
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True, errors="coerce")

    # filtrer bort radet etter origin
    stations_filtered = stations[stations["timestamp"] <= origin].copy()
    stations_filtered = stations_filtered.sort_values(["station", "timestamp"])

    #fyll ut manglende verdier for hver stasjon
    stations_filtered["free_bikes"] = stations_filtered.groupby("station")["free_bikes"].ffill()
    #stations_filtered["free_spots"] = stations_filtered.groupby("station")["free_spots"].ffill()

    #få siste registrering før origin for hver stasjon
    station_origin = (
        stations_filtered.sort_values(["station", "timestamp"])
        .groupby("station")
        .tail(1)[["station", "free_bikes", "free_spots"]]
    )

    weather_origin = weather[weather["timestamp"] <= origin].sort_values("timestamp").tail(1)
    
    temperature = weather_origin["temperature"].iloc[0] if not weather_origin.empty else np.nan
    wind_speed = weather_origin["wind_speed"].iloc[0] if not weather_origin.empty else np.nan
    precipitation = weather_origin["precipitation"].iloc[0] if not weather_origin.empty else np.nan

    #avreiser og ankomst i timen før origin, dep_prev_hour, arr_prev_hour
    trips["started_at"] = pd.to_datetime(trips["started_at"], utc=True, errors="coerce")
    trips["ended_at"] = pd.to_datetime(trips["ended_at"], utc=True, errors="coerce")

    start_prev_hour = origin - pd.Timedelta(hours=1)

    departures = trips[(trips["started_at"] > start_prev_hour) & 
                       (trips["started_at"] <= origin)].groupby("start_station_name").size().rename("dep_prev_hour")
    arrivals = trips[(trips["ended_at"] > start_prev_hour) & 
                     (trips["ended_at"] <= origin)].groupby("end_station_name").size().rename("arr_prev_hour")

    # slå sammen stasjon og dep/arr forrige time
    X = (
        station_origin
        .merge(departures, left_on="station", right_index=True, how="left") \
        .merge(arrivals, left_on="station", right_index=True, how="left")
        )
    
    #hvis stasjonen ikke har avanger eller ankomster forrige time, gir denne NaN, tolker som 0
    X["dep_prev_hour"] = X["dep_prev_hour"].fillna(0).astype(int)
    X["arr_prev_hour"] = X["arr_prev_hour"].fillna(0).astype(int)

    # kapasitet og fyllingsgrad
    capacity = X["free_bikes"] + X["free_spots"]
    X["bike_fill_ratio"] = np.where(capacity > 0, X["free_bikes"]/ capacity, 0.0)

    # tidsfeatures for starttimen
    hour = origin.tz_convert("UTC").hour
    X["weekday"] = origin.tz_convert("UTC").weekday()
    X["hour_sin"] = math.sin(2*math.pi*hour/24.0)
    X["hour_cos"] = math.cos(2*math.pi*hour/ 24.0)

    #månedsfeatures
    month = origin.tz_convert("UTC").month
    X["month_sin"] = math.sin(2*math.pi*month / 12.0)
    X["month_cos"] = math.cos(2*math.pi*month / 12.0)
    X["is_winter"] = int(month in [12, 1, 2])

    X["temperature"] = temperature
    X["wind_speed"] = wind_speed
    X["precipitation"] = precipitation

    hour_utc = origin.tz_convert("UTC").hour
    weekday_utc = origin.tz_convert("UTC").weekday()

    X['is_rush'] = int(hour_utc in [7,8,9,15,16,17])
    X["is_weekend"] = int(weekday_utc >= 5)
    X["is_night"] = int(hour in [0,1,2,3,4,5])

    #beholde målstsjoner og kolonnerekkefølge
    X = X[X["station"].isin(TARGET_STATIONS)]
    if X.empty:
        print("Ingen målstasjoner funnet i dataene.")
        sys.exit(1)
    X = X[FEATURE_COLS].copy()


    # 4. laste inn modell
    if not config.MODEL_FILE.exists():
        print(f"Fant ikke {config.MODEL_FILE}. Kjør 'python -m src.train' først.")
        sys.exit(1)
    with open(config.MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    y = model.predict(X)

    # 5. print og lagre resultat
    out = X[["station", "free_bikes"]].rename(columns={"free_bikes":"current_free_bikes"})
    out["predicted_free_bikes_next_hour"] = np.round(y).astype(int)
    out = out.sort_values("station").reset_index(drop=True)

    # hjelpefunkjson, skrive ut tid i oslo tid
    def oslo_format(ts):
        ts =pd.to_datetime(ts, utc=True)
        return ts.tz_convert("Europe/Oslo").isoformat(timespec="seconds").replace("T", " ") 
    
    # utskrift likt i oppgavetekst (Fikk hjelp av chatgpt til å få denne utskriften riktig, måtte feilsøke en del for å få det riktig)
    print(f"Siste tidsstempel i data: {oslo_format(latest)}")
    print(f"Neste hele klokketime: {oslo_format(origin)}")
    print(f"Predikerer for tidspunkt: {oslo_format(predict_for)}\n")
    print(f"{'Stasjon':30s} {'Nåværende sykler':>18s} {'Predikerte sykler':>20s}")
    for _, r in out.iterrows():
        print(f"{r['station'][:30]:30s} {int(r['current_free_bikes']):18d} {int(r['predicted_free_bikes_next_hour']):20d}")


if __name__ == "__main__":
    main()    
    

