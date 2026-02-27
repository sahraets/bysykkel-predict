import pandas as pd
import numpy as np


def main():
    #  sett random seed
    SEED = 42
    np.random.seed(SEED)

    #  Les inn rådata
    stations = pd.read_csv("stations.csv")
    trips = pd.read_csv("trips.csv")
    weather = pd.read_csv("weather.csv")

    #  Target stations
    target_stations = [
    'Møllendalsplass', 'Torgallmenningen', 'Grieghallen', 'Høyteknologisenteret', 'Studentboligene',
    'Akvariet', 'Damsgårdsveien 71', 'Dreggsallmenningen Sør', 'Florida Bybanestopp'
    ]

    stations = stations[stations['station'].isin(target_stations)].copy()

    #  Konverterer tidspunkter til datetime
    stations["timestamp"] = pd.to_datetime(stations["timestamp"], utc=True, errors='coerce')
    trips["started_at"] = pd.to_datetime(trips["started_at"], utc=True, errors='coerce')
    trips["ended_at"] = pd.to_datetime(trips["ended_at"], utc=True, errors='coerce' )
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True, errors='coerce')


    #  timenivå per stasjon
    stations['hour'] = stations['timestamp'].dt.floor('h')
    stations_hourly = (stations.sort_values("timestamp").groupby(['station', 'hour'], as_index=False)
                   .last()) # siste observasjon i denne timen
    
    #finne alle timer som finnes 
    all_hours = (
        stations_hourly[["hour"]]
        .drop_duplicates() #beholde unike tidspunkt
        .set_index('hour')
        .resample('h')
        .asfreq()
        .index
    )

    full=[]# samle tidsseriene

    # gå gjennom hver stasjon og legg på den fullstendige tidsaksen
    for station in stations_hourly['station'].unique():
        temp = (
            stations_hourly[stations_hourly['station'] == station]
            .set_index('hour').reindex(all_hours))
        temp['station'] = station
        temp[['free_bikes', 'free_spots']] = temp[['free_bikes', 'free_spots']].ffill() #LOCF
        full.append(temp.reset_index().rename(columns={'index':'hour'}))

    stations_hourly = pd.concat(full, ignore_index=True) #slår sammen alle stasjonene til ett datasett


    #  lage label: free bikes en time frem
    stations_hourly['free_bikes_next_hour'] = (stations_hourly.
                                           groupby('station')['free_bikes'].shift(-1))
    stations_hourly = stations_hourly.dropna(subset=['free_bikes_next_hour']) #dropper rader der label er NaN

    #  klargjørt weather data til timesnivå(mean temp/vind, sum nedbør, håndtere NaN)
    weather = weather.sort_values('timestamp').rename(columns={'timestamp':'hour'}) 
    weather_hourly = (
        weather.set_index('hour')
        .resample('h')
        .agg({
            'temperature':'mean',
            'wind_speed':'mean',
            'precipitation':'sum'
        }).reset_index()
    )
    weather_hourly['precipitation'] = weather_hourly["precipitation"].fillna(0)

    # synkroniserer stasjonsdata og værdata på tid, fyller inn tidligere værmåling hvis den er tom
    df = pd.merge_asof(
        stations_hourly.sort_values('hour'),
        weather_hourly.sort_values('hour'),
        on='hour',
        direction='backward'
    )
    # fyll inn manglende værverdier etter mergeasof
    df[['temperature', 'wind_speed']] = df[['temperature', 'wind_speed']].ffill()
    df['precipitation'] = df['precipitation'].fillna(0)

    # avganger og ankomster per time
    trips['hour_start'] = trips['started_at'].dt.floor('h')
    trips['hour_end'] = trips['ended_at'].dt.floor('h')

    departures = (
        trips.groupby(['start_station_name', 'hour_start'])
     
        .size().reset_index(name='dep_last_hour')
        .rename(columns={'start_station_name':'station','hour_start':'hour'})
    )
    arrivals = (
        trips.groupby(['end_station_name', 'hour_end'])
        .size().reset_index(name='arr_last_hour')
        .rename(columns={'end_station_name':'station', 'hour_end':'hour'})
    )

    #hvor mange avganger og ankomster som skjedde per time per stasjon
    df = df.merge(departures, on=['station','hour'], how='left')
    df = df.merge(arrivals, on=['station', 'hour'], how='left')
    df['dep_last_hour'] = df['dep_last_hour'].fillna(0).astype(int) #timer uten aktivitet får 0, istedenfor NaN
    df['arr_last_hour'] = df['arr_last_hour'].fillna(0).astype(int)

    #sorter per stasjon og time først
    df = df.sort_values(['station', 'hour'])

    #laggede tellere (forrige time), for å bruke som features
    df['dep_prev_hour'] = df.groupby('station')['dep_last_hour'].shift(1).fillna(0).astype(int)
    df['arr_prev_hour'] = df.groupby('station')['arr_last_hour'].shift(1).fillna(0).astype(int)

    #tidsfeatures
    df['weekday'] = df['hour'].dt.weekday
    df['hour_of_day'] = df['hour'].dt.hour #eksporteres ikke, men brukes videre i features

    df["is_rush"] = ((df["hour_of_day"].between(7,9) | df["hour_of_day"].between(15,17))).astype(int)
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_night"] = df["hour_of_day"].between(0, 5).astype(int)
    
    #forholdstall
    df['bike_fill_ratio'] = df['free_bikes'] / (df['free_bikes'] + df['free_spots'] + 1e-6)

    #syklisk tids
    df['hour_sin'] = np.sin(2*np.pi*df['hour_of_day']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour_of_day']/24)

    #sesongbasert
    df['month'] = df['hour'].dt.month
    df['month_sin'] = np.sin(2*np.pi*df['month'] / 12)
    df['month_cos'] = np.cos(2*np.pi*df['month'] / 12)
    df['is_winter'] = df['month'].isin([12,1,2]).astype(int)


    cols = [
        'free_bikes_next_hour',
        'station', 'hour', 
        'free_bikes',
        'temperature', 'wind_speed', 'precipitation',
        'dep_prev_hour', 'arr_prev_hour', 
        'weekday', 
        'bike_fill_ratio', 'hour_sin', 'hour_cos',
        'is_rush', 'is_weekend', "is_night", 'month_sin',
        'month_cos', 'is_winter'
        
    ]


    df_out = df[cols].sort_values([ 'hour']).reset_index(drop=True)

    df_out.to_csv('model_ready.csv', index=False)


if __name__ == "__main__":
    main()
