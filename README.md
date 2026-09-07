# 🚲 Bysykkel-prediksjon i Bergen

Maskinlæringsprosjekt som predikerer **hvor mange bysykler som er ledige på en stasjon i Bergen én time frem i tid**, basert på historiske sykkeldata, turdata og værdata.

Utviklet som avsluttende prosjekt i **INF161 – Data Science** ved Universitetet i Bergen.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![pandas](https://img.shields.io/badge/pandas-2.3-150458)

---

## Resultater

| Modell | Validerings-RMSE |
| --- | --- |
| Baseline (gjennomsnitt) | 5.65 |
| Lineær regresjon | 0.86 |
| ElasticNet | 0.87 |
| Random Forest | 0.84 |
| **Gradient Boosting** (valgt) | **0.81** |

Den endelige modellen ble trent på nytt på train + validering og evaluert på et
holdt-ut testsett: **Test-RMSE 1.59**, altså i snitt ca. 1,6 sykler feil per
prediksjon — mot 5,65 for baseline.

**Datagrunnlag:** 83 538 timesobservasjoner fra 9 stasjoner, april 2024 – mai 2025.

---

## Om prosjektet

Modellen predikerer antall ledige sykler for disse ni stasjonene:

Møllendalsplass · Torgallmenningen · Grieghallen · Høyteknologisenteret ·
Studentboligene · Akvariet · Damsgårdsveien 71 · Dreggsallmenningen Sør ·
Florida Bybanestopp

### Databehandling

- Stasjonsdata aggregeres til timesnivå (siste observasjon i hver time)
- Hull i tidsserien fylles med *last observation carried forward* per stasjon
- Værdata resamples til timesnivå (snitt for temperatur/vind, sum for nedbør)
  og slås sammen med `merge_asof` slik at ingen fremtidig informasjon lekker inn
- Turdata aggregeres til antall avganger og ankomster per stasjon per time

### Features

| Gruppe | Features |
| --- | --- |
| Tilstand | `free_bikes`, `bike_fill_ratio` |
| Aktivitet | `dep_prev_hour`, `arr_prev_hour` |
| Vær | `temperature`, `wind_speed`, `precipitation` |
| Tid (syklisk) | `hour_sin`, `hour_cos`, `month_sin`, `month_cos` |
| Kalender | `weekday`, `is_rush`, `is_weekend`, `is_night`, `is_winter` |
| Stasjon | `station` (one-hot) |

Tid er kodet syklisk med sinus/cosinus slik at kl. 23 og kl. 00 ligger nær
hverandre i featurerommet. Datasettet splittes kronologisk (70/15/15) uten
shuffling, siden det er en tidsserie.

---

## Prosjektstruktur

```
bysykkel-predict/
├── src/
│   ├── config.py       # Stier, målstasjoner og featuresett – felles for alle moduler
│   ├── pipeline.py     # Rådata → ferdig feature-sett (model_ready.csv)
│   ├── model.py        # Trening, evaluering og lagring av modellen
│   ├── train.py        # Kjører pipeline + trening
│   └── predict.py      # Prediksjon én time frem i tid
├── notebooks/
│   ├── 01_datautforsking.ipynb   # Utforsking og visualisering av rådata
│   └── 02_modellvalg.ipynb       # Korrelasjonsanalyse, modellsammenligning, hyperparametre
├── data/
│   ├── raw/            # stations.csv, trips.csv, weather.csv (ikke i repoet)
│   └── processed/      # model_ready.csv (genereres av pipelinen)
├── models/             # trained_model.pkl (genereres av treningen)
├── docs/rapport.pdf    # Full prosjektrapport
└── requirements.txt
```

---

## Kom i gang

```bash
git clone https://github.com/<brukernavn>/bysykkel-predict.git
cd bysykkel-predict

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Legg rådatafilene `stations.csv`, `trips.csv` og `weather.csv` i `data/raw/`.
Disse er ikke inkludert i repoet.

### 1. Tren modellen

```bash
python -m src.train
```

Leser rådata, bygger feature-settet, trener modellen og lagrer den som
`models/trained_model.pkl`.

### 2. Kjør prediksjon

```bash
python -m src.predict
```

Finner siste tidsstempel i dataene, runder opp til neste hele time og predikerer
antall ledige sykler én time frem:

```
Siste tidsstempel i data: 2025-05-02 16:00:00+02:00
Neste hele klokketime:    2025-05-02 17:00:00+02:00
Predikerer for tidspunkt: 2025-05-02 18:00:00+02:00

Stasjon                          Nåværende sykler    Predikerte sykler
Akvariet                                        3                    4
Damsgårdsveien 71                              12                   11
...
```

---

## Rapport

Full metodebeskrivelse, drøfting av datavalg og evaluering finnes i
[docs/rapport.pdf](docs/rapport.pdf).

---

**Sahra Stave** · INF161 Data Science, Universitetet i Bergen
