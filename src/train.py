"""Kjører hele treningsløpet: rådata -> features -> ferdig modell.

Kjøres fra prosjektrot med:  python -m src.train
"""

import numpy as np

from src import config, pipeline, model


def main():
    np.random.seed(config.SEED)

    print("Kjører pipeline")
    pipeline.main()

    print("Kjører modelltrening")
    metrics = model.main(return_metrics=True)

    print(f"Validerings-RMSE: {metrics['val_rmse']:.2f}")
    print(f"Test-RMSE: {metrics['test_rmse']:.2f}")
    print(f"Lagret: {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
