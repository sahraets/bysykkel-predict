import pipeline
import best_model
import numpy as np
from sklearn.metrics import root_mean_squared_error


def main():
    SEED = 42
    np.random.seed(SEED)

    print("Kjører pipeline")
    pipeline.main()

    print("Kjører modelltrening")
    metrics = best_model.main(return_metrics=True)

    print(f"Validerings-RMSE: {metrics['val_rmse']:.2f}")
    print(f"Test-RMSE: {metrics['test_rmse']:.2f}")
    print("Lagret: trained_model.pkl")
    

if __name__ == "__main__":
    main()


    

