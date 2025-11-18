# train.py
from starclass.data_gen import generate_synthetic_stellar_dataset
from starclass.model import train_model
import os
import pandas as pd

def main():
    os.makedirs('model', exist_ok=True)
    df = generate_synthetic_stellar_dataset(n_samples=2000, random_state=123)
    df.to_csv('data/star_synth.csv', index=False)
    artifacts, acc, report = train_model(df, save_path='model/star_rf_artifacts.joblib', random_state=123)
    print('Training finished. Accuracy on test set: {:.3f}'.format(acc))
    print(report)

if __name__ == '__main__':
    main()
