from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
FE_DIR = PROJECT_DIR / 'data' / 'featured'
TARGET = 'target'
ID_COL = 'customer_id'
TIME_COL = 'account_age_days'   


def load_features(fe_dir=FE_DIR):
    fe_dir = Path(fe_dir)
    train_fe = pd.read_csv(fe_dir / 'train_fe.csv')
    test_fe = pd.read_csv(fe_dir / 'test_fe.csv')
    return train_fe, test_fe


def load_and_split(fe_dir=FE_DIR, valid_size=0.2):

    train_fe, test_fe = load_features(fe_dir)
    train_fe = train_fe.sort_values(TIME_COL, ascending=False, kind='stable').reset_index(drop=True)  
    cut = int(len(train_fe) * (1 - valid_size))

    X = train_fe.drop(columns=[ID_COL, TARGET, TIME_COL])
    y = train_fe[TARGET]
    X_test = test_fe.drop(columns=[ID_COL, TIME_COL])
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:], X_test, test_fe[ID_COL]
