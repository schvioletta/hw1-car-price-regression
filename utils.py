import numpy as np
import pandas as pd

REQUIRED = ['year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner',
            'mileage', 'engine', 'max_power', 'seats']


def to_float(series):
    """'23.4 kmpl' -> 23.4; числа и NaN остаются как есть."""
    return series.astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)


def clean_input(df, medians):
    """Приводит сырые признаки к виду, на котором обучалась модель."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f'В файле не хватает колонок: {missing}')
    X = df[REQUIRED].copy()
    for col in ['mileage', 'engine', 'max_power']:
        X[col] = to_float(X[col])
    X['seats'] = pd.to_numeric(X['seats'], errors='coerce')
    for col in ['year', 'km_driven']:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    for col, med in medians.items():          # пропуски -> медианы train
        X[col] = X[col].fillna(med)
    X['engine'] = X['engine'].round().astype(int)
    X['seats'] = X['seats'].round().astype(int)
    return X
