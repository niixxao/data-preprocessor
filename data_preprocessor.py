from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal, Tuple

import numpy as np
import pandas as pd


NormalizeMethod = Literal["minmax", "std"]


@dataclass
class DataPreprocessor:
    df: pd.DataFrame

    removed_columns: List[str] = field(default_factory=list, init=False)
    fill_values: Dict[str, object] = field(default_factory=dict, init=False)

    categorical_columns: List[str] = field(default_factory=list, init=False)
    one_hot_columns: List[str] = field(default_factory=list, init=False)

    numeric_columns: List[str] = field(default_factory=list, init=False)
    normalize_method: Optional[NormalizeMethod] = field(default=None, init=False)
    normalize_params: Dict[str, Tuple[float, float]] = field(default_factory=dict, init=False)

    fitted: bool = field(default=False, init=False)

    def __post_init__(self):
        if not isinstance(self.df, pd.DataFrame):
            raise TypeError("На вход должен подаваться pandas DataFrame")
        self.df = self.df.copy(deep=True)

    def remove_missing(self, threshold: float = 0.5):
        if not isinstance(threshold, (int, float)):
            raise TypeError("Порог должен быть числом")
        if not 0 <= threshold <= 1:
            raise ValueError("Порог должен быть в диапазоне [0, 1]")

        missing_ratio = self.df.isna().mean()
        self.removed_columns = missing_ratio[missing_ratio > threshold].index.tolist()
        self.df.drop(columns=self.removed_columns, inplace=True)

        self.fill_values.clear()
        for col in self.df.columns:
            if self.df[col].isna().any():
                self.fill_values[col] = self._get_fill_value(self.df[col])

        for col, value in self.fill_values.items():
            self.df[col] = self.df[col].fillna(value)

        return self

    def encode_categorical(self):
        self.categorical_columns = [
            c for c in self.df.columns
            if pd.api.types.is_object_dtype(self.df[c])
            or pd.api.types.is_string_dtype(self.df[c])
            or pd.api.types.is_categorical_dtype(self.df[c])
        ]

        if not self.categorical_columns:
            return self

        self.df = pd.get_dummies(self.df, columns=self.categorical_columns)
        self.one_hot_columns = self.df.columns.tolist()
        return self

    def normalize_numeric(self, method: NormalizeMethod = "minmax"):
        if method not in ("minmax", "std"):
            raise ValueError("Метод нормализации должен быть 'minmax' или 'std'")

        self.normalize_method = method
        self.numeric_columns = [
            c for c in self.df.columns if pd.api.types.is_numeric_dtype(self.df[c])
        ]

        self.normalize_params.clear()

        for col in self.numeric_columns:
            s = self.df[col].astype(float)

            if method == "minmax":
                min_val, max_val = s.min(), s.max()
                self.normalize_params[col] = (min_val, max_val)
                self.df[col] = 0.0 if min_val == max_val else (s - min_val) / (max_val - min_val)
            else:
                mean, std = s.mean(), s.std(ddof=0)
                self.normalize_params[col] = (mean, std)
                self.df[col] = 0.0 if std == 0 else (s - mean) / std

        return self

    def fit(self, threshold: float = 0.5, method: NormalizeMethod = "minmax"):
        self.remove_missing(threshold)
        self.encode_categorical()
        self.normalize_numeric(method)
        self.fitted = True
        return self

    def transform(self, new_df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Сначала необходимо вызвать fit или fit_transform")
        if not isinstance(new_df, pd.DataFrame):
            raise TypeError("На вход transform должен подаваться pandas DataFrame")

        df = new_df.copy(deep=True)
        df.drop(columns=[c for c in self.removed_columns if c in df.columns], inplace=True)

        for col, value in self.fill_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(value)

        if self.categorical_columns:
            for c in self.categorical_columns:
                if c not in df.columns:
                    df[c] = ""
            df = pd.get_dummies(df, columns=self.categorical_columns)

            for c in self.one_hot_columns:
                if c not in df.columns:
                    df[c] = 0

            df = df[self.one_hot_columns]

        for col in self.numeric_columns:
            if col not in df.columns:
                continue

            a, b = self.normalize_params[col]
            if self.normalize_method == "minmax":
                df[col] = 0.0 if a == b else (df[col] - a) / (b - a)
            else:
                df[col] = 0.0 if b == 0 else (df[col] - a) / b

        return df

    def fit_transform(self, threshold: float = 0.5, method: NormalizeMethod = "minmax") -> pd.DataFrame:
        self.fit(threshold, method)
        return self.df.copy(deep=True)

    @staticmethod
    def _get_fill_value(series: pd.Series):
        if pd.api.types.is_numeric_dtype(series):
            return series.median()
        mode = series.mode(dropna=True)
        return mode.iloc[0] if len(mode) else ""
