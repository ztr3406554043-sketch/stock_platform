import numpy as np
import pandas as pd
import streamlit as st


FEATURE_GROUP_ALIASES = {
    "收益率类": "收益率 / 动量类",
    "成交量类": "成交量 / 活跃度类",
    "活跃度类": "成交量 / 活跃度类",
}

FEATURE_GROUPS = {
    "趋势类": ["ma5", "ma10", "ma20", "ma60"],
    "波动率类": ["volatility", "volatility_20d", "volatility_change_rate_10d"],
    "收益率 / 动量类": [
        "daily_return",
        "return_5d",
        "return_20d",
        "return_60d",
        "momentum_20d_minus_60d",
    ],
    "成交量 / 活跃度类": [
        "volume_change_rate",
        "volume_ratio_5d",
        "volume_ratio_20d",
    ],
    "价格位置类": [
        "distance_to_20d_high",
        "distance_to_20d_low",
        "distance_to_60d_high",
        "distance_to_60d_low",
        "ma20_deviation",
        "ma60_deviation",
    ],
}

FEATURE_COLUMNS = [
    feature_name
    for group_columns in FEATURE_GROUPS.values()
    for feature_name in group_columns
]


def normalize_feature_group_selection(selected_groups):
    normalized_groups = []

    for group_name in list(selected_groups or []):
        normalized_name = FEATURE_GROUP_ALIASES.get(group_name, group_name)
        if normalized_name in FEATURE_GROUPS and normalized_name not in normalized_groups:
            normalized_groups.append(normalized_name)

    return normalized_groups


def get_feature_columns_for_groups(selected_groups):
    ordered_columns = []
    normalized_groups = normalize_feature_group_selection(selected_groups)

    for feature_column in FEATURE_COLUMNS:
        for group_name in normalized_groups:
            if feature_column in FEATURE_GROUPS.get(group_name, []):
                if feature_column not in ordered_columns:
                    ordered_columns.append(feature_column)
                break

    return ordered_columns


def _safe_ratio(numerator, denominator):
    safe_denominator = denominator.replace(0, np.nan)
    return numerator / safe_denominator


@st.cache_data(show_spinner=False)
def add_features(df):
    df = df.copy()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("Date").reset_index(drop=True)

    for column_name in ["Close", "High", "Low", "Volume"]:
        if column_name not in df.columns:
            df[column_name] = np.nan
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce")

    close_series = df["Close"]
    high_series = df["High"]
    low_series = df["Low"]
    volume_series = df["Volume"]

    df["daily_return"] = close_series.pct_change()

    df["ma5"] = close_series.rolling(5).mean()
    df["ma10"] = close_series.rolling(10).mean()
    df["ma20"] = close_series.rolling(20).mean()
    df["ma60"] = close_series.rolling(60).mean()

    df["volatility"] = df["daily_return"].rolling(10).std()
    df["volatility_20d"] = df["daily_return"].rolling(20).std()
    df["volatility_change_rate_10d"] = df["volatility"].pct_change(5)

    df["return_5d"] = close_series.pct_change(5)
    df["return_20d"] = close_series.pct_change(20)
    df["return_60d"] = close_series.pct_change(60)
    df["momentum_20d_minus_60d"] = df["return_20d"] - df["return_60d"]

    volume_avg_5d = volume_series.rolling(5).mean()
    volume_avg_20d = volume_series.rolling(20).mean()
    df["volume_change_rate"] = volume_series.pct_change()
    df["volume_ratio_5d"] = _safe_ratio(volume_series, volume_avg_5d)
    df["volume_ratio_20d"] = _safe_ratio(volume_series, volume_avg_20d)

    recent_20d_high = high_series.rolling(20).max()
    recent_20d_low = low_series.rolling(20).min()
    recent_60d_high = high_series.rolling(60).max()
    recent_60d_low = low_series.rolling(60).min()
    df["distance_to_20d_high"] = _safe_ratio(close_series, recent_20d_high) - 1
    df["distance_to_20d_low"] = _safe_ratio(close_series, recent_20d_low) - 1
    df["distance_to_60d_high"] = _safe_ratio(close_series, recent_60d_high) - 1
    df["distance_to_60d_low"] = _safe_ratio(close_series, recent_60d_low) - 1
    df["ma20_deviation"] = _safe_ratio(close_series, df["ma20"]) - 1
    df["ma60_deviation"] = _safe_ratio(close_series, df["ma60"]) - 1

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    return df


@st.cache_data(show_spinner=False)
def prepare_model_data(df, feature_cols=None):
    df = df.copy()

    df["next_close"] = df["Close"].shift(-1)
    df["target"] = (df["next_close"] > df["Close"]).where(df["next_close"].notna())

    feature_cols = feature_cols or FEATURE_COLUMNS
    feature_df = (
        df[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    df[feature_cols] = feature_df
    df = df.dropna(subset=feature_cols + ["target"])

    X = df[feature_cols]
    y = df["target"].astype(int)

    return X, y, df
