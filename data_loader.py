import pandas as pd
import streamlit as st

from market_data import get_market_history


@st.cache_data(show_spinner=False)
def load_stock_data(ticker, start_date, end_date):
    empty_df = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    history_result = get_market_history(
        symbol=ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        data_source="内置样例数据",
        uploaded_df=None,
    )
    history_df = history_result.get("history_df", empty_df)
    if history_df is None or history_df.empty:
        return empty_df
    return history_df.reset_index(drop=True)
