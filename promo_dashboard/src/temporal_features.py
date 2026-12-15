import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN

def plot_daily_order_activity(temporal_df):
    """
    Plots daily transaction volume split by label over time.
    """
    if temporal_df.empty:
        fig = go.Figure()
        return update_plotly_dark_theme(fig, "Daily Activity")

    agg_df = temporal_df.groupby(['order_time', 'label'])['total_orders'].sum().reset_index()
    label_map = {1: 'Fraud', 0: 'Normal', -1: 'Unknown'}
    agg_df['Label'] = agg_df['label'].map(label_map)

    color_map = {'Fraud': COLOR_FRAUD, 'Normal': COLOR_NORMAL, 'Unknown': COLOR_UNKNOWN}

    fig = px.bar(
        agg_df,
        x='order_time',
        y='total_orders',
        color='Label',
        color_discrete_map=color_map,
        title="Daily Transaction Orders by User Label",
        labels={'order_time': 'Order Date', 'total_orders': 'Total Orders'},
        barmode='stack'
    )
    return update_plotly_dark_theme(fig, "Daily Transaction Volume (Test Period: May 20 - May 28)")

def compute_activity_burstiness(temporal_df):
    """
    Computes daily volume statistics to identify high activity concentration days.
    """
    daily_sum = temporal_df.groupby('order_time')['total_orders'].sum().reset_index()
    if daily_sum.empty:
        return pd.DataFrame()

    mean_vol = daily_sum['total_orders'].mean()
    std_vol = daily_sum['total_orders'].std()
    
    daily_sum['z_score'] = (daily_sum['total_orders'] - mean_vol) / (std_vol + 1e-5)
    daily_sum['concentration_flag'] = daily_sum['z_score'] > 1.0

    return daily_sum
