import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
from src.visualization import COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN, update_plotly_dark_theme

def filter_subgraph_edges(edge_df, user_df, rel_filter="All", min_degree=0, label_filter="All", max_nodes=200):
    """
    Filters edges and nodes to construct a meaningful subgraph for visualization.
    """
    df_users = user_df.copy()

    if min_degree > 0:
        df_users = df_users[df_users['degree'] >= min_degree]

    if label_filter != "All":
        label_map = {"Fraud": 1, "Normal": 0, "Unknown": -1}
        target_label = label_map.get(label_filter)
        df_users = df_users[df_users['label'] == target_label]

    valid_user_set = set(df_users['id'])

    # Filter edge sample
    sub_edges = edge_df[edge_df['src'].isin(valid_user_set) & edge_df['dst'].isin(valid_user_set)].copy()

    if rel_filter != "All":
        col = f"{rel_filter.lower()}_score"
        if col in sub_edges.columns:
            sub_edges = sub_edges[sub_edges[col] > 0]

    # Limit to max nodes
    if len(sub_edges) > 0:
        active_nodes = list(set(sub_edges['src']).union(set(sub_edges['dst'])))
        if len(active_nodes) > max_nodes:
            selected_nodes = set(active_nodes[:max_nodes])
            sub_edges = sub_edges[sub_edges['src'].isin(selected_nodes) & sub_edges['dst'].isin(selected_nodes)]

    return sub_edges

def build_plotly_network(edge_df, user_df):
    """
    Creates a 2D network layout using NetworkX and renders it via Plotly.
    """
    G = nx.Graph()
    user_map = user_df.set_index('id').to_dict(orient='index')

    for _, row in edge_df.iterrows():
        u, v = int(row['src']), int(row['dst'])
        G.add_edge(u, v)

    # Add node attributes
    for node in G.nodes():
        if node in user_map:
            G.nodes[node]['label'] = user_map[node]['label']
            G.nodes[node]['degree'] = user_map[node]['degree']
            G.nodes[node]['activity'] = user_map[node]['activity_count']
        else:
            G.nodes[node]['label'] = -1
            G.nodes[node]['degree'] = 0
            G.nodes[node]['activity'] = 0

    if len(G.nodes()) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No network nodes meet the selected filter criteria", showarrow=False, font=dict(size=16, color="#8C9BAE"))
        return update_plotly_dark_theme(fig, "Interactive Relational Graph")

    # Spring layout positioning
    pos = nx.spring_layout(G, seed=42, k=0.3)

    # Create Edge Traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.8, color='#3B4252'),
        hoverinfo='none',
        mode='lines'
    )

    # Create Node Traces by Label
    node_x = []
    node_y = []
    colors = []
    text_labels = []
    node_sizes = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        lbl = G.nodes[node]['label']
        deg = G.nodes[node]['degree']
        act = G.nodes[node]['activity']

        if lbl == 1:
            colors.append(COLOR_FRAUD)
            lbl_str = "Fraud"
        elif lbl == 0:
            colors.append(COLOR_NORMAL)
            lbl_str = "Normal"
        else:
            colors.append(COLOR_UNKNOWN)
            lbl_str = "Unknown"

        node_sizes.append(max(8, min(25, 6 + np.sqrt(deg) * 2)))
        text_labels.append(f"User ID: {node}<br>Label: {lbl_str}<br>Degree: {deg}<br>Transactions: {act}")

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        text=text_labels,
        marker=dict(
            showscale=False,
            color=colors,
            size=node_sizes,
            line=dict(width=1, color='#FFFFFF')
        )
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    )
    return update_plotly_dark_theme(fig, f"Interactive Relational Graph ({len(G.nodes())} nodes, {len(G.edges())} edges)")
