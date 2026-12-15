import plotly.express as px
import plotly.graph_objects as gg
import streamlit as st

# Color Palette for Cybersecurity / Fraud Analytics Theme
DARK_BG = "#0E1117"
CARD_BG = "#1E222D"
BORDER_COLOR = "#2A2E3D"

COLOR_FRAUD = "#FF4B4B"    # Electric Crimson Red
COLOR_NORMAL = "#00E676"   # Neon Emerald Green
COLOR_UNKNOWN = "#78909C"  # Steel Blue / Gray

RELATION_COLORS = {
    'r1': '#FF9F43',
    'r2': '#FECA57',
    'r3': '#FF6B6B',
    'r4': '#48DBFB',
    'r5': '#1DD1A1',
    'r6': '#54A0FF',
    'r7': '#5F27CD',
    'r8': '#9980FA'
}

def apply_custom_css():
    st.markdown("""
    <style>
    /* Dark Theme Styles */
    .stApp {
        background-color: #0E1117;
        color: #E0E6ED;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161922;
        border-right: 1px solid #2A2E3D;
    }
    
    /* KPI Metric Cards */
    .kpi-card {
        background: linear-gradient(135deg, #1E222D 0%, #161922 100%);
        border: 1px solid #2A2E3D;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        margin-bottom: 15px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        border-color: #4FACFE;
        transform: translateY(-2px);
    }
    .kpi-title {
        color: #8C9BAE;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: #F0F4F8;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .kpi-sub {
        color: #4FACFE;
        font-size: 0.8rem;
        margin-top: 4px;
        font-weight: 500;
    }
    
    /* Alert / Warning Banner */
    .warning-box {
        background-color: rgba(255, 159, 67, 0.1);
        border-left: 4px solid #FF9F43;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 15px 0;
        color: #FFC048;
    }
    .danger-box {
        background-color: rgba(255, 75, 75, 0.1);
        border-left: 4px solid #FF4B4B;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 15px 0;
        color: #FF6B6B;
    }
    .info-box {
        background-color: rgba(79, 172, 254, 0.1);
        border-left: 4px solid #4FACFE;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 15px 0;
        color: #4FACFE;
    }
    </style>
    """, unsafe_allow_html=True)

def render_kpi(title, value, subtext=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)

def update_plotly_dark_theme(fig, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F0F4F8", family="Inter")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161922",
        font=dict(color="#8C9BAE", family="Inter"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            gridcolor="#2A2E3D",
            zerolinecolor="#2A2E3D",
            tickfont=dict(color="#8C9BAE"),
            title_font=dict(color="#C0C9D5")
        ),
        yaxis=dict(
            gridcolor="#2A2E3D",
            zerolinecolor="#2A2E3D",
            tickfont=dict(color="#8C9BAE"),
            title_font=dict(color="#C0C9D5")
        ),
        legend=dict(
            bgcolor="rgba(30, 34, 45, 0.8)",
            bordercolor="#2A2E3D",
            font=dict(color="#E0E6ED")
        )
    )
    return fig
