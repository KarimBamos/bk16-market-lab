import os
import base64
import datetime
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_curve,
    auc
)

LOCAL_TZ = "Africa/Ouagadougou"

# --- CONFIGURATION DE LA PAGE ---
bk16_finance_icon = """data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="%230b0f19" stroke="%2310b981" stroke-width="3"/><line x1="18" y1="16" x2="18" y2="48" stroke="%23ef4444" stroke-width="2.5"/><rect x="14" y="24" width="8" height="16" rx="1.5" fill="%23ef4444"/><line x1="32" y1="12" x2="32" y2="46" stroke="%2310b981" stroke-width="2.5"/><rect x="28" y="18" width="8" height="18" rx="1.5" fill="%2310b981"/><line x1="46" y1="10" x2="46" y2="40" stroke="%2310b981" stroke-width="2.5"/><rect x="42" y="14" width="8" height="16" rx="1.5" fill="%2310b981"/><path d="M12 46 Q 28 38, 52 14" fill="none" stroke="%2338bdf8" stroke-width="3" stroke-linecap="round"/></svg>"""

st.set_page_config(
    page_title="BK16 Market Intelligence Lab | Pro Terminal",
    page_icon=bk16_finance_icon,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DESIGN INSTITUTIONNEL (CSS PRO & ÉLÉMENTS FIXES) ---
st.markdown("""
<style>
    .stApp {
        background-color: #0b0f19 !important;
        color: #e2e8f0 !important;
    }
    header[data-testid="stHeader"] {
        display: none !important;
    }
    .block-container {
        padding-top: 4.8rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 3rem !important;
        padding-right: 3rem !important;
        background-color: #0b0f19 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1e293b;
    }
    .fixed-avatar-container {
        position: sticky;
        top: 10px;
        background-color: #111827;
        z-index: 99;
        padding-bottom: 10px;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 10px;
    }
    .fixed-ticker {
        position: fixed;
        top: 0;
        left: 16rem;
        width: calc(100% - 16rem);
        background-color: #111827;
        border-bottom: 2px solid #38bdf8;
        border-left: 1px solid #1e293b;
        padding: 10px 0;
        z-index: 999999;
        overflow: hidden;
        white-space: nowrap;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.8);
    }
    .pro-card {
        background: linear-gradient(145deg, #131c31 0%, #0f1626 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .pro-card:hover {
        transform: translateY(-2px);
        border-color: #38bdf8;
    }
    .card-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #94a3b8;
        margin-bottom: 8px;
        font-weight: 600;
    }
    .card-value-bull {
        font-size: 2.2rem;
        font-weight: 800;
        color: #10b981;
        text-shadow: 0 0 15px rgba(16, 185, 129, 0.3);
    }
    .card-value-bear {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ef4444;
        text-shadow: 0 0 15px rgba(239, 68, 68, 0.3);
    }
    .card-value-neut {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f59e0b;
        text-shadow: 0 0 15px rgba(245, 158, 11, 0.3);
    }
    .card-value-info {
        font-size: 1.9rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .card-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 6px;
    }
    .verdict-box {
        background: linear-gradient(145deg, #131c31 0%, #0f1626 100%);
        border: 1px solid #1e293b;
        border-left: 5px solid #38bdf8;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }
    .section-header {
        border-left: 4px solid #38bdf8;
        padding-left: 12px;
        margin-top: 25px;
        margin-bottom: 15px;
        font-size: 1.3rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .status-badge {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .footer-bk16 {
        position: fixed;
        right: 20px;
        bottom: 10px;
        font-size: 0.75rem;
        color: #64748b;
        background-color: rgba(11, 15, 25, 0.85);
        padding: 6px 12px;
        border-radius: 6px;
        border: 1px solid #1e293b;
        z-index: 99999;
        letter-spacing: 0.5px;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# --- BANDEAU DÉFILANT INSTITUTIONNEL ---
st.markdown("""
<div class="fixed-ticker">
    <marquee behavior="scroll" direction="left" scrollamount="6" style="font-family: monospace; font-size: 0.9rem; color: #38bdf8; font-weight: bold; letter-spacing: 1.5px;">
        ⚡ &nbsp; BK16 MARKET INTELLIGENCE LAB &nbsp;&bull;&nbsp; 
        QUANTITATIVE ENGINE V3.0 (PURGED VALIDATION) &nbsp;&bull;&nbsp; 
        LEAK-FREE MACRO &amp; TECHNICAL PROBABILISTIC RESEARCH &nbsp;&bull;&nbsp; 
        CALIBRATED LOG-LOSS &amp; BRIER ARCHITECTURE &nbsp;&bull;&nbsp; 
        SYSTEM STATUS: ONLINE 🚀
    </marquee>
</div>
""", unsafe_allow_html=True)

# --- CATALOGUE DES ACTIFS ---
ASSETS = {
    "Forex (Devises)": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/JPY": "USDJPY=X",
        "USD/CHF": "USDCHF=X",
        "AUD/USD": "AUDUSD=X",
        "USD/CAD": "USDCAD=X",
        "EUR/JPY": "EURJPY=X",
        "GOLD(AUUUSD)": "XAUUSD=X"
    },
    "Cryptomonnaies": {
        "Bitcoin (BTC/USD)": "BTC-USD",
        "Ethereum (ETH/USD)": "ETH-USD",
        "Solana (SOL/USD)": "SOL-USD",
        "Ripple (XRP/USD)": "XRP-USD"
    },
    "Indices Boursiers": {
        "Nasdaq 100": "^NDX",
        "S&P 500": "^GSPC",
        "Dow Jones 30": "^DJI",
        "DAX 40 (Allemagne)": "^GDAXI",
        "CAC 40 (France)": "^FCHI"
    },
    "Matières Premières": {
        "Or (XAU/USD)": "GC=F",
        "Argent (XAG/USD)": "SI=F",
        "Pétrole Brut WTI": "CL=F",
        "Gaz Naturel": "NG=F"
    }
}

# --- CONFIGURATION COMPLÈTE DES TIMEFRAMES ---
TIMEFRAMES = {
    "5 Minutes (Scalping M5)": {"interval": "5m", "period": "60d", "thresh": 0.0008, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=5)},
    "15 Minutes (Intraday M15)": {"interval": "15m", "period": "60d", "thresh": 0.0015, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=15)},
    "30 Minutes (Intraday M30)": {"interval": "30m", "period": "60d", "thresh": 0.0020, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=30)},
    "1 Heure (Intraday H1)": {"interval": "1h", "period": "730d", "thresh": 0.0025, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=1)},
    "2 Heures (Swing Court H2)": {"interval": "1h", "period": "730d", "resample": "2h", "thresh": 0.0032, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=2)},
    "4 Heures (Swing H4)": {"interval": "1h", "period": "730d", "resample": "4h", "thresh": 0.0040, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=4)},
    "1 Jour (Daily D1)": {"interval": "1d", "period": "10y", "thresh": 0.0050, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(days=1)},
    "1 Semaine (Hebdo W1)": {"interval": "1wk", "period": "20y", "thresh": 0.0120, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(weeks=1)},
    "1 Mois (Mensuel MN)": {"interval": "1mo", "period": "max", "thresh": 0.0250, "ma_fast": 12, "ma_slow": 24, "delta": pd.Timedelta(days=30)},
    "1 An (Annuel Y1)": {"interval": "1mo", "period": "max", "resample": "1YE", "thresh": 0.0600, "ma_fast": 5, "ma_slow": 10, "delta": pd.Timedelta(days=365)}
}

# --- TAXONOMIE OFFICIELLE DES VARIABLES (5 FAMILLES) ---
VARIABLE_REGISTRY = {
    "Returns": {"family": "01 — Market Data", "freq": "Native TF", "source": "Yahoo Finance", "desc": "Rendement en pourcentage d'une bougie à l'autre."},
    "OBV": {"family": "01 — Market Data", "freq": "Native TF", "source": "Yahoo Finance", "desc": "On-Balance Volume cumulé mesurant la pression acheteuse/vendeuse."},
    "Dist_MA_Fast": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart relatif entre le prix de clôture et la moyenne mobile rapide."},
    "Dist_MA_Slow": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart relatif entre le prix de clôture et la moyenne mobile lente."},
    "RSI": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Oscillateur de momentum mesurant la vitesse des variations de prix."},
    "BB_Width": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Largeur normalisée des bandes de Bollinger (dispersion statistique)."},
    "BB_Pos": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Position relative du prix dans le canal de Bollinger [0, 1]."},
    "MACD": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Convergence/divergence des moyennes exponentielles normalisée par le prix."},
    "ATR": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Average True Range normalisé mesurant la volatilité réelle."},
    "Ret_Vol_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Rendement instantané normalisé par l'ATR courant."},
    "MACD_Vol_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Signal MACD normalisé par la volatilité courante (ATR)."},
    "Trend_Spread_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart entre MA rapide et MA lente normalisé par l'ATR."},
    "Vol_Regime": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Ratio ATR courant / ATR moyen long terme (détection de régime)."},
    "Fed_Rate": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle", "source": "FRED (FEDFUNDS)", "desc": "Taux directeur effectif de la Réserve Fédérale américaine."},
    "Yield_10Y": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne", "source": "FRED (DGS10)", "desc": "Rendement des obligations du Trésor US à 10 ans."},
    "Yield_Spread": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne", "source": "FRED (DGS10 - FEDFUNDS)", "desc": "Pente des taux souverains 10 ans moins taux directeur."},
    "VIX_Level": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne", "source": "FRED (VIXCLS)", "desc": "Indice de volatilité implicite du S&P 500."},
    "VIX_Momentum": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne", "source": "FRED (VIXCLS)", "desc": "Variation relative récente du VIX."},
    "CPI_YoY": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (YoY natif)", "source": "FRED (CPIAUCSL)", "desc": "Inflation annuelle des prix à la consommation calculée avant réindexation."},
    "PPI_YoY": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (YoY natif)", "source": "FRED (PPIACO)", "desc": "Inflation annuelle des prix à la production calculée avant réindexation."},
    "Core_PCE": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (YoY natif)", "source": "FRED (PCEPI)", "desc": "Inflation annuelle PCE calculée sur fréquence mensuelle native."},
    "NFP_Change": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (Diff natif)", "source": "FRED (PAYEMS)", "desc": "Variation mensuelle nette des emplois non agricoles (NFP)."}
}

TECH_FEATURE_COLS = [
    'Returns', 'Dist_MA_Fast', 'Dist_MA_Slow', 'RSI', 'BB_Width', 'BB_Pos', 'MACD', 'ATR', 'OBV',
    'Ret_Vol_Norm', 'MACD_Vol_Norm', 'Trend_Spread_Norm', 'Vol_Regime'
]
MACRO_FEATURE_COLS = [
    'Fed_Rate', 'Yield_10Y', 'Yield_Spread', 'VIX_Level', 'VIX_Momentum',
    'CPI_YoY', 'PPI_YoY', 'Core_PCE', 'NFP_Change'
]

# --- SÉCURITÉ : GESTION EXTERNE DU SECRET D'AUDIT ---
def get_audit_secret() -> str:
    try:
        if "BK16_AUDIT_PASSWORD" in st.secrets:
            return str(st.secrets["BK16_AUDIT_PASSWORD"])
    except Exception:
        pass
    return os.environ.get("BK16_AUDIT_PASSWORD", "BK16_AUTH")

# --- BARRE LATÉRALE : NAVIGATION & PARAMÈTRES ---
with st.sidebar:
    st.markdown('<div class="fixed-avatar-container">', unsafe_allow_html=True)
    try:
        with open("IMG_20241025_095324_348.jpg", "rb") as img_file:
            encoded_img = base64.b64encode(img_file.read()).decode()
        st.markdown(f"""
            <div style="display: flex; justify-content: center; align-items: center; margin-bottom: 12px; margin-top: 5px;">
                <img src="data:image/jpeg;base64,{encoded_img}" style="width: 90px; height: 90px; border-radius: 50%; object-fit: cover; object-position: center 20%; border: 3px solid #10b981; box-shadow: 0 0 15px rgba(16, 185, 129, 0.4);">
            </div>
        """, unsafe_allow_html=True)
    except Exception:
        pass

    st.markdown("## 🏛️ BK16 LAB TERMINAL")
    st.markdown('<span class="status-badge">● MOTEUR QUANTITATIF V3.0</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "📊 Terminal d'Analyse Live",
            "🌐 Multi-Asset Research",
            "🔐 Audit & Modèles (Sécurisé)",
            "📖 À propos"
        ],
        index=0
    )

    if page in ["📊 Terminal d'Analyse Live", "🔐 Audit & Modèles (Sécurisé)"]:
        st.markdown("---")
        st.markdown("### ⚙️ Paramètres du Marché")

        category = st.selectbox("Classe d'actifs", list(ASSETS.keys()))
        asset_name = st.selectbox("Instrument", list(ASSETS[category].keys()))
        ticker = ASSETS[category][asset_name]

        tf_label = st.selectbox("Unité de Temps (Timeframe)", list(TIMEFRAMES.keys()), index=0)
        tf_config = TIMEFRAMES[tf_label]

        horizon = st.slider("Horizon de prédiction futur (bougies)", min_value=1, max_value=100, value=20, step=1)

        st.markdown("---")
        st.markdown("### 🎯 Calibration & Gouvernance")
        use_atr_dynamic = st.checkbox("Barrière dynamique ATR × √Horizon", value=True)
        atr_k = st.slider("Multiplicateur ATR (k)", min_value=0.8, max_value=1.5, value=1.0, step=0.05, disabled=not use_atr_dynamic)
        use_calibrated_probs = st.checkbox("Calibration Probabiliste (Sigmoid)", value=True)
        exclude_sim_macro = st.checkbox("Exclure macro si données simulées", value=True)
        conf_threshold = st.slider("Seuil de confiance minimum (%)", min_value=40, max_value=80, value=55) / 100.0
        margin_threshold = st.slider("Écart minimum vs 2e scénario (%)", min_value=5, max_value=30, value=12) / 100.0

        st.markdown("---")
        if st.button("🔄 Actualiser les flux en direct", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

# --- 1. COLLECTE & AUDIT DE QUALITÉ DES DONNÉES ---
def _to_local_naive_index(df: pd.DataFrame, tz_name: str = LOCAL_TZ) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC").tz_convert(tz_name).tz_localize(None)
    else:
        idx = idx.tz_convert(tz_name).tz_localize(None)
    df = df.copy()
    df.index = idx
    return df

@st.cache_data(ttl=120)
def fetch_data(symbol, interval, period, resample_rule=None, delta_td=None):
    def _download_single(sym):
        data = yf.download(sym, period=period, interval=interval, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            if sym in data.columns.get_level_values(1):
                data = data.xs(sym, axis=1, level=1)
            else:
                data = data.droplevel(1, axis=1)
        data = data[~data.index.duplicated(keep='last')].dropna()
        return _to_local_naive_index(data, LOCAL_TZ)

    df = _download_single(symbol)
    raw_rows = len(df)
    dup_count = 0

    now_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    if symbol == "XAUUSD=X":
        is_stale = df.empty or ((now_local - df.index[-1]) > pd.Timedelta(minutes=15))
        if is_stale:
            df_gc = _download_single("GC=F")
            if not df_gc.empty and (df.empty or df_gc.index[-1] > df.index[-1]):
                df = df_gc
                raw_rows = len(df_gc)

    resample_audit = {"applied": False, "rule": None, "incomplete_bins_dropped": 0}
    if resample_rule and not df.empty:
        agg_dict = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
        if 'Volume' in df.columns:
            agg_dict['Volume'] = 'sum'
        counts = df['Close'].resample(resample_rule).count()
        df = df.resample(resample_rule).agg(agg_dict).dropna()
        incomplete_bins = int((counts < counts.median()).sum()) if len(counts) > 2 else 0
        resample_audit = {
            "applied": True,
            "rule": resample_rule,
            "incomplete_bins_dropped": incomplete_bins
        }

    last_candle_closed = True
    freshness_str = "N/A"
    if not df.empty:
        last_ts = df.index[-1]
        freshness_str = str(now_local - last_ts).split('.')[0]
        if delta_td is not None and (now_local - last_ts) < delta_td:
            last_candle_closed = False

    quality_report = {
        "status": "DATA_OK" if not df.empty else "DATA_UNAVAILABLE",
        "source": "Yahoo Finance (OHLCV)",
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "duplicates_removed": dup_count,
        "missing_values": int(df.isna().sum().sum()) if not df.empty else 0,
        "last_timestamp": df.index[-1].strftime("%Y-%m-%d %H:%M") if not df.empty else "N/A",
        "freshness_lag": freshness_str,
        "last_candle_closed": last_candle_closed,
        "resample_audit": resample_audit
    }
    return df, quality_report

@st.cache_data(ttl=86400)
def fetch_macro_data():
    """
    Collecte macro FRED sans aucun remplissage rétroactif (bfill interdit).
    Les transformations économiques (YoY 12 mois, variation mensuelle NFP) sont
    calculées sur la fréquence native AVANT toute réindexation quotidienne/intraday.
    Un décalage conservateur de publication (15 jours) est appliqué aux séries mensuelles
    pour éviter d'utiliser une donnée avant sa publication officielle.
    """
    import pandas_datareader.data as web
    start = datetime.date(1990, 1, 1)
    end = datetime.date.today()

    daily_tickers = ['DGS10', 'VIXCLS']
    monthly_tickers = ['FEDFUNDS', 'CPIAUCSL', 'PPIACO', 'PCEPI', 'PAYEMS']

    try:
        raw_daily = web.DataReader(daily_tickers, 'fred', start, end)
        raw_monthly = web.DataReader(monthly_tickers, 'fred', start, end)

        last_real_dates = {
            col: raw_daily[col].dropna().index[-1].strftime("%Y-%m-%d")
            for col in daily_tickers if not raw_daily[col].dropna().empty
        }
        for col in monthly_tickers:
            s_clean = raw_monthly[col].dropna()
            if not s_clean.empty:
                last_real_dates[col] = s_clean.index[-1].strftime("%Y-%m-%d")

        monthly_clean = raw_monthly.dropna(how='all').copy()
        monthly_features = pd.DataFrame(index=monthly_clean.index)
        monthly_features['Fed_Rate'] = monthly_clean['FEDFUNDS']
        monthly_features['CPI_YoY'] = monthly_clean['CPIAUCSL'].pct_change(12, fill_method=None) * 100.0
        monthly_features['PPI_YoY'] = monthly_clean['PPIACO'].pct_change(12, fill_method=None) * 100.0
        monthly_features['Core_PCE'] = monthly_clean['PCEPI'].pct_change(12, fill_method=None) * 100.0
        monthly_features['NFP_Change'] = monthly_clean['PAYEMS'].diff(1)

        monthly_features.index = monthly_features.index + pd.Timedelta(days=15)

        full_daily_idx = pd.date_range(start, end, freq='D')
        daily_clean = raw_daily.reindex(full_daily_idx).ffill()
        monthly_aligned = monthly_features.reindex(full_daily_idx).ffill()

        macro_df = pd.concat([daily_clean, monthly_aligned], axis=1)
        macro_df['Yield_10Y'] = macro_df['DGS10']
        macro_df['Yield_Spread'] = macro_df['DGS10'] - macro_df['Fed_Rate']
        macro_df['VIX_Level'] = macro_df['VIXCLS']

        macro_meta = {
            "status": "DATA_OK",
            "is_simulated": False,
            "source": "FRED (Federal Reserve Economic Data)",
            "last_real_dates": last_real_dates,
            "publication_lag_days": 15,
            "message": "Séries officielles FRED alignées causalement (ffill pur, transformations calculées en fréquence native)."
        }
        return macro_df, macro_meta

    except Exception as err:
        dates = pd.date_range(start, end, freq='D')
        macro_df = pd.DataFrame({
            'Fed_Rate': 4.50,
            'Yield_10Y': 4.20,
            'Yield_Spread': -0.30,
            'VIX_Level': 16.5,
            'CPI_YoY': 2.8,
            'PPI_YoY': 2.4,
            'Core_PCE': 2.6,
            'NFP_Change': 175.0
        }, index=dates)
        macro_meta = {
            "status": "DATA_UNAVAILABLE",
            "is_simulated": True,
            "source": "FALLBACK STATIQUE INTERNE (Hors ligne)",
            "last_real_dates": {},
            "publication_lag_days": 0,
            "message": f"Connexion FRED indisponible ({type(err).__name__}). Valeurs constantes de secours générées."
        }
        return macro_df, macro_meta

# --- 2. INGÉNIERIE DES VARIABLES (SANS FUITE TEMPORELLE) ---
@st.cache_data(ttl=1800)
def build_features(df_price, df_macro, target_horizon, base_threshold, ma_fast, ma_slow, use_atr=True, k_atr=1.0):
    macro_cols_needed = ['Fed_Rate', 'Yield_10Y', 'Yield_Spread', 'VIX_Level', 'CPI_YoY', 'PPI_YoY', 'Core_PCE', 'NFP_Change']
    df_macro_aligned = df_macro[macro_cols_needed].reindex(df_price.index, method='ffill')
    df = df_price.join(df_macro_aligned)

    df['Returns'] = df['Close'].pct_change()
    df['MA_Fast'] = df['Close'].rolling(ma_fast).mean()
    df['MA_Slow'] = df['Close'].rolling(ma_slow).mean()
    df['Dist_MA_Fast'] = (df['Close'] - df['MA_Fast']) / (df['MA_Fast'] + 1e-9)
    df['Dist_MA_Slow'] = (df['Close'] - df['MA_Slow']) / (df['MA_Slow'] + 1e-9)

    rsi_period = 6 if ma_slow <= 10 else 14
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(rsi_period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))

    std_fast = df['Close'].rolling(ma_fast).std()
    df['BB_Upper'] = df['MA_Fast'] + (2 * std_fast)
    df['BB_Lower'] = df['MA_Fast'] - (2 * std_fast)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / (df['MA_Fast'] + 1e-9)
    df['BB_Pos'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'] + 1e-9)

    ema12 = df['Close'].ewm(span=max(4, ma_fast // 2), adjust=False).mean()
    ema26 = df['Close'].ewm(span=ma_fast, adjust=False).mean()
    df['MACD'] = (ema12 - ema26) / (df['Close'] + 1e-9)

    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = true_range.rolling(14).mean() / (df['Close'] + 1e-9)

    if 'Volume' in df.columns:
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume'].fillna(0)).fillna(0).cumsum()
    else:
        df['OBV'] = (np.sign(df['Close'].diff()) * 1000.0).fillna(0).cumsum()

    df['Ret_Vol_Norm'] = df['Returns'] / (df['ATR'] + 1e-9)
    df['MACD_Vol_Norm'] = df['MACD'] / (df['ATR'] + 1e-9)
    df['Trend_Spread_Norm'] = ((df['MA_Fast'] - df['MA_Slow']) / (df['Close'] + 1e-9)) / (df['ATR'] + 1e-9)
    df['Vol_Regime'] = df['ATR'] / (df['ATR'].rolling(ma_slow).mean() + 1e-9)

    df['VIX_Momentum'] = df['VIX_Level'].pct_change(min(5, ma_fast)).fillna(0)

    if use_atr:
        atr_thresh_series = k_atr * df['ATR'] * np.sqrt(target_horizon)
        dynamic_thresh_series = np.maximum(atr_thresh_series, base_threshold * 0.5 * np.sqrt(target_horizon))
        scaled_threshold = float(dynamic_thresh_series.iloc[-1])
    else:
        dynamic_thresh_series = pd.Series(base_threshold * np.sqrt(target_horizon), index=df.index)
        scaled_threshold = float(dynamic_thresh_series.iloc[-1])

    future_ret = df['Close'].shift(-target_horizon) / df['Close'] - 1
    conditions = [future_ret > dynamic_thresh_series, future_ret < -dynamic_thresh_series]
    df['Target'] = np.select(conditions, [1, -1], default=0)

    required_tech = ['MA_Slow', 'RSI', 'BB_Width', 'MACD', 'ATR', 'Vol_Regime']
    df_full_live = df.dropna(subset=required_tech).copy()
    df_train_able = df_full_live.iloc[:-target_horizon].copy()

    return df_train_able, df_full_live, scaled_threshold

# --- 3. VALIDATION TEMPORELLE PURGÉE & CALIBRATION CHRONOLOGIQUE ---
def purged_walk_forward_splits(n_samples: int, horizon: int, n_splits: int = 4):
    splits = []
    block_size = n_samples // (n_splits + 1)
    if block_size < 25:
        return splits
    for k in range(1, n_splits + 1):
        test_start = k * block_size
        test_end = min((k + 1) * block_size, n_samples)
        train_end = test_start - horizon
        if train_end >= 50 and (test_end - test_start) >= 15:
            splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return splits

def align_proba_matrix(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    full_probs = np.zeros((len(proba), 3))
    for idx_cls, cls_val in enumerate(classes):
        target_col = {-1: 0, 0: 1, 1: 2}[int(cls_val)]
        full_probs[:, target_col] = proba[:, idx_cls]
    return full_probs

def fit_temporal_calibrated_model(base_estimator, X_tr, y_tr, horizon: int, use_calibration: bool):
    unique_classes = np.unique(y_tr)
    if not use_calibration or len(X_tr) < (140 + horizon) or len(unique_classes) < 2:
        base_estimator.fit(X_tr, y_tr)
        return base_estimator, False

    cal_size = max(40, int(len(X_tr) * 0.20))
    fit_end = len(X_tr) - cal_size - horizon
    cal_start = len(X_tr) - cal_size

    if fit_end < 60 or len(np.unique(y_tr.iloc[:fit_end])) < 2 or len(np.unique(y_tr.iloc[cal_start:])) < 2:
        base_estimator.fit(X_tr, y_tr)
        return base_estimator, False

    base_estimator.fit(X_tr.iloc[:fit_end], y_tr.iloc[:fit_end])
    try:
        try:
            from sklearn.frozen import FrozenEstimator
            calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(base_estimator), method="sigmoid")
        except ImportError:
            calibrator = CalibratedClassifierCV(estimator=base_estimator, method="sigmoid", cv="prefit")
        calibrator.fit(X_tr.iloc[cal_start:], y_tr.iloc[cal_start:])
        return calibrator, True
    except Exception:
        base_estimator.fit(X_tr, y_tr)
        return base_estimator, False

@st.cache_resource(ttl=1800)
def train_primary_live_engine(X_df, y_ser, horizon: int, use_calibration: bool, data_signature: str):
    base_hgb = HistGradientBoostingClassifier(random_state=42, max_iter=120, learning_rate=0.05)
    model, is_calibrated = fit_temporal_calibrated_model(base_hgb, X_df, y_ser, horizon, use_calibration)
    return model, is_calibrated

@st.cache_resource(ttl=1800)
def run_full_scientific_audit(X_df, y_ser, horizon: int, use_calibration: bool, conf_thresh: float, margin_thresh: float, data_signature: str):
    n = len(X_df)
    train_end = int(n * 0.65)
    val_start = train_end + horizon
    val_end = int(n * 0.80)
    test_start = val_end + horizon

    X_train, y_train = X_df.iloc[:train_end], y_ser.iloc[:train_end]
    X_val, y_val = X_df.iloc[val_start:val_end], y_ser.iloc[val_start:val_end]
    X_test, y_test = X_df.iloc[test_start:], y_ser.iloc[test_start:]

    candidates = {
        "HistGradientBoosting (Principal)": HistGradientBoostingClassifier(random_state=42, max_iter=120, learning_rate=0.05),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "Régression Logistique (Baseline)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    }

    results_audit = []
    trained_models = {}
    val_probas_map = {}
    test_probas_map = {}

    for name, raw_clf in candidates.items():
        if "HistGradientBoosting" in name:
            clf, _ = fit_temporal_calibrated_model(raw_clf, X_train, y_train, horizon, use_calibration)
        else:
            raw_clf.fit(X_train, y_train)
            clf = raw_clf

        trained_models[name] = clf

        val_probs = align_proba_matrix(clf.predict_proba(X_val), clf.classes_)
        val_ll = log_loss(y_val, val_probs, labels=[-1, 0, 1])
        val_probas_map[name] = val_probs

        test_preds = clf.predict(X_test)
        test_probs = align_proba_matrix(clf.predict_proba(X_test), clf.classes_)
        test_probas_map[name] = test_probs

        acc = accuracy_score(y_test, test_preds)
        bal_acc = balanced_accuracy_score(y_test, test_preds)
        macro_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
        ll = log_loss(y_test, test_probs, labels=[-1, 0, 1])

        y_test_oh = pd.get_dummies(y_test).reindex(columns=[-1, 0, 1], fill_value=0).values
        brier_total = float(np.mean(np.sum((test_probs - y_test_oh) ** 2, axis=1)))
        brier_per_class = {
            "Baissier (-1)": float(np.mean((test_probs[:, 0] - y_test_oh[:, 0]) ** 2)),
            "Neutre (0)": float(np.mean((test_probs[:, 1] - y_test_oh[:, 1]) ** 2)),
            "Haussier (+1)": float(np.mean((test_probs[:, 2] - y_test_oh[:, 2]) ** 2)),
        }

        results_audit.append({
            "Modèle IA": name,
            "Val Log-Loss (Sélection)": val_ll,
            "Test Accuracy": acc,
            "Balanced Accuracy": bal_acc,
            "Macro-F1": macro_f1,
            "Test Log-Loss": ll,
            "Score de Brier": brier_total,
            "Brier_Detail": brier_per_class
        })

    df_audit = pd.DataFrame(results_audit)
    best_by_val = df_audit.sort_values("Val Log-Loss (Sélection)").iloc[0]["Modèle IA"]

    wf_splits = purged_walk_forward_splits(n, horizon=horizon, n_splits=4)
    wf_rows = []
    for fold_idx, (tr_i, te_i) in enumerate(wf_splits, start=1):
        if len(np.unique(y_ser.iloc[tr_i])) < 2:
            continue
        wf_clf = HistGradientBoostingClassifier(random_state=42, max_iter=100, learning_rate=0.05)
        wf_clf.fit(X_df.iloc[tr_i], y_ser.iloc[tr_i])
        wf_preds = wf_clf.predict(X_df.iloc[te_i])
        wf_full = align_proba_matrix(wf_clf.predict_proba(X_df.iloc[te_i]), wf_clf.classes_)

        wf_acc = accuracy_score(y_ser.iloc[te_i], wf_preds)
        wf_bal = balanced_accuracy_score(y_ser.iloc[te_i], wf_preds)
        wf_ll = log_loss(y_ser.iloc[te_i], wf_full, labels=[-1, 0, 1])

        max_p = np.max(wf_full, axis=1)
        part_p = np.partition(wf_full, -2, axis=1)
        margin_p = part_p[:, -1] - part_p[:, -2]
        hc_mask = (max_p >= conf_thresh) & (margin_p >= margin_thresh)
        hc_acc = accuracy_score(y_ser.iloc[te_i][hc_mask], wf_preds[hc_mask]) if np.any(hc_mask) else np.nan
        hc_cov = float(np.mean(hc_mask)) * 100.0

        wf_rows.append({
            "Fenêtre Purgée": f"Bloc #{fold_idx} (Purge -{horizon}b)",
            "Périodes Test": len(te_i),
            "Accuracy": f"{wf_acc*100:.2f}%",
            "Balanced Acc.": f"{wf_bal*100:.2f}%",
            "Log-Loss": f"{wf_ll:.4f}",
            "Couverture HC": f"{hc_cov:.1f}%",
            "Précision HC": f"{hc_acc*100:.2f}%" if not np.isnan(hc_acc) else "N/A (Filtré)"
        })

    best_model_obj = trained_models[best_by_val]
    perm_res = permutation_importance(
        best_model_obj, X_test, y_test, n_repeats=5, random_state=42, scoring="neg_log_loss"
    )
    perm_df = pd.DataFrame({
        "Variable": X_df.columns,
        "Importance_LogLoss": perm_res.importances_mean,
        "Std": perm_res.importances_std,
        "Famille": [VARIABLE_REGISTRY.get(c, {}).get("family", "Autre") for c in X_df.columns]
    }).sort_values("Importance_LogLoss", ascending=True)

    return {
        "df_audit": df_audit,
        "best_model_name": best_by_val,
        "trained_models": trained_models,
        "test_probas_map": test_probas_map,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "purge_gap": horizon,
        "wf_df": pd.DataFrame(wf_rows),
        "perm_df": perm_df
    }

# --- EXÉCUTION DU PIPELINE DE DONNÉES POUR LES PAGES ANALYTIQUES ---
if page in ["📊 Terminal d'Analyse Live", "🔐 Audit & Modèles (Sécurisé)"]:
    with st.spinner(f"Synchronisation et contrôle qualité des flux pour {asset_name} ({tf_label})..."):
        raw_price, price_quality = fetch_data(
            ticker,
            tf_config["interval"],
            tf_config["period"],
            tf_config.get("resample"),
            tf_config.get("delta")
        )
        raw_macro, macro_meta = fetch_macro_data()

    min_required_bars = max(25 if tf_config["ma_slow"] <= 10 else 70, horizon + 60)
    if raw_price.empty or len(raw_price) < min_required_bars:
        st.error(f"⚠️ Historique insuffisant ({len(raw_price)} bougies sur {min_required_bars} requises) pour {asset_name} sur {tf_label}.")
        st.stop()

    data_train_able, data_full_live, active_thresh = build_features(
        raw_price,
        raw_macro,
        horizon,
        tf_config["thresh"],
        tf_config["ma_fast"],
        tf_config["ma_slow"],
        use_atr=use_atr_dynamic,
        k_atr=atr_k
    )

    if len(data_train_able) < 80:
        st.warning(
            f"⚠️ Horizon de +{horizon} bougies trop grand pour l'historique exploitable ({len(data_train_able)} lignes). "
            f"Réduisez l'horizon ou sélectionnez un timeframe avec plus d'historique."
        )
        st.stop()

    macro_active = not (macro_meta["is_simulated"] and exclude_sim_macro)
    active_feature_cols = list(TECH_FEATURE_COLS) + (list(MACRO_FEATURE_COLS) if macro_active else [])

    X_all = data_train_able[active_feature_cols].ffill().fillna(0.0)
    y_all = data_train_able['Target']
    data_sig = f"{ticker}_{tf_label}_{horizon}_{use_atr_dynamic}_{atr_k}_{macro_active}_{len(X_all)}_{data_full_live.index[-1]}"

# ==============================================================================
# PAGE 1 : TERMINAL D'ANALYSE LIVE
# ==============================================================================
if page == "📊 Terminal d'Analyse Live":
    primary_model, calibration_applied = train_primary_live_engine(
        X_all, y_all, horizon, use_calibrated_probs, data_sig
    )

    current_candle = data_full_live.iloc[[-1]]
    current_time = current_candle.index[-1]
    current_price = float(current_candle['Close'].iloc[-1])
    now_local_time = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    lag_minutes = int((now_local_time - current_time).total_seconds() // 60)
    target_future_time = current_time + (tf_config["delta"] * horizon)

    latest_X = current_candle[active_feature_cols].ffill().fillna(0.0)
    latest_probs = primary_model.predict_proba(latest_X)[0]
    prob_map = {int(cls): float(p) for cls, p in zip(primary_model.classes_, latest_probs)}

    prob_bull_raw = prob_map.get(1, 0.0)
    prob_neut_raw = prob_map.get(0, 0.0)
    prob_bear_raw = prob_map.get(-1, 0.0)

    p_bull = prob_bull_raw * 100.0
    p_neut = prob_neut_raw * 100.0
    p_bear = prob_bear_raw * 100.0

    probs_dict = {
        "Haussier (+1)": prob_bull_raw,
        "Neutre (0)": prob_neut_raw,
        "Baissier (-1)": prob_bear_raw,
    }
    sorted_modalites = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
    top_label, top_prob = sorted_modalites[0]
    second_prob = sorted_modalites[1][1]

    vol_regime_now = float(current_candle['Vol_Regime'].iloc[-1])
    bb_width_now = float(current_candle['BB_Width'].iloc[-1])
    bb_width_median = float(data_full_live['BB_Width'].tail(100).median())

    if top_label == "Neutre (0)":
        low_vol_context = (vol_regime_now <= 1.15) or (bb_width_now <= bb_width_median * 1.10)
        high_confidence = (top_prob >= conf_threshold) and ((top_prob - second_prob) >= margin_threshold) and low_vol_context
    else:
        high_confidence = (top_prob >= conf_threshold) and ((top_prob - second_prob) >= margin_threshold)

    if high_confidence:
        verdict_signal = f"CONVICTION STATISTIQUE ÉLEVÉE : {top_label} ({top_prob*100:.1f}% | Écart +{(top_prob - second_prob)*100:.1f}%)"
        verdict_color = "#10b981" if "Haussier" in top_label else ("#ef4444" if "Baissier" in top_label else "#f59e0b")
    else:
        verdict_signal = f"FILTRE D'INCERTITUDE ACTIF — Dominant : {top_label} ({top_prob*100:.1f}%, Écart {(top_prob - second_prob)*100:.1f}%)"
        verdict_color = "#38bdf8"

    st.markdown(f"# 📈 {asset_name} <span style='font-size:1rem; color:#38bdf8;'>({ticker} • {tf_label})</span>", unsafe_allow_html=True)

    candle_status_txt = "CLÔTURÉE" if price_quality["last_candle_closed"] else "EN COURS (NON CLÔTURÉE)"
    st.caption(
        f"Heure actuelle : **{now_local_time.strftime('%Y-%m-%d %H:%M')}** &bull; "
        f"Dernière bougie : **{current_time.strftime('%Y-%m-%d %H:%M')}** [{candle_status_txt} • Écart : **{lag_minutes} min**] "
        f"(Prix : **{current_price:.4f}**) ➔ Horizon cible : **{target_future_time.strftime('%Y-%m-%d %H:%M')}** (+{horizon} bougies)"
    )

    if not price_quality["last_candle_closed"]:
        st.info(f"⏳ **Statut Bougie Live** : La dernière bougie ({current_time.strftime('%H:%M')}) est encore en cours de formation. Les indicateurs techniques peuvent évoluer jusqu'à sa clôture.")
    if macro_meta["is_simulated"]:
        if macro_active:
            st.warning(f"⚠️ **{macro_meta['status']}** : {macro_meta['message']} Les variables macroéconomiques simulées sont actuellement incluses.")
        else:
            st.info(f"🛡️ **Mode Dégradé Sécurisé** : Flux FRED indisponible (`{macro_meta['status']}`). Le moteur fonctionne uniquement sur les {len(TECH_FEATURE_COLS)} variables techniques réelles.")

    st.markdown(f"""
    <div class="verdict-box" style="border-left-color: {verdict_color};">
        <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; font-weight: 700;">
            Synthèse Probabiliste &amp; Filtre de Conviction (Seuil {conf_threshold*100:.0f}% • Marge {margin_threshold*100:.0f}%)
        </div>
        <div style="font-size: 1.12rem; font-weight: 800; color: {verdict_color}; margin-top: 4px;">
            {verdict_signal}
        </div>
        <div style="font-size: 0.8rem; color: #64748b; margin-top: 4px;">
            Régime Volatilité : <b>{vol_regime_now:.2f}x</b> &bull; Barrière active : <b>±{active_thresh*100:.2f}%</b> &bull;
            Calibration : <b>{'Active (Sigmoid Chronologique)' if calibration_applied else 'Brute'}</b> &bull;
            Données Macro : <b>{macro_meta['status']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<div class="section-header">🎯 Matrice de Probabilités Conditionnelles (Horizon +{horizon} bougie(s))</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Haussier (+1)</div>
            <div class="card-value-bull">{p_bull:.1f}%</div>
            <div class="card-sub">Barrière > {current_price * (1 + active_thresh):.4f} (+{active_thresh*100:.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Neutre (0)</div>
            <div class="card-value-neut">{p_neut:.1f}%</div>
            <div class="card-sub">Zone ±{active_thresh*100:.2f}% autour du prix</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Baissier (-1)</div>
            <div class="card-value-bear">{p_bear:.1f}%</div>
            <div class="card-sub">Barrière < {current_price * (1 - active_thresh):.4f} (-{active_thresh*100:.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        cpi_now = float(current_candle['CPI_YoY'].iloc[-1]) if pd.notna(current_candle['CPI_YoY'].iloc[-1]) else np.nan
        pce_now = float(current_candle['Core_PCE'].iloc[-1]) if pd.notna(current_candle['Core_PCE'].iloc[-1]) else np.nan
        macro_badge = "FRED RÉEL" if not macro_meta["is_simulated"] else "SIMULÉ"
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Macro Inflation ({macro_badge})</div>
            <div class="card-value-info" style="font-size:1.6rem;">{cpi_now:.1f}% <span style="font-size:1rem; color:#94a3b8;">| {pce_now:.1f}%</span></div>
            <div class="card-sub">CPI YoY Natif | Core PCE Natif</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🕯️ Structure Technique & Illustration Visuelle des Scénarios</div>', unsafe_allow_html=True)
    st.caption("Note méthodologique : L'enveloppe projetée à droite illustre géométriquement les barrières de volatilité (±ATR × √t) et l'asymétrie des probabilités de classification ; il ne s'agit pas d'une prévision point-par-point issue d'un modèle de régression.")

    plot_df = data_full_live.iloc[-150:]
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28]
    )

    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df['Open'], high=plot_df['High'],
        low=plot_df['Low'], close=plot_df['Close'],
        name="Prix Historique",
        increasing_line_color='#10b981', decreasing_line_color='#ef4444'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MA_Fast'], name=f"MA {tf_config['ma_fast']}", line=dict(color='#38bdf8', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Upper'], name="BB Sup", line=dict(color='rgba(148, 163, 184, 0.4)', width=1, dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Lower'], name="BB Inf", line=dict(color='rgba(148, 163, 184, 0.4)', width=1, dash='dot'), fill='tonexty', fillcolor='rgba(56, 189, 248, 0.05)'), row=1, col=1)

    future_dates = [current_time + (tf_config["delta"] * i) for i in range(0, horizon + 1)]
    bull_path = [current_price * (1 + active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]
    bear_path = [current_price * (1 - active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]
    prob_asymmetry = (p_bull - p_bear) / 100.0
    asymmetry_path = [current_price * (1 + prob_asymmetry * active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]

    fig.add_trace(go.Scatter(
        x=future_dates, y=bull_path,
        name=f"Borne Scénario Haussier ({p_bull:.1f}%)",
        line=dict(color='#10b981', width=2, dash='dash')
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=future_dates, y=bear_path,
        name=f"Borne Scénario Baissier ({p_bear:.1f}%)",
        line=dict(color='#ef4444', width=2, dash='dash'),
        fill='tonexty', fillcolor='rgba(56, 189, 248, 0.08)'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=future_dates, y=asymmetry_path,
        name="Barycentre Probabiliste (Illustration)",
        line=dict(color='#f59e0b', width=2.5)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['RSI'], name="RSI", line=dict(color='#a855f7', width=1.8)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239, 68, 68, 0.5)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(16, 185, 129, 0.5)", row=2, col=1)

    fig.update_layout(
        height=600,
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("🛡️ Data Quality Monitor — Traçabilité, Fraîcheur & Audit des Sources", expanded=False):
        dq1, dq2, dq3, dq4 = st.columns(4)
        with dq1:
            st.metric("Flux Prix (OHLCV)", price_quality["status"], f"{price_quality['clean_rows']} bougies valides")
        with dq2:
            st.metric("Dernière Bougie", "Clôturée" if price_quality["last_candle_closed"] else "En cours", price_quality["last_timestamp"])
        with dq3:
            st.metric("Flux Macro (FRED)", macro_meta["status"], f"Lag pub. : +{macro_meta['publication_lag_days']}j")
        with dq4:
            rs_info = price_quality["resample_audit"]
            rs_txt = f"{rs_info['rule']} ({rs_info['incomplete_bins_dropped']} partiels)" if rs_info["applied"] else "Natif (Aucun)"
            st.metric("Doublons / Resampling", f"{price_quality['duplicates_removed']} doublons", rs_txt)

        if macro_meta["last_real_dates"]:
            dates_df = pd.DataFrame([
                {"Indicateur FRED": k, "Dernière Observation Réelle": v, "Statut": "DATA_OK"}
                for k, v in macro_meta["last_real_dates"].items()
            ])
            st.dataframe(dates_df, use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 2 : MULTI-ASSET RESEARCH DASHBOARD
# ==============================================================================
elif page == "🌐 Multi-Asset Research":
    st.markdown("# 🌐 Multi-Asset Research Dashboard")
    st.markdown("<p style='color: #94a3b8;'>Comparaison transversale de la disponibilité historique, des régimes de volatilité (ATR) et des rendements annualisés en données journalières (D1).</p>", unsafe_allow_html=True)

    selected_cat = st.selectbox("Sélectionner une classe d'actifs à comparer", list(ASSETS.keys()))
    if st.button("🚀 Lancer le diagnostic comparatif Multi-Actifs", use_container_width=False):
        rows_ma = []
        with st.spinner(f"Extraction des séries journalières pour {selected_cat}..."):
            for name_a, sym_a in ASSETS[selected_cat].items():
                df_a, q_a = fetch_data(sym_a, "1d", "5y", None, pd.Timedelta(days=1))
                if not df_a.empty and len(df_a) > 30:
                    rets_a = df_a['Close'].pct_change().dropna()
                    ann_vol = float(rets_a.std() * np.sqrt(252) * 100)
                    ann_ret = float(((df_a['Close'].iloc[-1] / df_a['Close'].iloc[0]) ** (252 / len(df_a)) - 1) * 100)
                    tr_a = pd.concat([
                        df_a['High'] - df_a['Low'],
                        np.abs(df_a['High'] - df_a['Close'].shift()),
                        np.abs(df_a['Low'] - df_a['Close'].shift())
                    ], axis=1).max(axis=1)
                    atr_pct = float((tr_a.rolling(14).mean() / df_a['Close']).iloc[-1] * 100)
                    rows_ma.append({
                        "Instrument": name_a,
                        "Ticker": sym_a,
                        "Statut": q_a["status"],
                        "Bougies D1 (5 ans)": len(df_a),
                        "Dernière Date": q_a["last_timestamp"][:10],
                        "Dernier Prix": round(float(df_a['Close'].iloc[-1]), 4),
                        "ATR 14j (%)": round(atr_pct, 2),
                        "Volatilité Annualisée (%)": round(ann_vol, 2),
                        "CAGR 5 ans (%)": round(ann_ret, 2)
                    })
                else:
                    rows_ma.append({
                        "Instrument": name_a,
                        "Ticker": sym_a,
                        "Statut": "DATA_UNAVAILABLE",
                        "Bougies D1 (5 ans)": 0,
                        "Dernière Date": "N/A",
                        "Dernier Prix": np.nan,
                        "ATR 14j (%)": np.nan,
                        "Volatilité Annualisée (%)": np.nan,
                        "CAGR 5 ans (%)": np.nan
                    })

        df_ma = pd.DataFrame(rows_ma)
        st.dataframe(df_ma, use_container_width=True, hide_index=True)

        valid_ma = df_ma.dropna(subset=["Volatilité Annualisée (%)"])
        if not valid_ma.empty:
            fig_ma = go.Figure(go.Bar(
                x=valid_ma["Instrument"],
                y=valid_ma["Volatilité Annualisée (%)"],
                marker_color="#38bdf8",
                text=valid_ma["Volatilité Annualisée (%)"].map(lambda x: f"{x:.1f}%"),
                textposition="auto"
            ))
            fig_ma.update_layout(
                title=f"Profil de Volatilité Annualisée — {selected_cat} (5 ans)",
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                height=380
            )
            st.plotly_chart(fig_ma, use_container_width=True)

# ==============================================================================
# PAGE 3 : AUDIT & MODÈLES (SÉCURISÉE — AUCUN ENTRAÎNEMENT AVANT AUTH)
# ==============================================================================
elif page == "🔐 Audit & Modèles (Sécurisé)":
    st.markdown("# 🔐 Laboratoire Quantitatif — Validation Purgée, Calibration & Drift")

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.markdown("""
        <div class="pro-card" style="max-width: 520px; margin: 40px auto; text-align: left;">
            <h3 style="color: #38bdf8; margin-top: 0;">Accès Restreint — Centre de Validation Scientifique</h3>
            <p style="color: #94a3b8; font-size: 0.9rem;">
                L'entraînement multi-modèles, l'audit de calibration probabiliste et la détection de dérive (Drift) sont verrouillés côté serveur jusqu'à authentification.
            </p>
        </div>
        """, unsafe_allow_html=True)

        _, col_auth, _ = st.columns([1, 1.5, 1])
        with col_auth:
            pwd_input = st.text_input("Clé d'accès Recherche", type="password", placeholder="Entrez le secret d'audit...")
            if st.button("Déverrouiller le Centre d'Audit", use_container_width=True):
                if pwd_input == get_audit_secret():
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("❌ Clé d'authentification invalide. Accès refusé.")
        st.stop()

    col_top1, col_top2 = st.columns([5, 1])
    with col_top1:
        st.success(f"✅ Session authentifiée • Protocole Train / Purge (-{horizon}b) / Validation / Purge (-{horizon}b) / Test Final")
    with col_top2:
        if st.button("🔒 Verrouiller"):
            st.session_state["authenticated"] = False
            st.rerun()

    with st.spinner("Exécution du protocole de validation temporelle purgée et de calibration..."):
        audit_pack = run_full_scientific_audit(
            X_all, y_all, horizon, use_calibrated_probs, conf_threshold, margin_threshold, data_sig
        )

    df_audit = audit_pack["df_audit"]
    best_model_name = audit_pack["best_model_name"]
    X_train, y_train = audit_pack["X_train"], audit_pack["y_train"]
    X_val, y_val = audit_pack["X_val"], audit_pack["y_val"]
    X_test, y_test = audit_pack["X_test"], audit_pack["y_test"]

    st.markdown('<div class="section-header">📊 1. Dimensionnement & Purge Temporelle Anti-Chevauchement</div>', unsafe_allow_html=True)
    ds1, ds2, ds3, ds4 = st.columns(4)
    with ds1:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Train (65%)</div>
            <div class="card-value-bull">{len(X_train):,}</div>
            <div class="card-sub">Apprentissage initial</div>
        </div>
        """, unsafe_allow_html=True)
    with ds2:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Validation (15%)</div>
            <div class="card-value-info">{len(X_val):,}</div>
            <div class="card-sub">Sélection modèle (après purge -{horizon}b)</div>
        </div>
        """, unsafe_allow_html=True)
    with ds3:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Test Final Purgé (20%)</div>
            <div class="card-value-neut">{len(X_test):,}</div>
            <div class="card-sub">Évaluation finale (après purge -{horizon}b)</div>
        </div>
        """, unsafe_allow_html=True)
    with ds4:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Modèle Retenu (Val)</div>
            <div class="card-value-info" style="font-size:1.25rem;">{best_model_name.split(' ')[0]}</div>
            <div class="card-sub">Sélectionné sur Val Log-Loss</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">⚖️ 2. Comparatif Scientifique (Sélection sur Validation, Score sur Test Purgé)</div>', unsafe_allow_html=True)
    df_display = df_audit.drop(columns=["Brier_Detail"]).copy()
    df_display["Val Log-Loss (Sélection)"] = df_display["Val Log-Loss (Sélection)"].map("{:.4f}".format)
    df_display["Test Accuracy"] = (df_display["Test Accuracy"] * 100).map("{:.2f}%".format)
    df_display["Balanced Accuracy"] = (df_display["Balanced Accuracy"] * 100).map("{:.2f}%".format)
    df_display["Macro-F1"] = df_display["Macro-F1"].map("{:.4f}".format)
    df_display["Test Log-Loss"] = df_display["Test Log-Loss"].map("{:.4f}".format)
    df_display["Score de Brier"] = df_display["Score de Brier"].map("{:.4f}".format)
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header">🔄 3. Validation Walk-Forward Temporelle Purgée</div>', unsafe_allow_html=True)
    if not audit_pack["wf_df"].empty:
        st.dataframe(audit_pack["wf_df"], use_container_width=True, hide_index=True)
    else:
        st.info("Historique insuffisant pour découper 4 fenêtres walk-forward purgées avec cet horizon.")

    st.markdown('<div class="section-header">🎯 4. Probability Calibration Lab (Fiabilité par Classe & ROC)</div>', unsafe_allow_html=True)
    y_score_best = audit_pack["test_probas_map"][best_model_name]
    y_test_bin = label_binarize(y_test, classes=[-1, 0, 1])
    class_labels = {0: "Baissier (-1)", 1: "Neutre (0)", 2: "Haussier (+1)"}
    class_colors = {0: "#ef4444", 1: "#f59e0b", 2: "#10b981"}

    col_cal, col_roc = st.columns(2)
    with col_cal:
        fig_cal = go.Figure()
        fig_cal.add_shape(type='line', line=dict(dash='dash', color='gray', width=1.5), x0=0, x1=1, y0=0, y1=1)
        for i in range(3):
            if len(np.unique(y_test_bin[:, i])) == 2:
                prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_score_best[:, i], n_bins=6, strategy="quantile")
                fig_cal.add_trace(go.Scatter(
                    x=prob_pred, y=prob_true, mode="lines+markers",
                    name=f"{class_labels[i]}",
                    line=dict(color=class_colors[i], width=2.5)
                ))
        fig_cal.update_layout(
            title=f"Diagramme de Fiabilité (Calibration) — {best_model_name.split(' ')[0]}",
            xaxis_title="Probabilité Moyenne Prédite",
            yaxis_title="Fréquence Réelle Observée",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            height=400,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_cal, use_container_width=True)

        best_brier_detail = df_audit[df_audit["Modèle IA"] == best_model_name].iloc[0]["Brier_Detail"]
        st.caption(
            f"**Brier Score décomposé par classe ({best_model_name.split(' ')[0]})** : "
            f"Baissier = `{best_brier_detail['Baissier (-1)']:.4f}` | "
            f"Neutre = `{best_brier_detail['Neutre (0)']:.4f}` | "
            f"Haussier = `{best_brier_detail['Haussier (+1)']:.4f}`"
        )

    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_shape(type='line', line=dict(dash='dash', color='gray', width=1.5), x0=0, x1=1, y0=0, y1=1)
        for i in range(3):
            if len(np.unique(y_test_bin[:, i])) == 2:
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score_best[:, i])
                roc_auc = auc(fpr, tpr)
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    name=f"{class_labels[i]} (AUC = {roc_auc:.2f})",
                    line=dict(color=class_colors[i], width=2.5)
                ))
        fig_roc.update_layout(
            title=f"Courbes ROC Hors-Échantillon — {best_model_name.split(' ')[0]}",
            xaxis_title="Taux de Faux Positifs (FPR)",
            yaxis_title="Taux de Vrais Positifs (TPR)",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            height=400,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown('<div class="section-header">🧠 5. Explainable AI — Impact sur la Log-Loss par Permutation (Hors-Échantillon)</div>', unsafe_allow_html=True)
    perm_df = audit_pack["perm_df"]
    fig_imp = go.Figure(go.Bar(
        x=perm_df["Importance_LogLoss"],
        y=perm_df["Variable"],
        orientation='h',
        marker_color=['#10b981' if "03" in fam else ('#f59e0b' if "04" in fam else '#38bdf8') for fam in perm_df["Famille"]],
        text=perm_df["Famille"],
        textposition='auto'
    ))
    fig_imp.update_layout(
        title="Dégradation de la Log-Loss lors de la permutation de chaque variable (Test Purgé)",
        xaxis_title="Gain de Log-Loss (Contribution réelle à la qualité probabiliste)",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=480,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown('<div class="section-header">📡 6. Model Drift Monitor — Stabilité des Distributions (Train vs Test Récent)</div>', unsafe_allow_html=True)
    drift_rows = []
    for col in active_feature_cols:
        tr_mean, tr_std = float(X_train[col].mean()), float(X_train[col].std()) + 1e-9
        te_mean = float(X_test[col].mean())
        z_shift = abs(te_mean - tr_mean) / tr_std
        status_drift = "STABLE" if z_shift < 1.0 else ("DÉRIVE MODÉRÉE" if z_shift < 2.0 else "RUPTURE DE RÉGIME")
        drift_rows.append({
            "Variable": col,
            "Famille": VARIABLE_REGISTRY.get(col, {}).get("family", "Autre"),
            "Moyenne Train": round(tr_mean, 4),
            "Moyenne Test": round(te_mean, 4),
            "Décalage Standardisé (|Z|)": round(z_shift, 2),
            "Diagnostic Drift": status_drift
        })
    df_drift = pd.DataFrame(drift_rows).sort_values("Décalage Standardisé (|Z|)", ascending=False)

    dist_tr = y_train.value_counts(normalize=True).reindex([-1, 0, 1], fill_value=0.0) * 100
    dist_te = y_test.value_counts(normalize=True).reindex([-1, 0, 1], fill_value=0.0) * 100
    st.caption(
        f"**Distribution de la Cible (Train vs Test)** : "
        f"Baissier `{dist_tr[-1]:.1f}% → {dist_te[-1]:.1f}%` | "
        f"Neutre `{dist_tr[0]:.1f}% → {dist_te[0]:.1f}%` | "
        f"Haussier `{dist_tr[1]:.1f}% → {dist_te[1]:.1f}%`"
    )
    st.dataframe(df_drift, use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 4 : À PROPOS & DICTIONNAIRE STRUCTURÉ DES VARIABLES
# ==============================================================================
elif page == "📖 À propos":
    st.markdown("# 📖 À propos de BK16 Market Intelligence Lab")
    st.markdown("<p style='color: #94a3b8; font-size: 1.1rem;'>Plateforme de recherche quantitative, d'analyse multi-actifs et de modélisation probabiliste sous contraintes strictes d'absence de fuite temporelle.</p>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">🏛️ Architecture Scientifique & Gouvernance</div>', unsafe_allow_html=True)
    col_ab1, col_ab2 = st.columns(2)
    with col_ab1:
        st.markdown("""
        <div class="pro-card" style="text-align: left; height: 100%;">
            <h3 style="color: #38bdf8; margin-top: 0;">🔬 Rigueur Statistique</h3>
            <p style="color: #cbd5e1; font-size: 0.92rem; line-height: 1.6;">
                Les transformations macroéconomiques sont calculées sur leur fréquence native (mensuelle/quotidienne) avec décalage de publication, sans aucun remplissage rétroactif (<code>bfill</code>). La validation intègre une purge temporelle proportionnelle à l'horizon.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_ab2:
        st.markdown("""
        <div class="pro-card" style="text-align: left; height: 100%;">
            <h3 style="color: #10b981; margin-top: 0;">📐 Cadre de Recherche</h3>
            <p style="color: #cbd5e1; font-size: 0.92rem; line-height: 1.6;">
                Cet outil fournit des estimations de probabilités conditionnelles et des diagnostics de calibration à des fins de recherche quantitative. Il ne constitue pas un conseil en investissement ni une recommandation d'exécution financière.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🗂️ Architecture du Système de Variables (5 Familles)</div>', unsafe_allow_html=True)
    reg_rows = [
        {
            "Variable": var_name,
            "Famille": meta["family"],
            "Fréquence": meta["freq"],
            "Source": meta["source"],
            "Définition": meta["desc"]
        }
        for var_name, meta in VARIABLE_REGISTRY.items()
    ]
    st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

# --- FOOTER GLOBAL FIXÉ EN BAS À DROITE ---
st.markdown('<div class="footer-bk16">⚡ Engineered by <b>BK16 QUANT LAB</b> • Research Edition</div>', unsafe_allow_html=True)
