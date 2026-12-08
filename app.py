import os
import base64
import datetime
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import ks_2samp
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

# Calendrier conservateur de disponibilité par série FRED (jours après la fin de période de référence)
MACRO_AVAILABILITY_LAG_DAYS = {
    "FEDFUNDS": 2,
    "CPIAUCSL": 15,
    "PPIACO": 15,
    "PCEPI": 30,
    "PAYEMS": 7,
    "DGS10": 1,
    "VIXCLS": 1
}

CONFIDENCE_BINS = [
    (0.40, 0.50, "40% - 50%"),
    (0.50, 0.60, "50% - 60%"),
    (0.60, 0.70, "60% - 70%"),
    (0.70, 0.80, "70% - 80%"),
    (0.80, 1.01, "> 80%")
]

# --- CONFIGURATION DE LA PAGE ---
bk16_finance_icon = """data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="%230b0f19" stroke="%2310b981" stroke-width="3"/><line x1="18" y1="16" x2="18" y2="48" stroke="%23ef4444" stroke-width="2.5"/><rect x="14" y="24" width="8" height="16" rx="1.5" fill="%23ef4444"/><line x1="32" y1="12" x2="32" y2="46" stroke="%2310b981" stroke-width="2.5"/><rect x="28" y="18" width="8" height="18" rx="1.5" fill="%2310b981"/><line x1="46" y1="10" x2="46" y2="40" stroke="%2310b981" stroke-width="2.5"/><rect x="42" y="14" width="8" height="16" rx="1.5" fill="%2310b981"/><path d="M12 46 Q 28 38, 52 14" fill="none" stroke="%2338bdf8" stroke-width="3" stroke-linecap="round"/></svg>"""

st.set_page_config(
    page_title="BK16 Market Intelligence Lab | Quant V4.1",
    page_icon=bk16_finance_icon,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DESIGN INSTITUTIONNEL ---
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

st.markdown("""
<div class="fixed-ticker">
    <marquee behavior="scroll" direction="left" scrollamount="6" style="font-family: monospace; font-size: 0.9rem; color: #38bdf8; font-weight: bold; letter-spacing: 1.5px;">
        ⚡ &nbsp; BK16 MARKET INTELLIGENCE LAB &nbsp;&bull;&nbsp; 
        QUANTITATIVE ENGINE V4.1 (TRAIN-ONLY IMPUTATION &amp; POINT-IN-TIME GATES) &nbsp;&bull;&nbsp; 
        CALENDAR-AWARE RESAMPLING &amp; CONCEPT DRIFT TRACKING &nbsp;&bull;&nbsp; 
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

TIMEFRAMES = {
    "5 Minutes (Scalping M5)": {"interval": "5m", "native_min": 5, "period": "60d", "thresh": 0.0008, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=5)},
    "15 Minutes (Intraday M15)": {"interval": "15m", "native_min": 15, "period": "60d", "thresh": 0.0015, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=15)},
    "30 Minutes (Intraday M30)": {"interval": "30m", "native_min": 30, "period": "60d", "thresh": 0.0020, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(minutes=30)},
    "1 Heure (Intraday H1)": {"interval": "1h", "native_min": 60, "period": "730d", "thresh": 0.0025, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=1)},
    "2 Heures (Swing Court H2)": {"interval": "1h", "native_min": 60, "period": "730d", "resample": "2h", "bin_min": 120, "thresh": 0.0032, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=2)},
    "4 Heures (Swing H4)": {"interval": "1h", "native_min": 60, "period": "730d", "resample": "4h", "bin_min": 240, "thresh": 0.0040, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(hours=4)},
    "1 Jour (Daily D1)": {"interval": "1d", "native_min": 1440, "period": "10y", "thresh": 0.0050, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(days=1)},
    "1 Semaine (Hebdo W1)": {"interval": "1wk", "native_min": 10080, "period": "20y", "thresh": 0.0120, "ma_fast": 20, "ma_slow": 50, "delta": pd.Timedelta(weeks=1)},
    "1 Mois (Mensuel MN)": {"interval": "1mo", "native_min": 43200, "period": "max", "thresh": 0.0250, "ma_fast": 12, "ma_slow": 24, "delta": pd.Timedelta(days=30)},
    "1 An (Annuel Y1)": {"interval": "1mo", "native_min": 43200, "period": "max", "resample": "1YE", "bin_min": 43200, "thresh": 0.0600, "ma_fast": 5, "ma_slow": 10, "delta": pd.Timedelta(days=365)}
}

VARIABLE_REGISTRY = {
    "Returns": {"family": "01 — Market Data", "freq": "Native TF", "source": "Yahoo Finance", "desc": "Rendement en pourcentage d'une bougie à l'autre."},
    "OBV": {"family": "01 — Market Data", "freq": "Native TF", "source": "Yahoo Finance", "desc": "On-Balance Volume cumulé (actif uniquement si volume réel exploitable)."},
    "Dist_MA_Fast": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart relatif entre clôture et moyenne mobile rapide."},
    "Dist_MA_Slow": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart relatif entre clôture et moyenne mobile lente."},
    "RSI": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Oscillateur de momentum mesurant la vitesse des variations de prix."},
    "BB_Width": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Largeur normalisée des bandes de Bollinger."},
    "BB_Pos": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Position relative du prix dans le canal de Bollinger [0, 1]."},
    "MACD": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Convergence/divergence des EMA normalisée par le prix."},
    "ATR": {"family": "02 — Technical Statistics", "freq": "Native TF", "source": "Calcul interne", "desc": "Average True Range normalisé mesurant la volatilité réelle."},
    "Ret_Vol_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Rendement instantané normalisé par l'ATR courant."},
    "MACD_Vol_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Signal MACD normalisé par la volatilité courante (ATR)."},
    "Trend_Spread_Norm": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Écart entre MA rapide et MA lente normalisé par l'ATR."},
    "Vol_Regime": {"family": "04 — Market Regimes", "freq": "Native TF", "source": "Calcul interne", "desc": "Ratio ATR courant / ATR moyen long terme."},
    "Fed_Rate": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (+2j)", "source": "FRED (FEDFUNDS)", "desc": "Taux directeur effectif de la Réserve Fédérale."},
    "Yield_10Y": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne (+1j)", "source": "FRED (DGS10)", "desc": "Rendement des obligations du Trésor US à 10 ans."},
    "Yield_Spread": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne", "source": "FRED (DGS10 - FEDFUNDS)", "desc": "Écart de taux 10 ans moins taux directeur."},
    "VIX_Level": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne (+1j)", "source": "FRED (VIXCLS)", "desc": "Indice de volatilité implicite du S&P 500."},
    "VIX_Momentum": {"family": "03 — Macroeconomic Data", "freq": "Quotidienne native (5j)", "source": "FRED (VIXCLS)", "desc": "Variation sur 5 jours ouvrés calculée sur la fréquence quotidienne native."},
    "CPI_YoY": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (+15j)", "source": "FRED (CPIAUCSL)", "desc": "Inflation annuelle CPI calculée en fréquence native avec disponibilité décalée."},
    "PPI_YoY": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (+15j)", "source": "FRED (PPIACO)", "desc": "Inflation annuelle PPI calculée en fréquence native avec disponibilité décalée."},
    "Core_PCE": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (+30j)", "source": "FRED (PCEPI)", "desc": "Inflation annuelle PCE calculée en fréquence native avec disponibilité décalée."},
    "NFP_Change": {"family": "03 — Macroeconomic Data", "freq": "Mensuelle (+7j)", "source": "FRED (PAYEMS)", "desc": "Variation mensuelle nette de l'emploi non agricole (NFP)."}
}

BASE_TECH_COLS = [
    'Returns', 'Dist_MA_Fast', 'Dist_MA_Slow', 'RSI', 'BB_Width', 'BB_Pos', 'MACD', 'ATR',
    'Ret_Vol_Norm', 'MACD_Vol_Norm', 'Trend_Spread_Norm', 'Vol_Regime'
]
MACRO_FEATURE_COLS = [
    'Fed_Rate', 'Yield_10Y', 'Yield_Spread', 'VIX_Level', 'VIX_Momentum',
    'CPI_YoY', 'PPI_YoY', 'Core_PCE', 'NFP_Change'
]

# --- SÉCURITÉ : SECRET EXTERNE OBLIGATOIRE ---
def get_audit_secret() -> str | None:
    try:
        if "BK16_AUDIT_PASSWORD" in st.secrets:
            val = str(st.secrets["BK16_AUDIT_PASSWORD"]).strip()
            if val:
                return val
    except Exception:
        pass
    env_val = os.environ.get("BK16_AUDIT_PASSWORD", "").strip()
    return env_val if env_val else None

# --- BARRE LATÉRALE ---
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
    st.markdown('<span class="status-badge">● MOTEUR QUANTITATIF V4.1</span>', unsafe_allow_html=True)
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
        exclude_sim_macro = st.checkbox("Exclure macro si données indisponibles/simulées", value=True)
        block_unclosed_candle = st.checkbox("Abstention si dernière bougie non clôturée ou périmée", value=True)
        conf_threshold = st.slider("Seuil de confiance minimum (%)", min_value=40, max_value=80, value=55) / 100.0
        margin_threshold = st.slider("Écart minimum vs 2e scénario (%)", min_value=5, max_value=30, value=12) / 100.0

        st.markdown("---")
        if st.button("🔄 Actualiser les flux en direct", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

# --- 1. COLLECTE, CALENDRIER DES BOUGIES & POINT-IN-TIME MACRO ---
def _to_local_naive_index(df: pd.DataFrame, tz_name: str = LOCAL_TZ) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC").tz_convert(tz_name).tz_localize(None)
    else:
        idx = idx.tz_convert(tz_name).tz_localize(None)
    out = df.copy()
    out.index = idx
    return out

def _classify_candle_state(last_ts: pd.Timestamp, now_local: pd.Timestamp, delta_td: pd.Timedelta | None, symbol: str) -> tuple[str, int]:
    if delta_td is None:
        delta_td = pd.Timedelta(hours=24)
    age_seconds = max(0.0, (now_local - last_ts).total_seconds())
    age_minutes = int(age_seconds // 60)

    is_crypto = symbol.endswith("-USD")
    is_weekend = now_local.weekday() >= 5 and not is_crypto
    stale_limit = max(delta_td * 4, pd.Timedelta(hours=6)) if not is_weekend else pd.Timedelta(hours=72)

    if (now_local - last_ts) > stale_limit:
        return "DONNÉES PÉRIMÉES", age_minutes
    if (now_local - last_ts) < delta_td:
        return "BOUGIE EN FORMATION", age_minutes
    return "BOUGIE CLÔTURÉE", age_minutes

def _evaluate_volume_quality(df: pd.DataFrame, category_name: str) -> dict:
    has_vol_col = "Volume" in df.columns
    if not has_vol_col:
        return {"available": False, "nature": "ABSENT", "note": "Colonne Volume absente du flux."}
    vol_s = df["Volume"]
    non_null_ratio = float(vol_s.notna().mean()) if len(vol_s) > 0 else 0.0
    positive_ratio = float((vol_s.fillna(0) > 0).mean()) if len(vol_s) > 0 else 0.0
    if non_null_ratio < 0.5 or positive_ratio < 0.2:
        return {
            "available": False,
            "nature": "INSUFFISANT / NUL",
            "note": "Volume non exploitable sur cet instrument ; OBV désactivé sans volume fictif."
        }
    nature = "VOLUME DE TICKS (FX/CFD)" if category_name == "Forex (Devises)" else "VOLUME MARCHÉ / TICKS"
    return {"available": True, "nature": nature, "note": "Série de volume réelle exploitée."}

def _filter_complete_resampled_bins(df_native: pd.DataFrame, rule: str, bin_min: int, native_min: int) -> tuple[pd.DataFrame, dict]:
    """
    Contrôle la complétude de chaque bin rééchantillonné (ex. H2, H4) en tenant compte
    des fenêtres calendaires et des interruptions de cotation / jours fériés / week-ends.
    """
    agg_dict = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    if 'Volume' in df_native.columns:
        agg_dict['Volume'] = 'sum'

    resampled = df_native.resample(rule).agg(agg_dict)
    bar_counts = df_native['Close'].resample(rule).count()

    # Nombre théorique maximal de bougies natives dans une fenêtre complète
    max_possible_bars = max(1, int(round(bin_min / max(1, native_min))))
    # Tolérance minimale adaptée aux fenêtres de marché (ex. 2h sur H4 = 2 bougies H1 minimum, ou 75% du max)
    min_expected_bars = max(2, int(np.ceil(max_possible_bars * 0.75))) if max_possible_bars >= 3 else max_possible_bars

    # Détecter les bins incomplets (trop peu de bougies natives dans la fenêtre)
    incomplete_mask = (bar_counts < min_expected_bars) | resampled['Close'].isna()

    # Exclure aussi le dernier bin si sa fenêtre temporelle n'est pas encore achevée
    if len(resampled) > 0:
        bin_end = resampled.index[-1] + pd.tseries.frequencies.to_offset(rule)
        if df_native.index[-1] < bin_end:
            incomplete_mask.iloc[-1] = True

    removed_cnt = int(incomplete_mask.sum())
    clean_resampled = resampled.loc[~incomplete_mask].dropna(subset=['Open', 'High', 'Low', 'Close'])

    audit = {
        "applied": True,
        "rule": rule,
        "max_native_per_bin": max_possible_bars,
        "min_required_native": min_expected_bars,
        "incomplete_bins_removed": removed_cnt
    }
    return clean_resampled, audit

@st.cache_data(ttl=120)
def fetch_data(symbol, interval, period, resample_rule=None, delta_td=None, category_name="", bin_min=None, native_min=5):
    def _download_single(sym):
        data = yf.download(sym, period=period, interval=interval, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            if sym in data.columns.get_level_values(1):
                data = data.xs(sym, axis=1, level=1)
            else:
                data = data.droplevel(1, axis=1)
        data = data.sort_index()
        raw_cnt = len(data)
        dups_removed = int(data.index.duplicated().sum()) if raw_cnt > 0 else 0
        data = data[~data.index.duplicated(keep='last')].dropna(subset=['Open', 'High', 'Low', 'Close'])
        return _to_local_naive_index(data, LOCAL_TZ), raw_cnt, dups_removed

    df, raw_rows, dup_count = _download_single(symbol)
    now_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    source_used = f"Yahoo Finance ({symbol})"

    if symbol == "XAUUSD=X":
        is_stale = df.empty or ((now_local - df.index[-1]) > pd.Timedelta(minutes=15))
        if is_stale:
            df_gc, raw_gc, dup_gc = _download_single("GC=F")
            if not df_gc.empty and (df.empty or df_gc.index[-1] > df.index[-1]):
                df, raw_rows, dup_count = df_gc, raw_gc, dup_gc
                source_used = "Yahoo Finance (GC=F — Repli Gold COMEX)"

    resample_audit = {"applied": False, "rule": None, "incomplete_bins_removed": 0}
    if resample_rule and not df.empty:
        effective_bin_min = bin_min if bin_min is not None else int(delta_td.total_seconds() // 60) if delta_td is not None else 120
        df, resample_audit = _filter_complete_resampled_bins(df, resample_rule, effective_bin_min, native_min)

    vol_info = _evaluate_volume_quality(df, category_name)
    candle_state = "INDISPONIBLE"
    freshness_str = "N/A"
    lag_minutes = -1

    if not df.empty:
        last_ts = df.index[-1]
        freshness_str = str(now_local - last_ts).split('.')[0]
        candle_state, lag_minutes = _classify_candle_state(last_ts, now_local, delta_td, symbol)

    quality_report = {
        "status": "DATA_OK" if not df.empty else "DATA_UNAVAILABLE",
        "source": source_used,
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "duplicates_removed": dup_count,
        "missing_values": int(df[['Open', 'High', 'Low', 'Close']].isna().sum().sum()) if not df.empty else 0,
        "last_timestamp": df.index[-1].strftime("%Y-%m-%d %H:%M") if not df.empty else "N/A",
        "freshness_lag": freshness_str,
        "lag_minutes": lag_minutes,
        "candle_state": candle_state,
        "last_candle_closed": (candle_state == "BOUGIE CLÔTURÉE"),
        "resample_audit": resample_audit,
        "volume_info": vol_info
    }
    return df, quality_report

def _align_point_in_time_series(series: pd.Series, lag_days: int, target_index: pd.DatetimeIndex) -> pd.Series:
    """
    Aligne une série économique en respectant une date effective de disponibilité
    (observation_date + lag_days) sans aucun backfill ni fuite future.
    """
    s_clean = series.dropna().sort_index()
    if s_clean.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)
    avail_dates = pd.DatetimeIndex(s_clean.index) + pd.Timedelta(days=lag_days)
    pit_df = pd.DataFrame({"val": s_clean.to_numpy(dtype=float)}, index=avail_dates)
    pit_df = pit_df[~pit_df.index.duplicated(keep='last')].sort_index()
    # Union des dates cibles et dates de disponibilité puis ffill causal et reindex strict
    combined_idx = target_index.union(pit_df.index).sort_values()
    aligned = pit_df["val"].reindex(combined_idx).ffill().reindex(target_index)
    return aligned

@st.cache_data(ttl=86400)
def fetch_macro_data():
    """
    Collecte macro FRED en fréquence native + disponibilité point-in-time par série
    (sans bfill, sans valeur fictive en cas d'indisponibilité).
    Note : sans base ALFRED (vintage), les révisions historiques ultérieures ne sont pas
    reconstruites ; le module documente explicitement cette limite point-in-time.
    """
    import pandas_datareader.data as web
    start = datetime.date(1990, 1, 1)
    end = datetime.date.today()

    daily_tickers = ['DGS10', 'VIXCLS']
    monthly_tickers = ['FEDFUNDS', 'CPIAUCSL', 'PPIACO', 'PCEPI', 'PAYEMS']

    try:
        raw_daily = web.DataReader(daily_tickers, 'fred', start, end).sort_index()
        raw_monthly = web.DataReader(monthly_tickers, 'fred', start, end).sort_index()

        last_real_dates = {}
        for col in daily_tickers + monthly_tickers:
            if col in raw_daily.columns:
                s = raw_daily[col].dropna()
            elif col in raw_monthly.columns:
                s = raw_monthly[col].dropna()
            else:
                s = pd.Series(dtype=float)
            if not s.empty:
                last_real_dates[col] = s.index[-1].strftime("%Y-%m-%d")

        full_daily_idx = pd.date_range(start, end, freq='D')

        # Transformations sur fréquence native avant disponibilité point-in-time
        vix_native = raw_daily['VIXCLS'].dropna().sort_index()
        vix_mom_native = vix_native.pct_change(5, fill_method=None)

        monthly_clean = raw_monthly.dropna(how='all').sort_index()
        fed_native = monthly_clean['FEDFUNDS']
        cpi_yoy_native = monthly_clean['CPIAUCSL'].pct_change(12, fill_method=None) * 100.0
        ppi_yoy_native = monthly_clean['PPIACO'].pct_change(12, fill_method=None) * 100.0
        pce_yoy_native = monthly_clean['PCEPI'].pct_change(12, fill_method=None) * 100.0
        nfp_diff_native = monthly_clean['PAYEMS'].diff(1)

        macro_df = pd.DataFrame({
            'Yield_10Y': _align_point_in_time_series(raw_daily['DGS10'], MACRO_AVAILABILITY_LAG_DAYS['DGS10'], full_daily_idx),
            'VIX_Level': _align_point_in_time_series(raw_daily['VIXCLS'], MACRO_AVAILABILITY_LAG_DAYS['VIXCLS'], full_daily_idx),
            'VIX_Momentum': _align_point_in_time_series(vix_mom_native, MACRO_AVAILABILITY_LAG_DAYS['VIXCLS'], full_daily_idx),
            'Fed_Rate': _align_point_in_time_series(fed_native, MACRO_AVAILABILITY_LAG_DAYS['FEDFUNDS'], full_daily_idx),
            'CPI_YoY': _align_point_in_time_series(cpi_yoy_native, MACRO_AVAILABILITY_LAG_DAYS['CPIAUCSL'], full_daily_idx),
            'PPI_YoY': _align_point_in_time_series(ppi_yoy_native, MACRO_AVAILABILITY_LAG_DAYS['PPIACO'], full_daily_idx),
            'Core_PCE': _align_point_in_time_series(pce_yoy_native, MACRO_AVAILABILITY_LAG_DAYS['PCEPI'], full_daily_idx),
            'NFP_Change': _align_point_in_time_series(nfp_diff_native, MACRO_AVAILABILITY_LAG_DAYS['PAYEMS'], full_daily_idx),
        }, index=full_daily_idx)
        macro_df['Yield_Spread'] = macro_df['Yield_10Y'] - macro_df['Fed_Rate']

        macro_meta = {
            "status": "DATA_OK",
            "is_simulated": False,
            "source": "FRED (Point-in-Time Lagged Native — Sans vintage ALFRED)",
            "last_real_dates": last_real_dates,
            "lags_by_series": MACRO_AVAILABILITY_LAG_DAYS,
            "message": "Alignement point-in-time par indicateur (délais de publication appliqués ; révisions ALFRED non archivées)."
        }
        return macro_df, macro_meta

    except Exception as err:
        dates = pd.date_range(start, end, freq='D')
        macro_df = pd.DataFrame({
            c: np.nan for c in MACRO_FEATURE_COLS
        }, index=dates)
        macro_meta = {
            "status": "DATA_UNAVAILABLE",
            "is_simulated": True,
            "source": "INDISPONIBLE (Aucune valeur fictive injectée)",
            "last_real_dates": {},
            "lags_by_series": MACRO_AVAILABILITY_LAG_DAYS,
            "message": f"Flux FRED indisponible ({type(err).__name__}). Aucune valeur macro simulée injectée."
        }
        return macro_df, macro_meta

# --- 2. INGÉNIERIE DES VARIABLES & IMPUTATION POST-SPLIT ---
@st.cache_data(ttl=1800)
def build_features(df_price, df_macro, target_horizon, base_threshold, ma_fast, ma_slow, use_atr=True, k_atr=1.0, volume_available=False):
    macro_cols_needed = ['Fed_Rate', 'Yield_10Y', 'Yield_Spread', 'VIX_Level', 'VIX_Momentum', 'CPI_YoY', 'PPI_YoY', 'Core_PCE', 'NFP_Change']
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

    if volume_available and 'Volume' in df.columns:
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume'].fillna(0)).fillna(0).cumsum()
    else:
        df['OBV'] = np.nan

    df['Ret_Vol_Norm'] = df['Returns'] / (df['ATR'] + 1e-9)
    df['MACD_Vol_Norm'] = df['MACD'] / (df['ATR'] + 1e-9)
    df['Trend_Spread_Norm'] = ((df['MA_Fast'] - df['MA_Slow']) / (df['Close'] + 1e-9)) / (df['ATR'] + 1e-9)
    df['Vol_Regime'] = df['ATR'] / (df['ATR'].rolling(ma_slow).mean() + 1e-9)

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

    required_tech = ['MA_Slow', 'RSI', 'BB_Width', 'MACD', 'ATR', 'Vol_Regime', 'Returns']
    df_full_live = df.dropna(subset=required_tech).copy()
    df_train_able = df_full_live.iloc[:-target_horizon].copy()

    return df_train_able, df_full_live, scaled_threshold

def fit_train_imputers(df_train_part: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Calcule les médianes d'imputation UNIQUEMENT sur les données d'entraînement."""
    medians: dict[str, float] = {}
    for c in cols:
        if c in df_train_part.columns:
            med = df_train_part[c].ffill().median()
            medians[c] = float(med) if pd.notna(med) else 0.0
        else:
            medians[c] = 0.0
    return medians

def transform_with_train_imputers(df_part: pd.DataFrame, cols: list[str], train_medians: dict[str, float]) -> tuple[pd.DataFrame, float]:
    """Applique ffill causal puis les médianes issues UNIQUEMENT du Train."""
    sub = df_part[cols].ffill()
    missing_cnt = int(sub.isna().sum().sum())
    total_cells = max(1, sub.shape[0] * max(1, sub.shape[1]))
    missing_rate = (missing_cnt / total_cells) * 100.0
    for c in cols:
        sub[c] = sub[c].fillna(train_medians.get(c, 0.0))
    return sub, missing_rate

# --- 3. VALIDATION PURGÉE, GARDES-FOU, CONFIANCE & CONCEPT DRIFT ---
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
    full_probs = np.zeros((len(proba), 3), dtype=float)
    for idx_cls, cls_val in enumerate(classes):
        target_col = {-1: 0, 0: 1, 1: 2}[int(cls_val)]
        full_probs[:, target_col] = proba[:, idx_cls]
    # Normalisation stricte ligne par ligne pour garantir somme == 1.0
    row_sums = np.sum(full_probs, axis=1, keepdims=True)
    full_probs = np.where(row_sums > 0, full_probs / np.maximum(row_sums, 1e-12), 1.0 / 3.0)
    return full_probs

def validate_probability_matrix(probs: np.ndarray, name: str = "probabilités"):
    if probs.ndim != 2 or probs.shape[1] != 3 or len(probs) == 0:
        raise ValueError(f"Matrice de {name} invalide ou vide.")
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"Valeurs non finies détectées dans {name}.")
    if np.any(probs < -1e-9) or np.any(probs > 1.0 + 1e-9):
        raise ValueError(f"Probabilités hors bornes [0, 1] dans {name}.")
    row_sums = np.sum(probs, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(f"La somme des probabilités par ligne ne vaut pas 1.0 dans {name}.")

def fit_model_with_protocol(base_estimator, X_tr, y_tr, horizon: int, calibrate: bool):
    unique_classes = np.unique(y_tr)
    if not calibrate or len(X_tr) < (140 + horizon) or len(unique_classes) < 2:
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

def _make_base_models():
    return {
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42, max_iter=120, learning_rate=0.05),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "Régression Logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    }

def compute_confidence_bin_table(y_true: pd.Series, probs_3col: np.ndarray) -> pd.DataFrame:
    validate_probability_matrix(probs_3col, "confiance par tranche")
    y_arr = np.asarray(y_true)
    classes_3 = np.array([-1, 0, 1])
    pred_cls = classes_3[np.argmax(probs_3col, axis=1)]
    max_probs = np.max(probs_3col, axis=1)
    y_oh = pd.get_dummies(y_arr).reindex(columns=[-1, 0, 1], fill_value=0).values

    rows = []
    n_total = len(y_arr)
    for low, high, label in CONFIDENCE_BINS:
        mask = (max_probs >= low) & (max_probs < high)
        cnt = int(np.sum(mask))
        cov = (cnt / max(1, n_total)) * 100.0
        if cnt == 0:
            rows.append({
                "Tranche Confiance": label, "Observations": 0, "Couverture (%)": "0.0%",
                "Prob. Moyenne Prédite": "N/A", "Fréquence Observée": "N/A",
                "Écart Calibration": "N/A", "Log-Loss": "N/A", "Brier Score": "N/A"
            })
            continue
        obs_rate = float(np.mean(pred_cls[mask] == y_arr[mask])) * 100.0
        mean_pred = float(np.mean(max_probs[mask])) * 100.0
        gap = abs(obs_rate - mean_pred)
        ll_bin = log_loss(y_arr[mask], probs_3col[mask], labels=[-1, 0, 1])
        brier_bin = float(np.mean(np.sum((probs_3col[mask] - y_oh[mask]) ** 2, axis=1)))
        rows.append({
            "Tranche Confiance": label,
            "Observations": cnt,
            "Couverture (%)": f"{cov:.1f}%",
            "Prob. Moyenne Prédite": f"{mean_pred:.1f}%",
            "Fréquence Observée": f"{obs_rate:.1f}%",
            "Écart Calibration": f"{gap:.1f} pts",
            "Log-Loss": f"{ll_bin:.4f}",
            "Brier Score": f"{brier_bin:.4f}"
        })
    return pd.DataFrame(rows)

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

@st.cache_resource(ttl=1800)
def train_primary_live_engine(X_train_df: pd.DataFrame, y_train_ser: pd.Series, horizon: int, use_calibration: bool, data_signature: str):
    base_hgb = HistGradientBoostingClassifier(random_state=42, max_iter=120, learning_rate=0.05)
    model, is_calibrated = fit_model_with_protocol(base_hgb, X_train_df, y_train_ser, horizon, use_calibration)
    return model, is_calibrated

@st.cache_resource(ttl=1800)
def run_full_scientific_audit(df_train_able: pd.DataFrame, active_cols: list[str], horizon: int, use_calibration: bool, conf_thresh: float, margin_thresh: float, data_signature: str):
    n = len(df_train_able)
    train_end = int(n * 0.65)
    val_start = train_end + horizon
    val_end = int(n * 0.80)
    test_start = val_end + horizon

    if train_end < 80 or (val_end - val_start) < 20 or (n - test_start) < 20:
        raise ValueError(
            f"Échantillons insuffisants après purge (-{horizon} bougies) : "
            f"Train={train_end}, Val={max(0, val_end - val_start)}, Test={max(0, n - test_start)}."
        )

    raw_train = df_train_able.iloc[:train_end]
    raw_val = df_train_able.iloc[val_start:val_end]
    raw_test = df_train_able.iloc[test_start:]

    y_train = raw_train['Target']
    y_val = raw_val['Target']
    y_test = raw_test['Target']

    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("Toutes les classes cibles ne sont pas représentées dans chacun des segments Train / Validation / Test.")

    # Imputation strictement apprise sur Train puis appliquée à Val et Test
    audit_medians = fit_train_imputers(raw_train, active_cols)
    X_train, _ = transform_with_train_imputers(raw_train, active_cols, audit_medians)
    X_val, _ = transform_with_train_imputers(raw_val, active_cols, audit_medians)
    X_test, test_miss_pct = transform_with_train_imputers(raw_test, active_cols, audit_medians)

    modes_to_eval = [("Brut", False)] + ([("Calibré (Sigmoid)", True)] if use_calibration else [])
    comparison_rows = []
    trained_selected = {}
    test_probas_selected = {}

    for mode_label, cal_flag in modes_to_eval:
        for name, raw_clf in _make_base_models().items():
            clf, is_cal_ok = fit_model_with_protocol(raw_clf, X_train, y_train, horizon, cal_flag)
            val_probs = align_proba_matrix(clf.predict_proba(X_val), clf.classes_)
            validate_probability_matrix(val_probs, f"validation {name} ({mode_label})")
            val_ll = log_loss(y_val, val_probs, labels=[-1, 0, 1])

            test_preds = clf.predict(X_test)
            test_probs = align_proba_matrix(clf.predict_proba(X_test), clf.classes_)
            validate_probability_matrix(test_probs, f"test {name} ({mode_label})")

            acc = accuracy_score(y_test, test_preds)
            bal_acc = balanced_accuracy_score(y_test, test_preds)
            macro_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
            ll = log_loss(y_test, test_probs, labels=[-1, 0, 1])
            y_test_oh = pd.get_dummies(y_test).reindex(columns=[-1, 0, 1], fill_value=0).values
            brier_total = float(np.mean(np.sum((test_probs - y_test_oh) ** 2, axis=1)))

            comparison_rows.append({
                "Protocole": mode_label,
                "Modèle IA": name,
                "Val Log-Loss": val_ll,
                "Test Accuracy": acc,
                "Balanced Acc.": bal_acc,
                "Macro-F1": macro_f1,
                "Test Log-Loss": ll,
                "Brier Score": brier_total,
                "_cal_active": is_cal_ok
            })

            if cal_flag or not use_calibration:
                trained_selected[name] = clf
                test_probas_selected[name] = test_probs

    df_audit = pd.DataFrame(comparison_rows)
    target_proto_rows = df_audit[df_audit["Protocole"] == ("Calibré (Sigmoid)" if use_calibration else "Brut")]
    best_model_name = target_proto_rows.sort_values("Val Log-Loss").iloc[0]["Modèle IA"]

    # Walk-Forward Purgé + Suivi temporel de performance (Concept Drift)
    wf_splits = purged_walk_forward_splits(n, horizon=horizon, n_splits=4)
    wf_rows = []
    concept_rows = []
    for fold_idx, (tr_i, te_i) in enumerate(wf_splits, start=1):
        if len(np.unique(df_train_able['Target'].iloc[tr_i])) < 2 or len(np.unique(df_train_able['Target'].iloc[te_i])) < 2:
            continue
        fold_tr_raw = df_train_able.iloc[tr_i]
        fold_te_raw = df_train_able.iloc[te_i]
        fold_med = fit_train_imputers(fold_tr_raw, active_cols)
        X_f_tr, _ = transform_with_train_imputers(fold_tr_raw, active_cols, fold_med)
        X_f_te, _ = transform_with_train_imputers(fold_te_raw, active_cols, fold_med)
        y_f_tr = fold_tr_raw['Target']
        y_f_te = fold_te_raw['Target']

        wf_clf = HistGradientBoostingClassifier(random_state=42, max_iter=100, learning_rate=0.05)
        wf_clf.fit(X_f_tr, y_f_tr)
        wf_preds = wf_clf.predict(X_f_te)
        wf_full = align_proba_matrix(wf_clf.predict_proba(X_f_te), wf_clf.classes_)
        validate_probability_matrix(wf_full, f"walk-forward bloc #{fold_idx}")

        wf_acc = accuracy_score(y_f_te, wf_preds)
        wf_bal = balanced_accuracy_score(y_f_te, wf_preds)
        wf_f1 = f1_score(y_f_te, wf_preds, average="macro", zero_division=0)
        wf_ll = log_loss(y_f_te, wf_full, labels=[-1, 0, 1])
        y_f_oh = pd.get_dummies(y_f_te).reindex(columns=[-1, 0, 1], fill_value=0).values
        wf_brier = float(np.mean(np.sum((wf_full - y_f_oh) ** 2, axis=1)))

        max_p = np.max(wf_full, axis=1)
        part_p = np.partition(wf_full, -2, axis=1)
        margin_p = part_p[:, -1] - part_p[:, -2]
        hc_mask = (max_p >= conf_thresh) & (margin_p >= margin_thresh)
        hc_acc = accuracy_score(y_f_te[hc_mask], wf_preds[hc_mask]) if np.any(hc_mask) else np.nan
        hc_cov = float(np.mean(hc_mask)) * 100.0

        period_str = f"{fold_te_raw.index[0].strftime('%Y-%m-%d')} → {fold_te_raw.index[-1].strftime('%Y-%m-%d')}"
        wf_rows.append({
            "Fenêtre Purgée": f"Bloc #{fold_idx} (Purge -{horizon}b)",
            "Période Test": period_str,
            "Obs.": len(te_i),
            "Accuracy": f"{wf_acc*100:.2f}%",
            "Balanced Acc.": f"{wf_bal*100:.2f}%",
            "Log-Loss": f"{wf_ll:.4f}",
            "Couverture HC": f"{hc_cov:.1f}%",
            "Précision HC": f"{hc_acc*100:.2f}%" if not np.isnan(hc_acc) else "N/A"
        })
        concept_rows.append({
            "Bloc": f"Bloc #{fold_idx}",
            "Période": period_str,
            "Log-Loss": round(wf_ll, 4),
            "Balanced Acc.": round(wf_bal * 100, 2),
            "Macro-F1": round(wf_f1, 4),
            "Brier Score": round(wf_brier, 4)
        })

    best_model_obj = trained_selected[best_model_name]
    best_test_probs = test_probas_selected[best_model_name]
    conf_bins_df = compute_confidence_bin_table(y_test, best_test_probs)

    perm_res = permutation_importance(
        best_model_obj, X_test, y_test, n_repeats=5, random_state=42, scoring="neg_log_loss"
    )
    perm_df = pd.DataFrame({
        "Variable": active_cols,
        "Importance_LogLoss": perm_res.importances_mean,
        "Std": perm_res.importances_std,
        "Famille": [VARIABLE_REGISTRY.get(c, {}).get("family", "Autre") for c in active_cols]
    }).sort_values("Importance_LogLoss", ascending=True)

    return {
        "df_audit": df_audit,
        "best_model_name": best_model_name,
        "test_probas_map": test_probas_selected,
        "conf_bins_df": conf_bins_df,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "test_period": f"{raw_test.index[0].strftime('%Y-%m-%d %H:%M')} → {raw_test.index[-1].strftime('%Y-%m-%d %H:%M')}",
        "test_miss_pct": test_miss_pct,
        "wf_df": pd.DataFrame(wf_rows),
        "concept_df": pd.DataFrame(concept_rows),
        "perm_df": perm_df
    }

# --- EXÉCUTION DU PIPELINE ---
if page in ["📊 Terminal d'Analyse Live", "🔐 Audit & Modèles (Sécurisé)"]:
    with st.spinner(f"Synchronisation et contrôle qualité pour {asset_name} ({tf_label})..."):
        raw_price, price_quality = fetch_data(
            ticker,
            tf_config["interval"],
            tf_config["period"],
            tf_config.get("resample"),
            tf_config.get("delta"),
            category_name=category,
            bin_min=tf_config.get("bin_min"),
            native_min=tf_config.get("native_min", 5)
        )
        raw_macro, macro_meta = fetch_macro_data()

    min_required_bars = max(25 if tf_config["ma_slow"] <= 10 else 70, horizon + 60)
    if raw_price.empty or len(raw_price) < min_required_bars:
        st.error(f"⚠️ Historique insuffisant ({len(raw_price)} bougies sur {min_required_bars} requises) pour {asset_name} sur {tf_label}.")
        st.stop()

    vol_ok = bool(price_quality["volume_info"]["available"])
    data_train_able, data_full_live, active_thresh = build_features(
        raw_price,
        raw_macro,
        horizon,
        tf_config["thresh"],
        tf_config["ma_fast"],
        tf_config["ma_slow"],
        use_atr=use_atr_dynamic,
        k_atr=atr_k,
        volume_available=vol_ok
    )

    if len(data_train_able) < 80:
        st.warning(f"⚠️ Horizon de +{horizon} bougies trop grand pour l'historique exploitable ({len(data_train_able)} lignes).")
        st.stop()

    macro_active = not (macro_meta["is_simulated"] and exclude_sim_macro)
    active_feature_cols = (
        list(BASE_TECH_COLS)
        + (['OBV'] if vol_ok else [])
        + (list(MACRO_FEATURE_COLS) if macro_active else [])
    )

    # Imputation apprise uniquement sur la fenêtre d'apprentissage disponible
    live_train_medians = fit_train_imputers(data_train_able, active_feature_cols)
    X_train_live, train_miss_pct = transform_with_train_imputers(data_train_able, active_feature_cols, live_train_medians)
    y_train_live = data_train_able['Target']
    data_sig = f"{ticker}_{tf_label}_{horizon}_{use_atr_dynamic}_{atr_k}_{macro_active}_{vol_ok}_{len(X_train_live)}_{data_full_live.index[-1]}"

# ==============================================================================
# PAGE 1 : TERMINAL D'ANALYSE LIVE
# ==============================================================================
if page == "📊 Terminal d'Analyse Live":
    primary_model, calibration_applied = train_primary_live_engine(
        X_train_live, y_train_live, horizon, use_calibrated_probs, data_sig
    )

    current_candle = data_full_live.iloc[[-1]]
    current_time = current_candle.index[-1]
    current_price = float(current_candle['Close'].iloc[-1])
    now_local_time = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    candle_state = price_quality["candle_state"]
    lag_minutes = price_quality["lag_minutes"]
    target_future_time = current_time + (tf_config["delta"] * horizon)

    latest_X, latest_miss_pct = transform_with_train_imputers(current_candle, active_feature_cols, live_train_medians)
    latest_probs_aligned = align_proba_matrix(primary_model.predict_proba(latest_X), primary_model.classes_)[0]
    validate_probability_matrix(latest_probs_aligned.reshape(1, 3), "prédiction live")

    prob_bear_raw = float(latest_probs_aligned[0])
    prob_neut_raw = float(latest_probs_aligned[1])
    prob_bull_raw = float(latest_probs_aligned[2])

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

    candle_is_reliable = (candle_state == "BOUGIE CLÔTURÉE")
    if block_unclosed_candle and not candle_is_reliable:
        high_confidence = False
        verdict_signal = f"ABSTENTION OBLIGATOIRE ({candle_state}) — Observation provisoire ou périmée non validée"
        verdict_color = "#f59e0b"
    else:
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

    target_rule_txt = f"ATR × {atr_k:.2f} × √{horizon}" if use_atr_dynamic else f"Seuil fixe × √{horizon}"
    hist_start_str = data_train_able.index[0].strftime("%Y-%m-%d %H:%M")
    hist_end_str = data_train_able.index[-1].strftime("%Y-%m-%d %H:%M")

    st.markdown(f"# 📈 {asset_name} <span style='font-size:1rem; color:#38bdf8;'>({price_quality['source']} • {tf_label})</span>", unsafe_allow_html=True)
    st.caption(
        f"Heure locale : **{now_local_time.strftime('%Y-%m-%d %H:%M')}** &bull; "
        f"Dernière bougie : **{current_time.strftime('%Y-%m-%d %H:%M')}** [**{candle_state}** • Écart : **{lag_minutes} min**] &bull; "
        f"Prix : **{current_price:.4f}** ➔ Horizon indicatif : **{target_future_time.strftime('%Y-%m-%d %H:%M')}** (+{horizon} bougies)"
    )
    st.caption(
        f"**Cible conditionnelle** : Haussier (+1) si rendement +{horizon}b > **+{active_thresh*100:.2f}%** | "
        f"Baissier (-1) < **-{active_thresh*100:.2f}%** | Neutre (0) sinon (*Règle : {target_rule_txt}*) • "
        f"**Fenêtre d'apprentissage** : `{hist_start_str}` → `{hist_end_str}` (**{len(X_train_live):,}** obs.)"
    )

    if candle_state == "BOUGIE EN FORMATION":
        st.info("⏳ **Bougie en formation** : l'observation courante est provisoire avant sa clôture.")
    elif candle_state == "DONNÉES PÉRIMÉES":
        st.warning("🛑 **Données périmées** : la dernière bougie disponible est trop ancienne par rapport à l'heure actuelle.")

    if macro_meta["is_simulated"]:
        if macro_active:
            st.warning(f"⚠️ **{macro_meta['status']}** : {macro_meta['message']}")
        else:
            st.info(f"🛡️ **Macro exclue** : {macro_meta['message']} Modèle entraîné sur {len(active_feature_cols)} variables techniques.")

    st.markdown(f"""
    <div class="verdict-box" style="border-left-color: {verdict_color};">
        <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; font-weight: 700;">
            Synthèse Probabiliste Conditionnelle &amp; Gouvernance de Clôture (Seuil {conf_threshold*100:.0f}% • Marge {margin_threshold*100:.0f}%)
        </div>
        <div style="font-size: 1.12rem; font-weight: 800; color: {verdict_color}; margin-top: 4px;">
            {verdict_signal}
        </div>
        <div style="font-size: 0.8rem; color: #64748b; margin-top: 4px;">
            État Bougie : <b>{candle_state}</b> &bull; Régime Vol : <b>{vol_regime_now:.2f}x</b> &bull;
            Barrière : <b>±{active_thresh*100:.2f}%</b> &bull; Volume : <b>{price_quality['volume_info']['nature']}</b> &bull;
            Calibration : <b>{'Active (Sigmoid)' if calibration_applied else 'Brute'}</b> &bull;
            Manquants Train/Live : <b>{train_miss_pct:.2f}% / {latest_miss_pct:.2f}%</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🎯 Matrice de Probabilités Conditionnelles à la Barrière (Horizon +' + str(horizon) + ' bougie(s))</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Haussier (+1)</div>
            <div class="card-value-bull">{p_bull:.1f}%</div>
            <div class="card-sub">Clôture +{horizon}b > {current_price * (1 + active_thresh):.4f} (+{active_thresh*100:.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Neutre (0)</div>
            <div class="card-value-neut">{p_neut:.1f}%</div>
            <div class="card-sub">Zone ±{active_thresh*100:.2f}% autour de {current_price:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Scénario Baissier (-1)</div>
            <div class="card-value-bear">{p_bear:.1f}%</div>
            <div class="card-sub">Clôture +{horizon}b < {current_price * (1 - active_thresh):.4f} (-{active_thresh*100:.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        cpi_now = float(current_candle['CPI_YoY'].iloc[-1]) if ('CPI_YoY' in current_candle and pd.notna(current_candle['CPI_YoY'].iloc[-1])) else np.nan
        pce_now = float(current_candle['Core_PCE'].iloc[-1]) if ('Core_PCE' in current_candle and pd.notna(current_candle['Core_PCE'].iloc[-1])) else np.nan
        cpi_str = f"{cpi_now:.1f}%" if pd.notna(cpi_now) else "N/A"
        pce_str = f"{pce_now:.1f}%" if pd.notna(pce_now) else "N/A"
        macro_badge = "FRED PIT" if not macro_meta["is_simulated"] else "INDISPONIBLE"
        st.markdown(f"""
        <div class="pro-card">
            <div class="card-title">Macro Inflation ({macro_badge})</div>
            <div class="card-value-info" style="font-size:1.6rem;">{cpi_str} <span style="font-size:1rem; color:#94a3b8;">| {pce_str}</span></div>
            <div class="card-sub">CPI YoY Natif | Core PCE Natif</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🕯️ Structure Technique & Enveloppe Illustrative des Scénarios</div>', unsafe_allow_html=True)
    st.caption("Illustration géométrique des barrières conditionnelles (±seuil) et de l'asymétrie probabiliste ; il ne s'agit pas d'une trajectoire prédite par régression.")

    plot_df = data_full_live.iloc[-150:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(
        x=plot_df.index, open=plot_df['Open'], high=plot_df['High'], low=plot_df['Low'], close=plot_df['Close'],
        name="Prix Historique", increasing_line_color='#10b981', decreasing_line_color='#ef4444'
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MA_Fast'], name=f"MA {tf_config['ma_fast']}", line=dict(color='#38bdf8', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Upper'], name="BB Sup", line=dict(color='rgba(148, 163, 184, 0.4)', width=1, dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Lower'], name="BB Inf", line=dict(color='rgba(148, 163, 184, 0.4)', width=1, dash='dot'), fill='tonexty', fillcolor='rgba(56, 189, 248, 0.05)'), row=1, col=1)

    future_dates = [current_time + (tf_config["delta"] * i) for i in range(0, horizon + 1)]
    bull_path = [current_price * (1 + active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]
    bear_path = [current_price * (1 - active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]
    prob_asymmetry = (p_bull - p_bear) / 100.0
    asymmetry_path = [current_price * (1 + prob_asymmetry * active_thresh * np.sqrt(i / horizon)) for i in range(0, horizon + 1)]

    fig.add_trace(go.Scatter(x=future_dates, y=bull_path, name=f"Borne Haussière ({p_bull:.1f}%)", line=dict(color='#10b981', width=2, dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=future_dates, y=bear_path, name=f"Borne Baissière ({p_bear:.1f}%)", line=dict(color='#ef4444', width=2, dash='dash'), fill='tonexty', fillcolor='rgba(56, 189, 248, 0.08)'), row=1, col=1)
    fig.add_trace(go.Scatter(x=future_dates, y=asymmetry_path, name="Barycentre Probabiliste", line=dict(color='#f59e0b', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['RSI'], name="RSI", line=dict(color='#a855f7', width=1.8)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239, 68, 68, 0.5)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(16, 185, 129, 0.5)", row=2, col=1)

    fig.update_layout(
        height=600, template="plotly_dark", paper_bgcolor="#0b0f19", plot_bgcolor="#111827",
        xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("🛡️ Data Quality Monitor — États de Clôture, Calendrier H2/H4, Volume & Point-in-Time FRED", expanded=False):
        dq1, dq2, dq3, dq4 = st.columns(4)
        with dq1:
            st.metric("Flux Prix", price_quality["status"], f"{price_quality['clean_rows']} / {price_quality['raw_rows']} lignes")
        with dq2:
            st.metric("État Dernière Bougie", candle_state, price_quality["last_timestamp"])
        with dq3:
            st.metric("Doublons Supprimés", str(price_quality["duplicates_removed"]), f"Manquants OHLC : {price_quality['missing_values']}")
        with dq4:
            rs_info = price_quality["resample_audit"]
            rs_txt = f"{rs_info['rule']} (-{rs_info['incomplete_bins_removed']} bins)" if rs_info["applied"] else "Natif"
            st.metric("Calendrier / Volume", rs_txt, price_quality["volume_info"]["nature"])

        if rs_info.get("applied"):
            st.caption(
                f"**Contrôle calendrier rééchantillonnage ({rs_info['rule']})** : "
                f"max `{rs_info['max_native_per_bin']}` bougies natives/bin, minimum requis `{rs_info['min_required_native']}`, "
                f"`{rs_info['incomplete_bins_removed']}` bin(s) incomplet(s) ou ouvert(s) exclu(s)."
            )
        st.caption(f"**Volume** : {price_quality['volume_info']['note']} | **Macro** : {macro_meta['message']}")
        if macro_meta["last_real_dates"]:
            dates_df = pd.DataFrame([
                {
                    "Indicateur FRED": k,
                    "Dernière Observation Réelle": v,
                    "Délai Disponibilité (j)": MACRO_AVAILABILITY_LAG_DAYS.get(k, "N/A")
                }
                for k, v in macro_meta["last_real_dates"].items()
            ])
            st.dataframe(dates_df, use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 2 : MULTI-ASSET RESEARCH
# ==============================================================================
elif page == "🌐 Multi-Asset Research":
    st.markdown("# 🌐 Multi-Asset Research Dashboard")
    st.markdown("<p style='color: #94a3b8;'>Comparaison statistique des actifs en données journalières (D1) : état de clôture, historique, ATR et volatilité annualisée (sans garantie de performance).</p>", unsafe_allow_html=True)

    selected_cat = st.selectbox("Sélectionner une classe d'actifs", list(ASSETS.keys()))
    if st.button("🚀 Lancer le diagnostic comparatif Multi-Actifs"):
        rows_ma = []
        with st.spinner(f"Analyse de {selected_cat}..."):
            for name_a, sym_a in ASSETS[selected_cat].items():
                df_a, q_a = fetch_data(sym_a, "1d", "5y", None, pd.Timedelta(days=1), category_name=selected_cat, native_min=1440)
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
                        "État": q_a["candle_state"],
                        "Bougies D1": len(df_a),
                        "Dernière Date": q_a["last_timestamp"][:10],
                        "Dernier Prix": round(float(df_a['Close'].iloc[-1]), 4),
                        "ATR 14j (%)": round(atr_pct, 2),
                        "Volatilité Ann. (%)": round(ann_vol, 2),
                        "CAGR 5 ans (%)": round(ann_ret, 2)
                    })
                else:
                    rows_ma.append({
                        "Instrument": name_a, "Ticker": sym_a, "État": "DATA_UNAVAILABLE",
                        "Bougies D1": 0, "Dernière Date": "N/A", "Dernier Prix": np.nan,
                        "ATR 14j (%)": np.nan, "Volatilité Ann. (%)": np.nan, "CAGR 5 ans (%)": np.nan
                    })
        df_ma = pd.DataFrame(rows_ma)
        st.dataframe(df_ma, use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 3 : AUDIT & MODÈLES (SÉCURISÉE)
# ==============================================================================
elif page == "🔐 Audit & Modèles (Sécurisé)":
    st.markdown("# 🔐 Laboratoire Quantitatif — Validation Purgée, Confiance & Concept Drift")

    secret_configured = get_audit_secret()
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        if not secret_configured:
            st.warning(
                "🔐 **Secret d'audit non configuré** : définissez `BK16_AUDIT_PASSWORD` dans "
                "`st.secrets` ou dans les variables d'environnement du système avant d'activer l'accès."
            )
            st.stop()

        st.markdown("""
        <div class="pro-card" style="max-width: 520px; margin: 40px auto; text-align: left;">
            <h3 style="color: #38bdf8; margin-top: 0;">Accès Restreint — Centre de Validation Scientifique</h3>
            <p style="color: #94a3b8; font-size: 0.9rem;">
                Authentification requise pour lancer l'audit comparatif, les tranches de confiance, le suivi temporel de performance (Concept Drift) et le PSI/KS.
            </p>
        </div>
        """, unsafe_allow_html=True)

        _, col_auth, _ = st.columns([1, 1.5, 1])
        with col_auth:
            pwd_input = st.text_input("Clé d'accès Recherche", type="password", placeholder="Entrez le secret d'audit...")
            if st.button("Déverrouiller le Centre d'Audit", use_container_width=True):
                if pwd_input == secret_configured:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("❌ Clé d'authentification invalide.")
        st.stop()

    col_top1, col_top2 = st.columns([5, 1])
    with col_top1:
        st.success(f"✅ Session authentifiée • Imputation apprise sur Train uniquement • Purge -{horizon} bougies entre segments")
    with col_top2:
        if st.button("🔒 Verrouiller"):
            st.session_state["authenticated"] = False
            st.rerun()

    try:
        with st.spinner("Exécution de l'audit scientifique avec contrôles de validité des splits et probabilités..."):
            audit_pack = run_full_scientific_audit(
                data_train_able, active_feature_cols, horizon, use_calibrated_probs, conf_threshold, margin_threshold, data_sig
            )
    except ValueError as val_err:
        st.error(f"🛑 **Contrôle pré-audit bloquant** : {val_err}")
        st.stop()

    df_audit = audit_pack["df_audit"]
    best_model_name = audit_pack["best_model_name"]
    X_train, y_train = audit_pack["X_train"], audit_pack["y_train"]
    X_val, y_val = audit_pack["X_val"], audit_pack["y_val"]
    X_test, y_test = audit_pack["X_test"], audit_pack["y_test"]

    st.caption(
        f"**Périmètre Test Purgé** : `{audit_pack['test_period']}` • "
        f"**Observations Test** : **{len(X_test):,}** (Train: `{len(X_train):,}`, Val: `{len(X_val):,}`) • "
        f"**Taux de manquants imputés sur Test** : `{audit_pack['test_miss_pct']:.2f}%` • "
        f"**Cible** : classification conditionnelle à la barrière `±{active_thresh*100:.2f}%` à `+{horizon}` bougies."
    )

    # 1. Comparatif équitable
    st.markdown('<div class="section-header">⚖️ 1. Comparatif Équitable (Modèles Bruts vs Modèles Calibrés)</div>', unsafe_allow_html=True)
    df_disp = df_audit.drop(columns=["_cal_active"]).copy()
    for col_pct in ["Test Accuracy", "Balanced Acc."]:
        df_disp[col_pct] = (df_disp[col_pct] * 100).map("{:.2f}%".format)
    for col_fl in ["Val Log-Loss", "Macro-F1", "Test Log-Loss", "Brier Score"]:
        df_disp[col_fl] = df_disp[col_fl].map("{:.4f}".format)
    st.dataframe(df_disp, use_container_width=True, hide_index=True)

    # 2. Validation de la confiance par tranches
    st.markdown(f'<div class="section-header">🎯 2. Validation de la Confiance par Tranches — {best_model_name} (Test Purgé)</div>', unsafe_allow_html=True)
    st.dataframe(audit_pack["conf_bins_df"], use_container_width=True, hide_index=True)

    # 3. Walk-Forward Purgé
    st.markdown('<div class="section-header">🔄 3. Validation Walk-Forward Temporelle Purgée</div>', unsafe_allow_html=True)
    if not audit_pack["wf_df"].empty:
        st.dataframe(audit_pack["wf_df"], use_container_width=True, hide_index=True)

    # 4. Calibration & ROC
    st.markdown('<div class="section-header">📈 4. Fiabilité des Probabilités & Courbes ROC</div>', unsafe_allow_html=True)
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
                fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name=class_labels[i], line=dict(color=class_colors[i], width=2.5)))
        fig_cal.update_layout(title="Courbes de Fiabilité (Calibration)", xaxis_title="Probabilité Prédite", yaxis_title="Fréquence Observée", template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", height=380)
        st.plotly_chart(fig_cal, use_container_width=True)

    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_shape(type='line', line=dict(dash='dash', color='gray', width=1.5), x0=0, x1=1, y0=0, y1=1)
        for i in range(3):
            if len(np.unique(y_test_bin[:, i])) == 2:
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score_best[:, i])
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{class_labels[i]} (AUC={auc(fpr, tpr):.2f})", line=dict(color=class_colors[i], width=2.5)))
        fig_roc.update_layout(title="Courbes ROC (Test Purgé)", xaxis_title="FPR", yaxis_title="TPR", template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", height=380)
        st.plotly_chart(fig_roc, use_container_width=True)

    # 5. Importance par permutation
    st.markdown('<div class="section-header">🧠 5. Explainable AI — Impact sur la Log-Loss par Permutation</div>', unsafe_allow_html=True)
    perm_df = audit_pack["perm_df"]
    fig_imp = go.Figure(go.Bar(
        x=perm_df["Importance_LogLoss"], y=perm_df["Variable"], orientation='h',
        marker_color=['#10b981' if "03" in fam else ('#f59e0b' if "04" in fam else '#38bdf8') for fam in perm_df["Famille"]],
        text=perm_df["Famille"], textposition='auto'
    ))
    fig_imp.update_layout(title="Contribution à la Log-Loss (Test Purgé)", template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", height=460)
    st.plotly_chart(fig_imp, use_container_width=True)

    # 6. Concept Drift (stabilité temporelle des performances) + Data Drift (|Z|, PSI, KS)
    st.markdown('<div class="section-header">⏳ 6A. Concept / Performance Drift — Stabilité des Métriques dans le Temps</div>', unsafe_allow_html=True)
    if not audit_pack["concept_df"].empty:
        st.dataframe(audit_pack["concept_df"], use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header">📡 6B. Data Drift — Décalage |Z|, PSI & Test KS (Train vs Test)</div>', unsafe_allow_html=True)
    drift_rows = []
    for col in active_feature_cols:
        tr_vals = X_train[col].to_numpy(dtype=float)
        te_vals = X_test[col].to_numpy(dtype=float)
        tr_mean, tr_std = float(np.mean(tr_vals)), float(np.std(tr_vals)) + 1e-9
        te_mean = float(np.mean(te_vals))
        z_shift = abs(te_mean - tr_mean) / tr_std
        psi_val = compute_psi(tr_vals, te_vals, bins=10)
        ks_stat, _ = ks_2samp(tr_vals, te_vals)

        if psi_val >= 0.25 or z_shift >= 2.0:
            diag = "RUPTURE DE RÉGIME"
        elif psi_val >= 0.10 or z_shift >= 1.0:
            diag = "DÉRIVE MODÉRÉE"
        else:
            diag = "STABLE"

        drift_rows.append({
            "Variable": col,
            "Famille": VARIABLE_REGISTRY.get(col, {}).get("family", "Autre"),
            "Moy. Train": round(tr_mean, 4),
            "Moy. Test": round(te_mean, 4),
            "|Z|": round(z_shift, 2),
            "PSI": round(psi_val, 4),
            "KS Stat": round(float(ks_stat), 4),
            "Diagnostic": diag
        })
    st.dataframe(pd.DataFrame(drift_rows).sort_values("PSI", ascending=False), use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 4 : À PROPOS & RÉFÉRENTIEL
# ==============================================================================
elif page == "📖 À propos":
    st.markdown("# 📖 À propos de BK16 Market Intelligence Lab (Quant V4.1)")
    st.markdown("<p style='color: #94a3b8;'>Architecture de recherche probabiliste sous contraintes de causalité temporelle, de calibration et de mesure d'incertitude.</p>", unsafe_allow_html=True)

    reg_rows = [
        {"Variable": k, "Famille": v["family"], "Fréquence": v["freq"], "Source": v["source"], "Définition": v["desc"]}
        for k, v in VARIABLE_REGISTRY.items()
    ]
    st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

st.markdown('<div class="footer-bk16">⚡ Engineered by <b>BK16 QUANT LAB</b> • Quant V4.1</div>', unsafe_allow_html=True)
