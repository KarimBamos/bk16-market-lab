"""
BK16 MARKET INTELLIGENCE LAB — Quant V4.2 « Scientific Integrity »
Auteur : ALTBK16 / BAMOGO KARIM

Nouveautés V4.2 (par rapport à V4.1) :
  1. Cibles horodatées (Target_End) + purge calculée sur les INTERVALLES RÉELS des cibles.
  2. Calibration avec règle de décision explicite (retour au modèle brut si pas d'amélioration
     de la Log-Loss ET du Brier sur une période indépendante).
  3. Calendrier de séance appris par actif pour H2/H4 (fermeture normale ≠ donnée manquante).
  4. Macro point-in-time corrigée (disponibilité = fin de période de référence + délai).
  5. Suivi de dérive avec effectifs, intervalles d'incertitude (bootstrap par blocs) et garde-fous.
  6. Cinq centres : Data Quality, Calibration Lab, Explainability, Monitoring, Research Comparison.
  7. Sécurité de session renforcée, journalisation, reproductibilité (empreinte des données, versions).
  8. Auto-tests intégrés :  python bk16_market_lab.py --selftest

Ce laboratoire est un outil de recherche statistique : aucune probabilité, même bien calibrée,
ne constitue une garantie de résultat sur les marchés.
"""
import os
import io
import sys
import json
import hmac
import time
import base64
import hashlib
import logging
import platform
import datetime
import warnings
from logging.handlers import RotatingFileHandler

import numpy as np
import pandas as pd
import requests
import sklearn
import streamlit as st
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
    accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_curve, auc,
)

warnings.filterwarnings("ignore", category=FutureWarning)

APP_VERSION = "V4.2"
CODE_VERSION = "4.2.0"
LOCAL_TZ = "Africa/Ouagadougou"          # UTC+0 sans changement d'heure
DEMO_MODE = os.environ.get("BK16_DEMO", "").strip() == "1"   # données synthétiques (tests hors-ligne)
CLASSES = np.array([-1, 0, 1])
CLASS_LABELS = {-1: "Baissier (-1)", 0: "Neutre (0)", 1: "Haussier (+1)"}
CLASS_COLORS = {-1: "#ef4444", 0: "#f59e0b", 1: "#10b981"}

# ------------------------------------------------------------------------------------------
# JOURNALISATION (console + fichier tournant si le dossier est inscriptible)
# ------------------------------------------------------------------------------------------
def _get_logger() -> logging.Logger:
    lg = logging.getLogger("bk16")
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    try:
        os.makedirs("logs", exist_ok=True)
        fh = RotatingFileHandler("logs/bk16_lab.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        lg.addHandler(fh)
    except Exception:
        pass
    return lg


LOG = _get_logger()

# ------------------------------------------------------------------------------------------
# MACRO : spécification point-in-time par série FRED
#   freq "D" : disponible à observation + lag_days
#   freq "M" : la valeur datée du 1er du mois couvre TOUT le mois ; elle n'est connue qu'après la
#              fin de la période de référence (fin de mois) + lag_days de publication.
#   Les délais restent des approximations (pas de vintages ALFRED) — documenté dans l'application.
# ------------------------------------------------------------------------------------------
MACRO_SPEC = {
    "DGS10":    {"freq": "D", "lag_days": 1,  "label": "Rendement Trésor US 10 ans"},
    "VIXCLS":   {"freq": "D", "lag_days": 1,  "label": "VIX (volatilité implicite S&P 500)"},
    "FEDFUNDS": {"freq": "M", "lag_days": 2,  "label": "Taux des Fed Funds (moyenne mensuelle)"},
    "CPIAUCSL": {"freq": "M", "lag_days": 15, "label": "CPI (inflation consommateurs)"},
    "PPIACO":   {"freq": "M", "lag_days": 15, "label": "PPI (prix producteurs)"},
    "PCEPILFE": {"freq": "M", "lag_days": 30, "label": "Core PCE (hors alimentation & énergie)"},
    "PAYEMS":   {"freq": "M", "lag_days": 7,  "label": "Emploi non agricole (NFP)"},
}
MACRO_AVAILABILITY_LAG_DAYS = {k: v["lag_days"] for k, v in MACRO_SPEC.items()}

CONFIDENCE_BINS = [
    (0.40, 0.50, "40% - 50%"),
    (0.50, 0.60, "50% - 60%"),
    (0.60, 0.70, "60% - 70%"),
    (0.70, 0.80, "70% - 80%"),
    (0.80, 1.01, "> 80%"),
]

# Paramètres scientifiques (centralisés pour la reproductibilité)
SCI = {
    "train_frac": 0.65, "val_frac": 0.15, "wf_splits": 4,
    "embargo_bars": 0, "min_class_cal": 12, "min_chk_obs": 60,
    "bootstrap_reps": 200, "min_obs_drift": 100, "min_obs_fold": 40,
    "session_slot_freq": 0.60, "session_min_days": 5,
}
ASSETS = {
    "Forex (Devises)": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/JPY": "USDJPY=X",
        "USD/CHF": "USDCHF=X",
        "AUD/USD": "AUDUSD=X",
        "USD/CAD": "USDCAD=X",
        "EUR/JPY": "EURJPY=X",
        "Or Spot (XAU/USD)": "XAUUSD=X"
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
    "1 An (Annuel Y1)": {"interval": "1mo", "native_min": 43200, "period": "max", "resample": "1YE", "bin_min": 43200, "bins_native": 12, "thresh": 0.0600, "ma_fast": 5, "ma_slow": 10, "delta": pd.Timedelta(days=365)}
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

BASE_TECH_COLS = [
    'Returns', 'Dist_MA_Fast', 'Dist_MA_Slow', 'RSI', 'BB_Width', 'BB_Pos', 'MACD', 'ATR',
    'Ret_Vol_Norm', 'MACD_Vol_Norm', 'Trend_Spread_Norm', 'Vol_Regime'
]
MACRO_FEATURE_COLS = [
    'Fed_Rate', 'Yield_10Y', 'Yield_Spread', 'VIX_Level', 'VIX_Momentum',
    'CPI_YoY', 'PPI_YoY', 'Core_PCE', 'NFP_Change'
]
MACRO_FEATURE_SOURCE = {
    'Fed_Rate': "FRED (FEDFUNDS)", 'Yield_10Y': "FRED (DGS10)", 'Yield_Spread': "FRED (DGS10 − FEDFUNDS)",
    'VIX_Level': "FRED (VIXCLS)", 'VIX_Momentum': "FRED (VIXCLS)", 'CPI_YoY': "FRED (CPIAUCSL)",
    'PPI_YoY': "FRED (PPIACO)", 'Core_PCE': "FRED (PCEPILFE)", 'NFP_Change': "FRED (PAYEMS)",
}
_MACRO_FREQ_TXT = {
    'Fed_Rate': "Mensuelle (fin de mois +2j)", 'Yield_10Y': "Quotidienne (+1j)",
    'Yield_Spread': "Quotidienne / mensuelle", 'VIX_Level': "Quotidienne (+1j)",
    'VIX_Momentum': "Quotidienne native (5j)", 'CPI_YoY': "Mensuelle (fin de mois +15j)",
    'PPI_YoY': "Mensuelle (fin de mois +15j)", 'Core_PCE': "Mensuelle (fin de mois +30j)",
    'NFP_Change': "Mensuelle (fin de mois +7j)",
}
for _k, _v in MACRO_FEATURE_SOURCE.items():
    if _k in VARIABLE_REGISTRY:
        VARIABLE_REGISTRY[_k]["source"] = _v
        VARIABLE_REGISTRY[_k]["freq"] = _MACRO_FREQ_TXT[_k]
VARIABLE_REGISTRY["Core_PCE"]["desc"] = "Inflation annuelle Core PCE (PCEPILFE) calculée en fréquence native, disponibilité décalée."


# ==========================================================================================
# 0. REPRODUCTIBILITÉ
# ==========================================================================================
def data_fingerprint(df: pd.DataFrame) -> str:
    """Empreinte SHA-256 stable d'un DataFrame de prix (valeurs OHLC + index)."""
    if df is None or len(df) == 0:
        return "EMPTY"
    h = hashlib.sha256()
    cols = [c for c in ("Open", "High", "Low", "Close") if c in df.columns]
    h.update(np.ascontiguousarray(df[cols].to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(df.index.values.astype("datetime64[ns]")).tobytes())
    return h.hexdigest()[:16]


def environment_versions() -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "streamlit": st.__version__, "code": CODE_VERSION,
    }


# ==========================================================================================
# 1. DONNÉES SYNTHÉTIQUES (mode démo / tests hors-ligne UNIQUEMENT — jamais mélangées au réel)
# ==========================================================================================
def make_synthetic_prices(interval: str, seed: int = 7, n_days: int = 700, holes: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if interval in ("1d", "1wk", "1mo"):
        freq = {"1d": "B", "1wk": "W-MON", "1mo": "MS"}[interval]
        n = {"1d": 1800, "1wk": 800, "1mo": 360}[interval]
        idx = pd.date_range("2005-01-03", periods=n, freq=freq)
    else:
        step = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}.get(interval, 60)
        days = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=1), periods=n_days)
        parts = [pd.date_range(d, d + pd.Timedelta(hours=23, minutes=59), freq=f"{step}min") for d in days]
        idx = parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]
        if holes:   # quelques trous réels + une journée de séance partielle
            drop = rng.choice(len(idx), size=max(3, len(idx) // 900), replace=False)
            idx = idx.delete(drop)
    n = len(idx)
    vol = 0.0025 if interval in ("1h", "5m", "15m", "30m") else 0.011
    regime = np.sign(np.sin(np.linspace(0, 14, n))) * vol * 0.06
    ret = rng.normal(0, vol, n) + regime
    close = 100 * np.exp(np.cumsum(ret))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close,
                         "Volume": rng.integers(1_000, 50_000, n).astype(float)}, index=idx)


# ==========================================================================================
# 2. COLLECTE, CALENDRIER DES BOUGIES & QUALITÉ
# ==========================================================================================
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


def _classify_candle_state(last_ts, now_local, delta_td, symbol, category_name=""):
    if delta_td is None:
        delta_td = pd.Timedelta(hours=24)
    age_minutes = int(max(0.0, (now_local - last_ts).total_seconds()) // 60)
    is_24_7 = symbol.endswith("-USD")
    is_weekend = now_local.weekday() >= 5 and not is_24_7
    # Week-end (hors crypto) : la dernière bougie peut dater de vendredi sans que ce soit une anomalie.
    stale_limit = pd.Timedelta(hours=72) if is_weekend else max(delta_td * 4, pd.Timedelta(hours=6))
    if (now_local - last_ts) > stale_limit:
        return "DONNÉES PÉRIMÉES", age_minutes
    if (now_local - last_ts) < delta_td:
        return "BOUGIE EN FORMATION", age_minutes
    return "BOUGIE CLÔTURÉE", age_minutes


def _evaluate_volume_quality(df: pd.DataFrame, category_name: str) -> dict:
    if "Volume" not in df.columns:
        return {"available": False, "nature": "ABSENT", "note": "Colonne Volume absente du flux."}
    vol_s = df["Volume"]
    non_null = float(vol_s.notna().mean()) if len(vol_s) else 0.0
    positive = float((vol_s.fillna(0) > 0).mean()) if len(vol_s) else 0.0
    if non_null < 0.5 or positive < 0.2:
        return {"available": False, "nature": "INSUFFISANT / NUL",
                "note": "Volume non exploitable sur cet instrument ; OBV désactivé sans volume fictif."}
    nature = "VOLUME DE TICKS (FX/CFD)" if category_name == "Forex (Devises)" else "VOLUME MARCHÉ / TICKS"
    return {"available": True, "nature": nature, "note": "Série de volume réelle exploitée."}


def build_session_template(df_native: pd.DataFrame, freq_thr: float = None, min_days: int = None) -> dict:
    """
    Apprend le calendrier de séance RÉEL de l'actif à partir de l'historique natif :
    pour chaque jour de cotation, la signature = (créneau de la 1re bougie, jour de semaine).
    Pour chaque signature fréquente, les créneaux présents dans >= freq_thr des jours sont 'attendus'.
    Cela gère week-ends, séances partielles d'indices, et décalages d'heure d'été (signatures distinctes).
    Les jours à signature rare (< min_days occurrences) sont 'atypiques' (férié, clôture anticipée, trou).
    """
    freq_thr = SCI["session_slot_freq"] if freq_thr is None else freq_thr
    min_days = SCI["session_min_days"] if min_days is None else min_days
    idx = df_native.index
    day = idx.normalize()
    slot = (idx.hour * 60 + idx.minute).astype(int)
    d = pd.DataFrame({"day": day, "slot": slot})
    per_day = d.groupby("day")["slot"].agg(lambda s: tuple(sorted(set(s))))
    first = per_day.map(lambda t: t[0])
    keys = pd.Series(list(zip(first.values, per_day.index.weekday)), index=per_day.index)
    counts = keys.value_counts()
    template, typical_keys = {}, set()
    for key, cnt in counts.items():
        if cnt < min_days:
            continue
        days_k = keys.index[keys == key]
        slot_count: dict = {}
        for dd in days_k:
            for s_ in per_day.loc[dd]:
                slot_count[s_] = slot_count.get(s_, 0) + 1
        template[key] = sorted(s_ for s_, c in slot_count.items() if c / cnt >= freq_thr)
        typical_keys.add(key)
    day_info = {dd: (k, k in typical_keys) for dd, k in keys.items()}
    return {"template": template, "day_info": day_info, "n_days": int(len(per_day)),
            "n_typical_days": int(sum(1 for v in day_info.values() if v[1])), "n_signatures": len(template)}


def _filter_complete_resampled_bins(df_native: pd.DataFrame, rule: str, bin_min: int, native_min: int,
                                    is_24_7: bool = False, bins_native: int = None):
    """
    Rééchantillonnage H2/H4/Y1 avec contrôle de complétude fondé sur un CALENDRIER appris :
      - un bin est valide si TOUTES les bougies natives normalement présentes dans ce créneau le jour considéré
        sont présentes (pas un simple pourcentage) ;
      - un bin vide est classé : week-end / jour sans cotation / fermeture normale intra-journalière / MANQUANT RÉEL ;
      - un jour atypique (férié, clôture anticipée, trou) exclut ses bins (conservateur) ;
      - le dernier bin non achevé est exclu.
    """
    agg = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    if 'Volume' in df_native.columns:
        agg['Volume'] = 'sum'
    res = df_native.resample(rule).agg(agg)
    counts = df_native['Close'].resample(rule).count()
    audit = {"applied": True, "rule": rule, "mode": "", "bins_total": int(len(res)), "bins_kept": 0,
             "closed_weekend": 0, "closed_no_session_day": 0, "closed_intraday": 0,
             "missing_real_empty": 0, "partial_removed": 0, "atypical_day_removed": 0,
             "open_last_removed": 0, "excluded_sample": [], "template_signatures": 0,
             "template_typical_days": 0, "template_days": 0}

    # --- Cas mensuel -> annuel : calendrier = nombre de mois attendus par bin
    if bins_native:
        audit["mode"] = f"Comptage de barres natives ({bins_native} attendues par bin)"
        bad = (counts != bins_native) | res['Close'].isna()
        audit["partial_removed"] = int((bad & ~res['Close'].isna()).sum())
        audit["open_last_removed"] = int(bool(len(res)) and bool(bad.iloc[-1]) and not pd.isna(res['Close'].iloc[-1]))
        clean = res.loc[~bad].dropna(subset=['Open', 'High', 'Low', 'Close'])
        audit["bins_kept"] = int(len(clean))
        return clean, audit

    audit["mode"] = "Calendrier de séance appris (créneaux attendus par jour de cotation)"
    tpl = build_session_template(df_native)
    audit.update(template_signatures=tpl["n_signatures"], template_typical_days=tpl["n_typical_days"],
                 template_days=tpl["n_days"])
    template, day_info = tpl["template"], tpl["day_info"]
    trading_days = set(day_info.keys())
    native_idx = df_native.index
    bin_delta = pd.Timedelta(minutes=bin_min)
    present_by_bin = pd.Series(native_idx, index=native_idx).groupby(pd.Grouper(freq=rule))
    present_sets = {k: set(v.values) for k, v in present_by_bin if len(v)}

    keep = pd.Series(False, index=res.index)
    sample = []
    now_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)

    def _note(kind, ts):
        if len(sample) < 60:
            sample.append({"Début de bin": ts, "Motif": kind})

    for s in res.index:
        e = s + bin_delta
        day = s.normalize()
        present = present_sets.get(s, set())
        info = day_info.get(day)
        if not present:
            if day not in trading_days:
                if (not is_24_7) and s.weekday() >= 5:
                    audit["closed_weekend"] += 1
                elif is_24_7:
                    audit["missing_real_empty"] += 1
                    _note("Manquant réel (jour sans donnée, actif 24/7)", s)
                else:
                    audit["closed_no_session_day"] += 1
            else:
                key, typical = info
                exp = [day + pd.Timedelta(minutes=m) for m in template.get(key, []) if s <= day + pd.Timedelta(minutes=m) < e]
                if typical and exp:
                    audit["missing_real_empty"] += 1
                    _note("Manquant réel (bougies attendues absentes)", s)
                else:
                    audit["closed_intraday"] += 1
            continue
        if s == res.index[-1] and now_local < e:
            audit["open_last_removed"] += 1
            _note("Bin encore ouvert (dernier)", s)
            continue
        key, typical = info if info else (None, False)
        if not typical:
            audit["atypical_day_removed"] += 1
            _note("Jour atypique (férié / clôture anticipée / trou)", s)
            continue
        exp = {day + pd.Timedelta(minutes=m) for m in template[key] if s <= day + pd.Timedelta(minutes=m) < e}
        if exp and exp.issubset(present):
            keep.loc[s] = True
        else:
            audit["partial_removed"] += 1
            _note(f"Partiel ({len(present)}/{len(exp) if exp else '?'} bougies attendues)", s)

    audit["excluded_sample"] = sample
    clean = res.loc[keep].dropna(subset=['Open', 'High', 'Low', 'Close'])
    audit["bins_kept"] = int(len(clean))
    return clean, audit


def detect_gaps(df: pd.DataFrame, delta_td: pd.Timedelta, is_24_7: bool = False) -> dict:
    """Interruptions inattendues : écarts > 3 pas hors week-end (FX/indices) ; toute coupure pour le 24/7."""
    if len(df) < 3 or delta_td >= pd.Timedelta(days=7):
        return {"n_gaps": 0, "largest": "N/A", "table": pd.DataFrame()}
    dts = pd.Series(df.index[1:] - df.index[:-1], index=df.index[1:])
    big = dts[dts > delta_td * 3]
    if not is_24_7 and delta_td < pd.Timedelta(days=1):
        starts = big.index - big.values
        wk = pd.Series([(s_.weekday() >= 4 and (s_ + d_).weekday() in (6, 0)) for s_, d_ in zip(starts, big.values)], index=big.index)
        big = big[~wk]
    tbl = pd.DataFrame({"Fin du trou": big.index, "Durée": big.astype(str).values}).tail(30)
    return {"n_gaps": int(len(big)), "largest": str(big.max()) if len(big) else "N/A", "table": tbl}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_data(symbol, interval, period, resample_rule=None, delta_td=None, category_name="",
               bin_min=None, native_min=5, bins_native=None):
    is_24_7 = symbol.endswith("-USD") or category_name == "Cryptomonnaies"

    def _download_single(sym):
        if DEMO_MODE:
            data = make_synthetic_prices(interval)
            data.index = data.index.tz_localize("UTC")
        else:
            data = yf.download(sym, period=period, interval=interval, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                if sym in data.columns.get_level_values(1):
                    data = data.xs(sym, axis=1, level=1)
                else:
                    data = data.droplevel(1, axis=1)
        data = data.sort_index()
        raw_cnt = len(data)
        dups = int(data.index.duplicated().sum()) if raw_cnt > 0 else 0
        if raw_cnt:
            data = data[~data.index.duplicated(keep='last')].dropna(subset=['Open', 'High', 'Low', 'Close'])
        return _to_local_naive_index(data, LOCAL_TZ), raw_cnt, dups

    try:
        df, raw_rows, dup_count = _download_single(symbol)
    except Exception as err:
        LOG.warning("Téléchargement échoué %s %s : %s", symbol, interval, err)
        df, raw_rows, dup_count = pd.DataFrame(), 0, 0
    now_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    source_used = ("DÉMO SYNTHÉTIQUE" if DEMO_MODE else f"Yahoo Finance ({symbol})")

    if symbol == "XAUUSD=X" and not DEMO_MODE:
        stale = df.empty or ((now_local - df.index[-1]) > pd.Timedelta(minutes=15))
        if stale:
            try:
                df_gc, raw_gc, dup_gc = _download_single("GC=F")
                if not df_gc.empty and (df.empty or df_gc.index[-1] > df.index[-1]):
                    df, raw_rows, dup_count = df_gc, raw_gc, dup_gc
                    source_used = "Yahoo Finance (GC=F — Repli Gold COMEX)"
            except Exception as err:
                LOG.warning("Repli GC=F échoué : %s", err)

    resample_audit = {"applied": False, "rule": None, "bins_total": 0, "bins_kept": 0, "excluded_sample": []}
    if resample_rule and not df.empty:
        eff_bin = bin_min if bin_min is not None else (int(delta_td.total_seconds() // 60) if delta_td is not None else 120)
        df, resample_audit = _filter_complete_resampled_bins(df, resample_rule, eff_bin, native_min, is_24_7, bins_native)

    vol_info = _evaluate_volume_quality(df, category_name)
    candle_state, freshness, lag_minutes = "INDISPONIBLE", "N/A", -1
    if not df.empty:
        last_ts = df.index[-1]
        freshness = str(now_local - last_ts).split('.')[0]
        candle_state, lag_minutes = _classify_candle_state(last_ts, now_local, delta_td, symbol, category_name)
        if DEMO_MODE:
            candle_state = "BOUGIE CLÔTURÉE"

    gaps = detect_gaps(df, delta_td, is_24_7) if (delta_td is not None and not df.empty) else {"n_gaps": 0, "largest": "N/A", "table": pd.DataFrame()}
    quality_report = {
        "status": "DATA_OK" if not df.empty else "DATA_UNAVAILABLE",
        "source": source_used, "raw_rows": raw_rows, "clean_rows": len(df), "duplicates_removed": dup_count,
        "missing_values": int(df[['Open', 'High', 'Low', 'Close']].isna().sum().sum()) if not df.empty else 0,
        "first_timestamp": df.index[0].strftime("%Y-%m-%d %H:%M") if not df.empty else "N/A",
        "last_timestamp": df.index[-1].strftime("%Y-%m-%d %H:%M") if not df.empty else "N/A",
        "freshness_lag": freshness, "lag_minutes": lag_minutes, "candle_state": candle_state,
        "last_candle_closed": (candle_state == "BOUGIE CLÔTURÉE"), "resample_audit": resample_audit,
        "volume_info": vol_info, "gaps": gaps, "fingerprint": data_fingerprint(df), "is_24_7": is_24_7,
    }
    LOG.info("fetch_data %s %s -> %d lignes (%s) fp=%s", symbol, interval, len(df), candle_state, quality_report["fingerprint"])
    return df, quality_report


# ==========================================================================================
# 3. MACRO POINT-IN-TIME
# ==========================================================================================
def _availability_dates(obs_index, freq: str, lag_days: int) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(obs_index)
    base = idx + pd.offsets.MonthEnd(0) if freq == "M" else idx   # fin de période de référence
    return base + pd.Timedelta(days=lag_days)


def _align_point_in_time_series(series: pd.Series, freq: str, lag_days: int, target_index: pd.DatetimeIndex) -> pd.Series:
    """Valeur utilisable à la date t = dernière observation dont la date de DISPONIBILITÉ est <= t (aucun backfill)."""
    s = series.dropna().sort_index()
    if s.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)
    avail = _availability_dates(s.index, freq, lag_days)
    pit = pd.Series(s.to_numpy(dtype=float), index=avail)
    pit = pit[~pit.index.duplicated(keep='last')].sort_index()
    combined = target_index.union(pit.index).sort_values()
    return pit.reindex(combined).ffill().reindex(target_index)


def _infer_freq_code(idx) -> str:
    idx = pd.DatetimeIndex(idx)
    if len(idx) < 4:
        return "?"
    med = float(np.median(np.diff(idx.values).astype("timedelta64[D]").astype(float)))
    return "D" if med <= 4 else ("M" if 25 <= med <= 35 else "?")


def _fred_csv(series_id: str, start: str, timeout: int = 20) -> pd.Series:
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}", timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(df.iloc[:, 0]), name=series_id)
    return s.dropna().sort_index()


def _synthetic_fred(series_id: str) -> pd.Series:
    rng = np.random.default_rng(abs(hash(series_id)) % 2**32)
    spec = MACRO_SPEC[series_id]
    idx = pd.date_range("1990-01-01", pd.Timestamp.now().normalize(), freq="B" if spec["freq"] == "D" else "MS")
    base = {"DGS10": 3.5, "VIXCLS": 18, "FEDFUNDS": 2.5, "CPIAUCSL": 200, "PPIACO": 150, "PCEPILFE": 100, "PAYEMS": 120000}[series_id]
    drift = 0.0 if base < 50 else 0.0015
    walk = base * np.exp(np.cumsum(rng.normal(drift, 0.01 if base >= 50 else 0.0, len(idx)))) if base >= 50 else base + np.cumsum(rng.normal(0, 0.05, len(idx)))
    return pd.Series(walk, index=idx, name=series_id)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_macro_data():
    """
    FRED (CSV public) en fréquence native + disponibilité point-in-time. Chaque série est téléchargée
    séparément : une série indisponible n'invalide pas les autres (statut PARTIAL).
    Aucune valeur fictive n'est injectée hors mode démo. Les révisions historiques (vintages ALFRED) ne sont
    pas reconstruites : limite documentée.
    """
    start = "1990-01-01"
    end = pd.Timestamp.now().normalize()
    raw, errors = {}, {}
    for sid in MACRO_SPEC:
        try:
            raw[sid] = _synthetic_fred(sid) if DEMO_MODE else _fred_csv(sid, start)
        except Exception as err:
            errors[sid] = f"{type(err).__name__}"
            LOG.warning("FRED %s indisponible : %s", sid, err)

    full_idx = pd.date_range(start, end, freq='D')
    cols = {}

    def _al(sid, s):
        return _align_point_in_time_series(s, MACRO_SPEC[sid]["freq"], MACRO_SPEC[sid]["lag_days"], full_idx)

    if "DGS10" in raw:
        cols['Yield_10Y'] = _al("DGS10", raw["DGS10"])
    if "VIXCLS" in raw:
        cols['VIX_Level'] = _al("VIXCLS", raw["VIXCLS"])
        cols['VIX_Momentum'] = _al("VIXCLS", raw["VIXCLS"].pct_change(5, fill_method=None))
    if "FEDFUNDS" in raw:
        cols['Fed_Rate'] = _al("FEDFUNDS", raw["FEDFUNDS"])
    if "CPIAUCSL" in raw:
        cols['CPI_YoY'] = _al("CPIAUCSL", raw["CPIAUCSL"].pct_change(12, fill_method=None) * 100.0)
    if "PPIACO" in raw:
        cols['PPI_YoY'] = _al("PPIACO", raw["PPIACO"].pct_change(12, fill_method=None) * 100.0)
    if "PCEPILFE" in raw:
        cols['Core_PCE'] = _al("PCEPILFE", raw["PCEPILFE"].pct_change(12, fill_method=None) * 100.0)
    if "PAYEMS" in raw:
        cols['NFP_Change'] = _al("PAYEMS", raw["PAYEMS"].diff(1))
    macro_df = pd.DataFrame({c: cols.get(c, pd.Series(np.nan, index=full_idx)) for c in MACRO_FEATURE_COLS}, index=full_idx)
    if 'Yield_10Y' in cols and 'Fed_Rate' in cols:
        macro_df['Yield_Spread'] = macro_df['Yield_10Y'] - macro_df['Fed_Rate']

    usable = [c for c in MACRO_FEATURE_COLS if macro_df[c].notna().any()]
    freq_rows = []
    for sid, spec in MACRO_SPEC.items():
        if sid in raw:
            s = raw[sid]
            inferred = _infer_freq_code(s.index)
            last_obs = s.index[-1]
            freq_rows.append({
                "Série FRED": sid, "Description": spec["label"], "Fréquence déclarée": spec["freq"],
                "Fréquence observée": inferred, "Cohérence": "OK" if inferred == spec["freq"] else "⚠️ À VÉRIFIER",
                "Délai (j)": spec["lag_days"],
                "Règle de disponibilité": "fin de mois de référence + délai" if spec["freq"] == "M" else "date d'observation + délai",
                "Dernière observation": last_obs.strftime("%Y-%m-%d"),
                "Disponible à partir du": _availability_dates([last_obs], spec["freq"], spec["lag_days"])[0].strftime("%Y-%m-%d"),
                "Statut": "OK",
            })
        else:
            freq_rows.append({"Série FRED": sid, "Description": spec["label"], "Fréquence déclarée": spec["freq"],
                              "Fréquence observée": "—", "Cohérence": "—", "Délai (j)": spec["lag_days"],
                              "Règle de disponibilité": "—", "Dernière observation": "—", "Disponible à partir du": "—",
                              "Statut": f"INDISPONIBLE ({errors.get(sid, '?')})"})
    status = "DATA_OK" if len(errors) == 0 else ("PARTIAL" if raw else "DATA_UNAVAILABLE")
    meta = {
        "status": status, "usable_cols": usable, "errors": errors, "freq_table": pd.DataFrame(freq_rows),
        "source": "DÉMO SYNTHÉTIQUE" if DEMO_MODE else "FRED (point-in-time par délais — sans vintages ALFRED)",
        "vintage_reconstructed": False,
        "message": ("Disponibilité = fin de période de référence + délai de publication ; révisions ultérieures non archivées (pas d'ALFRED)."
                    if status != "DATA_UNAVAILABLE" else
                    f"Flux FRED indisponible ({', '.join(sorted(set(errors.values())))}). Aucune valeur macro simulée injectée."),
    }
    return macro_df, meta


# ==========================================================================================
# 4. INGÉNIERIE DES VARIABLES — CIBLES HORODATÉES (Target_End)
# ==========================================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def build_features(df_price, df_macro, macro_cols, target_horizon, base_threshold, ma_fast, ma_slow,
                   use_atr=True, k_atr=1.0, volume_available=False):
    """
    Chaque observation t possède :  features(t) calculées avec des données <= t (causales),
    Target(t) fondée sur le rendement entre t et t+h, et Target_End(t) = HORODATAGE RÉEL de la bougie t+h
    (calculé AVANT toute suppression de lignes). C'est cet intervalle [t ; Target_End] qui sert à la purge.
    """
    macro_cols = list(macro_cols)
    df = df_price.copy()
    if macro_cols:
        df = df.join(df_macro[macro_cols].reindex(df_price.index, method='ffill'))
    for c in MACRO_FEATURE_COLS:
        if c not in df.columns:
            df[c] = np.nan

    df['Returns'] = df['Close'].pct_change()
    df['MA_Fast'] = df['Close'].rolling(ma_fast).mean()
    df['MA_Slow'] = df['Close'].rolling(ma_slow).mean()
    df['Dist_MA_Fast'] = (df['Close'] - df['MA_Fast']) / (df['MA_Fast'] + 1e-9)
    df['Dist_MA_Slow'] = (df['Close'] - df['MA_Slow']) / (df['MA_Slow'] + 1e-9)
    rsi_period = 6 if ma_slow <= 10 else 14
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(rsi_period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
    df['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    std_fast = df['Close'].rolling(ma_fast).std()
    df['BB_Upper'] = df['MA_Fast'] + 2 * std_fast
    df['BB_Lower'] = df['MA_Fast'] - 2 * std_fast
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / (df['MA_Fast'] + 1e-9)
    df['BB_Pos'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'] + 1e-9)
    ema12 = df['Close'].ewm(span=max(4, ma_fast // 2), adjust=False).mean()
    ema26 = df['Close'].ewm(span=ma_fast, adjust=False).mean()
    df['MACD'] = (ema12 - ema26) / (df['Close'] + 1e-9)
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift()).abs(),
                    (df['Low'] - df['Close'].shift()).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean() / (df['Close'] + 1e-9)
    if volume_available and 'Volume' in df.columns:
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume'].fillna(0)).fillna(0).cumsum()
    else:
        df['OBV'] = np.nan
    df['Ret_Vol_Norm'] = df['Returns'] / (df['ATR'] + 1e-9)
    df['MACD_Vol_Norm'] = df['MACD'] / (df['ATR'] + 1e-9)
    df['Trend_Spread_Norm'] = ((df['MA_Fast'] - df['MA_Slow']) / (df['Close'] + 1e-9)) / (df['ATR'] + 1e-9)
    df['Vol_Regime'] = df['ATR'] / (df['ATR'].rolling(ma_slow).mean() + 1e-9)

    if use_atr:
        thr = np.maximum(k_atr * df['ATR'] * np.sqrt(target_horizon), base_threshold * 0.5 * np.sqrt(target_horizon))
    else:
        thr = pd.Series(base_threshold * np.sqrt(target_horizon), index=df.index)
    scaled_threshold = float(thr.iloc[-1])

    future_ret = df['Close'].shift(-target_horizon) / df['Close'] - 1
    tgt = np.select([future_ret > thr, future_ret < -thr], [1, -1], default=0).astype(float)
    tgt[future_ret.isna().to_numpy()] = np.nan
    df['Target'] = tgt
    df['Future_Ret'] = future_ret
    df['Target_End'] = pd.Series(df.index, index=df.index).shift(-target_horizon)   # horodatage réel de t+h

    required = ['MA_Slow', 'RSI', 'BB_Width', 'MACD', 'ATR', 'Vol_Regime', 'Returns']
    df_full_live = df.dropna(subset=required).copy()
    df_train_able = df_full_live[df_full_live['Target'].notna() & df_full_live['Target_End'].notna()].copy()
    df_train_able['Target'] = df_train_able['Target'].astype(int)
    return df_train_able, df_full_live, scaled_threshold


def target_documentation(df_train_able: pd.DataFrame, horizon: int) -> dict:
    """Documente précisément les intervalles de cibles et le chevauchement."""
    if df_train_able.empty:
        return {}
    dist = df_train_able['Target'].value_counts(normalize=True).reindex(CLASSES).fillna(0.0)
    return {
        "n": int(len(df_train_able)),
        "first_feature_time": df_train_able.index[0], "last_feature_time": df_train_able.index[-1],
        "first_target_end": df_train_able['Target_End'].iloc[0], "last_target_end": df_train_able['Target_End'].iloc[-1],
        "horizon": horizon, "overlap_ratio": (horizon - 1) / horizon if horizon > 0 else 0.0,
        "n_effective": max(1, int(len(df_train_able) / max(1, horizon))),
        "class_dist": {int(k): float(v) for k, v in dist.items()},
    }


# ==========================================================================================
# 5. IMPUTATION POST-SPLIT
# ==========================================================================================
def fit_train_imputers(df_train_part, cols):
    medians = {}
    for c in cols:
        med = df_train_part[c].ffill().median() if c in df_train_part.columns else np.nan
        medians[c] = float(med) if pd.notna(med) else 0.0
    return medians


def transform_with_train_imputers(df_part, cols, medians):
    sub = df_part[cols].ffill()
    missing_rate = int(sub.isna().sum().sum()) / max(1, sub.shape[0] * max(1, sub.shape[1])) * 100.0
    for c in cols:
        sub[c] = sub[c].fillna(medians.get(c, 0.0))
    return sub, missing_rate


# ==========================================================================================
# 6. SEGMENTS & VALIDATION PURGÉS SUR INTERVALLES RÉELS
# ==========================================================================================
def make_segments(df: pd.DataFrame, embargo_bars: int = 0, train_frac: float = None, val_frac: float = None) -> dict:
    """
    Train / Validation / Test chronologiques. Une observation d'entraînement est conservée UNIQUEMENT si
    Target_End < début du segment suivant (purge par horodatage, pas par nombre de lignes). Idem pour la validation
    vis-à-vis du test. embargo_bars : marge additionnelle de sécurité.
    """
    train_frac = SCI["train_frac"] if train_frac is None else train_frac
    val_frac = SCI["val_frac"] if val_frac is None else val_frac
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    idx, te = df.index, df['Target_End']
    pos = np.arange(n)
    a_eff, b_eff = min(n - 1, a + embargo_bars), min(n - 1, b + embargo_bars)
    train = pos[(pos < a) & (te.to_numpy() < idx[a_eff].to_datetime64())]
    val = pos[(pos >= a_eff) & (pos < b) & (te.to_numpy() < idx[b_eff].to_datetime64())] if b_eff > a_eff else np.array([], dtype=int)
    test = pos[pos >= b_eff]
    return {"train": train, "val": val, "test": test, "bounds": (a, b)}


def verify_segments(df: pd.DataFrame, seg: dict) -> pd.DataFrame:
    """Vérifie l'absence de recouvrement réel entre cibles d'un segment et observations des segments suivants."""
    rows, order = [], ["train", "val", "test"]
    for i, name in enumerate(order):
        p = seg[name]
        if len(p) == 0:
            rows.append({"Segment": name.upper(), "Obs.": 0, "Début": "—", "Fin": "—", "Fin max des cibles": "—",
                         "Début segment suivant": "—", "Recouvrement": "N/A", "Contrôle": "⚠️ VIDE"})
            continue
        sub = df.iloc[p]
        max_te = sub['Target_End'].max()
        nxt = next((seg[n_] for n_ in order[i + 1:] if len(seg[n_])), None)
        if nxt is None:
            rows.append({"Segment": name.upper(), "Obs.": len(p), "Début": sub.index[0], "Fin": sub.index[-1],
                         "Fin max des cibles": max_te, "Début segment suivant": "—", "Recouvrement": "N/A", "Contrôle": "✅ (dernier segment)"})
            continue
        nxt_start = df.index[nxt[0]]
        ok = bool(max_te < nxt_start)
        rows.append({"Segment": name.upper(), "Obs.": len(p), "Début": sub.index[0], "Fin": sub.index[-1],
                     "Fin max des cibles": max_te, "Début segment suivant": nxt_start,
                     "Recouvrement": "NON" if ok else "OUI", "Contrôle": "✅ PASS" if ok else "❌ FUITE POSSIBLE"})
    out = pd.DataFrame(rows)
    for c in ("Début", "Fin", "Fin max des cibles", "Début segment suivant"):
        out[c] = out[c].map(lambda v: v.strftime("%Y-%m-%d %H:%M") if hasattr(v, "strftime") else v)
    return out


def purged_walk_forward_splits(df: pd.DataFrame, n_splits: int = None, embargo_bars: int = 0):
    n_splits = SCI["wf_splits"] if n_splits is None else n_splits
    n = len(df)
    block = n // (n_splits + 1)
    if block < 25:
        return []
    idx, te, pos, splits = df.index, df['Target_End'].to_numpy(), np.arange(n), []
    for k in range(1, n_splits + 1):
        ts, tend = k * block, min((k + 1) * block, n)
        ts_eff = min(n - 1, ts + embargo_bars)
        tr = pos[(pos < ts) & (te < idx[ts_eff].to_datetime64())]
        tst = pos[ts_eff:tend]
        if len(tr) >= 50 and len(tst) >= 15:
            splits.append((tr, tst))
    return splits


# ==========================================================================================
# 7. PROBABILITÉS, MÉTRIQUES, CALIBRATION AVEC RÈGLE DE DÉCISION
# ==========================================================================================
def align_proba_matrix(proba, classes):
    full = np.zeros((len(proba), 3), dtype=float)
    for j, c in enumerate(classes):
        full[:, {-1: 0, 0: 1, 1: 2}[int(c)]] = proba[:, j]
    rs = full.sum(axis=1, keepdims=True)
    return np.where(rs > 0, full / np.maximum(rs, 1e-12), 1.0 / 3.0)


def validate_probability_matrix(probs, name="probabilités"):
    if probs.ndim != 2 or probs.shape[1] != 3 or len(probs) == 0:
        raise ValueError(f"Matrice de {name} invalide ou vide.")
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"Valeurs non finies détectées dans {name}.")
    if np.any(probs < -1e-9) or np.any(probs > 1.0 + 1e-9):
        raise ValueError(f"Probabilités hors bornes [0, 1] dans {name}.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"La somme des probabilités par ligne ne vaut pas 1.0 dans {name}.")


def _onehot(y):
    return (np.asarray(y)[:, None] == CLASSES[None, :]).astype(float)


def brier_multiclass(y, probs):
    return float(np.mean(np.sum((probs - _onehot(y)) ** 2, axis=1)))


def ece_top_label(y, probs, bins=10):
    """Expected Calibration Error sur la classe prédite."""
    pred = CLASSES[np.argmax(probs, axis=1)]
    conf = probs.max(axis=1)
    correct = (pred == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def prob_metrics(y, probs) -> dict:
    return {"log_loss": float(log_loss(y, probs, labels=[-1, 0, 1])), "brier": brier_multiclass(y, probs),
            "ece": ece_top_label(y, probs)}


def block_bootstrap_ci(y, pred, metric="bal_acc", block=1, reps=None, seed=42, alpha=0.05):
    """IC par bootstrap par blocs (les cibles se chevauchent sur h bougies : blocs de longueur h)."""
    reps = SCI["bootstrap_reps"] if reps is None else reps
    y, pred = np.asarray(y), np.asarray(pred)
    n = len(y)
    if n < 20:
        return (np.nan, np.nan)
    block = int(max(1, min(block, n // 4)))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    vals = []
    for _ in range(reps):
        starts = rng.integers(0, max(1, n - block + 1), n_blocks)
        ii = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        yy, pp = y[ii], pred[ii]
        vals.append(balanced_accuracy_score(yy, pp) if metric == "bal_acc" else accuracy_score(yy, pp))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def make_base_models():
    return {
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42, max_iter=120, learning_rate=0.05),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=1),
        "Régression Logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    }


def _make_calibrator(fitted):
    try:
        from sklearn.frozen import FrozenEstimator
        return CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid", cv=3, ensemble=False)
    except ImportError:
        return CalibratedClassifierCV(fitted, method="sigmoid", cv="prefit")


def fit_with_calibration_decision(factory, X: pd.DataFrame, y: pd.Series, tgt_end: pd.Series, calibrate: bool):
    """
    Entraîne un modèle et DÉCIDE de la calibration selon une règle explicite :
      Segments chronologiques  FIT | purge | CALIBRATION | purge | CONTRÔLE (indépendant), purges sur Target_End.
      Garde-fous : >= min_class_cal obs. de CHAQUE classe dans la calibration, contrôle >= min_chk_obs.
      Décision   : calibration retenue SEULEMENT si Log-Loss ET Brier s'améliorent sur le contrôle.
      Sinon      : retour explicite au modèle brut (réentraîné sur tout l'échantillon).
    Retourne (modèle, info) ; info documente la décision, les effectifs et les métriques brut/calibré.
    """
    n = len(X)
    info = {"requested": bool(calibrate), "applied": False, "reason": "", "n_fit": n, "n_cal": 0, "n_chk": 0,
            "cal_class_counts": {}, "raw": None, "cal": None}
    if not calibrate:
        info["reason"] = "Calibration non demandée — modèle brut."
        return factory().fit(X, y), info

    n_chk = max(SCI["min_chk_obs"], int(0.20 * n))
    n_cal = max(40, int(0.20 * n))
    chk_start, cal_start = n - n_chk, n - n_chk - n_cal
    if cal_start < 120:
        info["reason"] = f"Échantillon trop court pour calibrer sans fuite (n={n}) — modèle brut."
        return factory().fit(X, y), info
    idx_t = X.index
    te = tgt_end.to_numpy()
    pos = np.arange(n)
    fit_p = pos[(pos < cal_start) & (te < idx_t[cal_start].to_datetime64())]
    cal_p = pos[(pos >= cal_start) & (pos < chk_start) & (te < idx_t[chk_start].to_datetime64())]
    chk_p = pos[pos >= chk_start]
    info.update(n_fit=len(fit_p), n_cal=len(cal_p), n_chk=len(chk_p))
    yv = y.to_numpy()
    cc = {int(c): int((yv[cal_p] == c).sum()) for c in CLASSES}
    info["cal_class_counts"] = cc
    fit_classes = np.unique(yv[fit_p]) if len(fit_p) else np.array([])
    if len(fit_p) < 80 or len(fit_classes) < 2:
        info["reason"] = "Segment d'ajustement insuffisant ou mono-classe — modèle brut."
        return factory().fit(X, y), info
    short = [int(c) for c in fit_classes if cc.get(int(c), 0) < SCI["min_class_cal"]]
    if short or len(chk_p) < SCI["min_chk_obs"]:
        info["reason"] = (f"Classe(s) {short} sous {SCI['min_class_cal']} obs. dans la calibration" if short
                          else f"Contrôle indépendant trop court ({len(chk_p)} obs.)") + " — modèle brut."
        return factory().fit(X, y), info
    try:
        raw = factory().fit(X.iloc[fit_p], y.iloc[fit_p])
        cal = _make_calibrator(raw).fit(X.iloc[cal_p], y.iloc[cal_p])
        p_raw = align_proba_matrix(raw.predict_proba(X.iloc[chk_p]), raw.classes_)
        p_cal = align_proba_matrix(cal.predict_proba(X.iloc[chk_p]), cal.classes_)
        validate_probability_matrix(p_raw, "contrôle brut")
        validate_probability_matrix(p_cal, "contrôle calibré")
        m_raw, m_cal = prob_metrics(y.iloc[chk_p], p_raw), prob_metrics(y.iloc[chk_p], p_cal)
        info["raw"], info["cal"] = m_raw, m_cal
        if m_cal["log_loss"] < m_raw["log_loss"] and m_cal["brier"] < m_raw["brier"]:
            info["applied"] = True
            info["reason"] = (f"Calibration RETENUE : Log-Loss {m_raw['log_loss']:.4f} → {m_cal['log_loss']:.4f}, "
                              f"Brier {m_raw['brier']:.4f} → {m_cal['brier']:.4f} sur {len(chk_p)} obs. indépendantes.")
            return cal, info
        info["reason"] = (f"Calibration REJETÉE (pas d'amélioration simultanée Log-Loss/Brier : "
                          f"{m_raw['log_loss']:.4f}→{m_cal['log_loss']:.4f} ; {m_raw['brier']:.4f}→{m_cal['brier']:.4f}) — retour au modèle brut.")
    except Exception as err:
        LOG.warning("Calibration échouée : %s", err)
        info["reason"] = f"Calibration impossible ({type(err).__name__}) — modèle brut."
    return factory().fit(X, y), info


# ==========================================================================================
# 8. CONFIANCE PAR TRANCHES, PSI, DÉRIVE AVEC EFFECTIFS
# ==========================================================================================
def compute_confidence_bin_table(y_true, probs):
    validate_probability_matrix(probs, "confiance par tranche")
    y = np.asarray(y_true)
    pred = CLASSES[np.argmax(probs, axis=1)]
    mx = probs.max(axis=1)
    oh = _onehot(y)
    rows = []
    for lo, hi, label in CONFIDENCE_BINS:
        m = (mx >= lo) & (mx < hi)
        c = int(m.sum())
        if c == 0:
            rows.append({"Tranche Confiance": label, "Observations": 0, "Couverture (%)": "0.0%", "Prob. Moyenne Prédite": "N/A",
                         "Fréquence Observée": "N/A", "Écart Calibration": "N/A", "Log-Loss": "N/A", "Brier Score": "N/A", "Fiabilité": "—"})
            continue
        obs, mp = float(np.mean(pred[m] == y[m])) * 100, float(np.mean(mx[m])) * 100
        rows.append({"Tranche Confiance": label, "Observations": c, "Couverture (%)": f"{c / len(y) * 100:.1f}%",
                     "Prob. Moyenne Prédite": f"{mp:.1f}%", "Fréquence Observée": f"{obs:.1f}%",
                     "Écart Calibration": f"{abs(obs - mp):.1f} pts",
                     "Log-Loss": f"{log_loss(y[m], probs[m], labels=[-1, 0, 1]):.4f}",
                     "Brier Score": f"{float(np.mean(np.sum((probs[m] - oh[m]) ** 2, axis=1))):.4f}",
                     "Fiabilité": "⚠️ n<30" if c < 30 else "OK"})
    return pd.DataFrame(rows)


def compute_psi(expected, actual, bins=10):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if len(expected) < 20 or len(actual) < 5:
        return np.nan
    edges = np.unique(np.percentile(expected, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf       # les valeurs hors plage d'entraînement comptent dans les extrémités
    e = np.clip(np.histogram(expected, bins=edges)[0] / len(expected), 1e-4, 1.0)
    a = np.clip(np.histogram(actual, bins=edges)[0] / len(actual), 1e-4, 1.0)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_diagnostic(psi, z, ks_p, n_test):
    if n_test < SCI["min_obs_drift"] or (isinstance(psi, float) and np.isnan(psi)):
        return "EFFECTIF INSUFFISANT"
    if (psi >= 0.25 or z >= 2.0) and ks_p < 0.01:
        return "RUPTURE DE RÉGIME"
    if (psi >= 0.10 or z >= 1.0) and ks_p < 0.05:
        return "DÉRIVE MODÉRÉE"
    return "STABLE"


def data_drift_table(raw_train, raw_test, cols):
    """Dérive calculée sur les valeurs BRUTES (non imputées) avec effectifs et p-value KS."""
    rows = []
    for c in cols:
        tr = raw_train[c].dropna().to_numpy(float)
        te = raw_test[c].dropna().to_numpy(float)
        if len(tr) < 20 or len(te) < 5:
            rows.append({"Variable": c, "Famille": VARIABLE_REGISTRY.get(c, {}).get("family", "Autre"), "N Train": len(tr), "N Test": len(te),
                         "Moy. Train": np.nan, "Moy. Test": np.nan, "|Z|": np.nan, "PSI": np.nan, "KS Stat": np.nan, "KS p-value": np.nan,
                         "Diagnostic": "EFFECTIF INSUFFISANT"})
            continue
        sd = float(np.std(tr)) + 1e-9
        z = abs(float(te.mean()) - float(tr.mean())) / sd
        psi = compute_psi(tr, te)
        ks = ks_2samp(tr, te)
        rows.append({"Variable": c, "Famille": VARIABLE_REGISTRY.get(c, {}).get("family", "Autre"), "N Train": len(tr), "N Test": len(te),
                     "Moy. Train": round(float(tr.mean()), 4), "Moy. Test": round(float(te.mean()), 4), "|Z|": round(z, 2),
                     "PSI": round(psi, 4), "KS Stat": round(float(ks.statistic), 4), "KS p-value": round(float(ks.pvalue), 4),
                     "Diagnostic": drift_diagnostic(psi, z, float(ks.pvalue), len(te))})
    return pd.DataFrame(rows)


# ==========================================================================================
# 9. MOTEURS : LIVE & AUDIT SCIENTIFIQUE COMPLET
# ==========================================================================================
@st.cache_resource(ttl=1800, show_spinner=False)
def train_primary_live_engine(_X, _y, _tgt_end, use_calibration: bool, cache_key: str):
    return fit_with_calibration_decision(lambda: make_base_models()["HistGradientBoosting"], _X, _y, _tgt_end, use_calibration)


def _metrics_row(y_te, probs, preds, block):
    pm = prob_metrics(y_te, probs)
    lo, hi = block_bootstrap_ci(y_te, preds, "bal_acc", block=block)
    return {"Test Accuracy": accuracy_score(y_te, preds), "Balanced Acc.": balanced_accuracy_score(y_te, preds),
            "BalAcc IC95 bas": lo, "BalAcc IC95 haut": hi, "Macro-F1": f1_score(y_te, preds, average="macro", zero_division=0),
            "Test Log-Loss": pm["log_loss"], "Brier Score": pm["brier"], "ECE": pm["ece"]}


@st.cache_resource(ttl=1800, show_spinner=False)
def run_full_scientific_audit(_df, active_cols, horizon: int, use_calibration: bool, conf_thresh: float,
                              margin_thresh: float, cache_key: str):
    seg = make_segments(_df, embargo_bars=SCI["embargo_bars"])
    tr_p, va_p, te_p = seg["train"], seg["val"], seg["test"]
    if len(tr_p) < 80 or len(va_p) < 20 or len(te_p) < 20:
        raise ValueError(f"Échantillons insuffisants après purge par intervalles : Train={len(tr_p)}, Val={len(va_p)}, Test={len(te_p)}.")
    raw_train, raw_val, raw_test = _df.iloc[tr_p], _df.iloc[va_p], _df.iloc[te_p]
    y_train, y_val, y_test = raw_train['Target'], raw_val['Target'], raw_test['Target']
    if min(len(np.unique(y_train)), len(np.unique(y_val)), len(np.unique(y_test))) < 2:
        raise ValueError("Toutes les classes ne sont pas représentées dans chacun des segments Train / Validation / Test.")

    med = fit_train_imputers(raw_train, active_cols)
    X_train, _ = transform_with_train_imputers(raw_train, active_cols, med)
    X_val, _ = transform_with_train_imputers(raw_val, active_cols, med)
    X_test, test_miss = transform_with_train_imputers(raw_test, active_cols, med)
    te_train = raw_train['Target_End']

    protocols = [("Brut", False)] + ([("Calibré (décision auto)", True)] if use_calibration else [])
    rows, models, probs_test, probs_val, cal_infos = [], {}, {}, {}, {}
    for proto, flag in protocols:
        for name, _unused in make_base_models().items():
            factory = lambda nm=name: make_base_models()[nm]
            clf, info = fit_with_calibration_decision(factory, X_train, y_train, te_train, flag)
            pv = align_proba_matrix(clf.predict_proba(X_val), clf.classes_)
            pt = align_proba_matrix(clf.predict_proba(X_test), clf.classes_)
            validate_probability_matrix(pv, f"validation {name}")
            validate_probability_matrix(pt, f"test {name}")
            vm = prob_metrics(y_val, pv)
            row = {"Protocole": proto, "Modèle IA": name,
                   "Calibration appliquée": ("Oui" if info["applied"] else ("Non — retour brut" if flag else "—")),
                   "Val Log-Loss": vm["log_loss"], "Val Brier": vm["brier"]}
            row.update(_metrics_row(y_test, pt, CLASSES[np.argmax(pt, axis=1)], horizon))
            rows.append(row)
            models[(proto, name)], probs_test[(proto, name)], probs_val[(proto, name)], cal_infos[(proto, name)] = clf, pt, pv, info
    df_audit = pd.DataFrame(rows)
    target_proto = protocols[-1][0]
    best_name = df_audit[df_audit["Protocole"] == target_proto].sort_values("Val Log-Loss").iloc[0]["Modèle IA"]

    # Walk-forward purgé (tous les modèles) + suivi de performance avec effectifs et IC
    wf_rows, concept_rows = [], []
    splits = purged_walk_forward_splits(_df, embargo_bars=SCI["embargo_bars"])
    for k, (tr_i, te_i) in enumerate(splits, start=1):
        ftr, fte = _df.iloc[tr_i], _df.iloc[te_i]
        if len(np.unique(ftr['Target'])) < 2 or len(np.unique(fte['Target'])) < 2:
            continue
        fmed = fit_train_imputers(ftr, active_cols)
        Xf_tr, _ = transform_with_train_imputers(ftr, active_cols, fmed)
        Xf_te, _ = transform_with_train_imputers(fte, active_cols, fmed)
        period = f"{fte.index[0].strftime('%Y-%m-%d')} → {fte.index[-1].strftime('%Y-%m-%d')}"
        for name in make_base_models():
            m = make_base_models()[name].fit(Xf_tr, ftr['Target'])
            pr = align_proba_matrix(m.predict_proba(Xf_te), m.classes_)
            validate_probability_matrix(pr, f"walk-forward #{k} {name}")
            pred = CLASSES[np.argmax(pr, axis=1)]
            yt = fte['Target'].to_numpy()
            bal = balanced_accuracy_score(yt, pred)
            lo, hi = block_bootstrap_ci(yt, pred, "bal_acc", block=horizon)
            pm = prob_metrics(yt, pr)
            mx = pr.max(axis=1)
            mg = np.sort(pr, axis=1)
            hc = (mx >= conf_thresh) & ((mg[:, -1] - mg[:, -2]) >= margin_thresh)
            hc_acc = accuracy_score(yt[hc], pred[hc]) if hc.any() else np.nan
            concept_rows.append({"Modèle": name, "Bloc": f"Bloc #{k}", "Période": period, "N": len(te_i),
                                 "N effectif (≈N/h)": max(1, len(te_i) // max(1, horizon)),
                                 "Balanced Acc. (%)": round(bal * 100, 2), "IC95 bas (%)": round(lo * 100, 2), "IC95 haut (%)": round(hi * 100, 2),
                                 "Log-Loss": round(pm["log_loss"], 4), "Brier": round(pm["brier"], 4),
                                 "Macro-F1": round(f1_score(yt, pred, average="macro", zero_division=0), 4),
                                 "Couverture HC (%)": round(float(hc.mean()) * 100, 1), "Précision HC (%)": (round(hc_acc * 100, 2) if hc.any() else np.nan),
                                 "Obs. HC": int(hc.sum())})
            if name == best_name:
                wf_rows.append({"Fenêtre Purgée": f"Bloc #{k} (purge sur Target_End)", "Période Test": period, "Obs.": len(te_i),
                                "Obs. train (après purge)": len(tr_i), "Accuracy": f"{accuracy_score(yt, pred) * 100:.2f}%",
                                "Balanced Acc.": f"{bal * 100:.2f}%", "Log-Loss": f"{pm['log_loss']:.4f}",
                                "Couverture HC": f"{hc.mean() * 100:.1f}%", "Précision HC": (f"{hc_acc * 100:.2f}%" if hc.any() else "N/A")})

    best_key = (target_proto, best_name)
    best_model, best_probs = models[best_key], probs_test[best_key]
    conf_bins = compute_confidence_bin_table(y_test, best_probs)

    # Importance par permutation (tous les modèles, protocole cible) — avec écart-type
    perm = {}
    for name in make_base_models():
        mdl = models[(target_proto, name)]
        try:
            pr = permutation_importance(mdl, X_test, y_test, n_repeats=5, random_state=42, scoring="neg_log_loss")
            perm[name] = pd.DataFrame({"Variable": active_cols, "Importance_LogLoss": pr.importances_mean, "Std": pr.importances_std,
                                       "Famille": [VARIABLE_REGISTRY.get(c, {}).get("family", "Autre") for c in active_cols]})
        except Exception as err:
            LOG.warning("Permutation importance échouée (%s) : %s", name, err)

    # Dérive des données : globale + par fenêtres temporelles successives (val+test)
    drift_global = data_drift_table(raw_train, raw_test, active_cols)
    later = pd.concat([raw_val, raw_test])
    n_w = 4
    chunks = np.array_split(np.arange(len(later)), n_w)
    psi_rows = []
    for c in active_cols:
        ref = raw_train[c].dropna().to_numpy(float)
        r = {"Variable": c}
        for wi, ch in enumerate(chunks, start=1):
            vals = later.iloc[ch][c].dropna().to_numpy(float)
            r[f"W{wi} (n={len(vals)})"] = compute_psi(ref, vals) if len(vals) >= SCI["min_obs_drift"] // 2 else np.nan
        psi_rows.append(r)
    drift_windows = pd.DataFrame(psi_rows)

    doc = target_documentation(_df, horizon)
    seg_check = verify_segments(_df, seg)
    return {
        "df_audit": df_audit, "best_key": best_key, "best_model_name": best_name, "target_proto": target_proto,
        "models": models, "probs_test": probs_test, "probs_val": probs_val, "cal_infos": cal_infos,
        "conf_bins_df": conf_bins, "X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test, "raw_train": raw_train, "raw_test": raw_test,
        "test_period": f"{raw_test.index[0].strftime('%Y-%m-%d %H:%M')} → {raw_test.index[-1].strftime('%Y-%m-%d %H:%M')}",
        "val_period": f"{raw_val.index[0].strftime('%Y-%m-%d %H:%M')} → {raw_val.index[-1].strftime('%Y-%m-%d %H:%M')}",
        "train_period": f"{raw_train.index[0].strftime('%Y-%m-%d %H:%M')} → {raw_train.index[-1].strftime('%Y-%m-%d %H:%M')}",
        "test_miss_pct": test_miss, "wf_df": pd.DataFrame(wf_rows), "concept_df": pd.DataFrame(concept_rows),
        "perm": perm, "drift_global": drift_global, "drift_windows": drift_windows, "target_doc": doc,
        "seg_check": seg_check, "seg_sizes": {"train": len(tr_p), "val": len(va_p), "test": len(te_p)},
    }


# ==========================================================================================
# 10. SÉCURITÉ : SECRET, SESSION, VERROUILLAGE PROGRESSIF (global + session), JOURNAL
# ==========================================================================================
AUTH_SESSION_TIMEOUT_S = 30 * 60
AUTH_MAX_FAILS = 5
AUTH_BASE_LOCK_S = 60


def get_audit_secret() -> tuple:
    """(secret, est_par_défaut). Ordre : st.secrets → variables d'environnement → défaut « BK16_AUTH » (à changer)."""
    for key in ("BK16_AUTH", "BK16_AUDIT_PASSWORD"):
        try:
            if key in st.secrets:
                v = str(st.secrets[key]).strip()
                if v:
                    return v, False
        except Exception:
            pass
        v = os.environ.get(key, "").strip()
        if v:
            return v, False
    return "BK16_AUTH", True


@st.cache_resource
def _auth_store() -> dict:
    """État PARTAGÉ entre toutes les sessions du serveur (un rafraîchissement de page ne remet pas le compteur à zéro)."""
    return {"fails": 0, "locked_until": 0.0, "lock_level": 0}


def _digest(s: str) -> bytes:
    return hashlib.sha256(s.encode("utf-8")).digest()


def auth_check(candidate: str) -> tuple:
    store = _auth_store()
    now = time.time()
    if now < store["locked_until"]:
        return False, f"Accès verrouillé encore {int(store['locked_until'] - now)} s (trop de tentatives)."
    secret, _ = get_audit_secret()
    if hmac.compare_digest(_digest(candidate), _digest(secret)):
        store.update(fails=0, lock_level=0)
        LOG.info("AUTH succès")
        return True, ""
    store["fails"] += 1
    LOG.warning("AUTH échec (%d)", store["fails"])
    if store["fails"] >= AUTH_MAX_FAILS:
        store["lock_level"] += 1
        wait = min(15 * 60, AUTH_BASE_LOCK_S * 2 ** (store["lock_level"] - 1))
        store.update(fails=0, locked_until=now + wait)
        LOG.warning("AUTH verrouillage %ds", wait)
        return False, f"Trop de tentatives : accès verrouillé {wait} s."
    return False, f"Clé invalide ({AUTH_MAX_FAILS - store['fails']} tentative(s) restante(s) avant verrouillage)."


def is_authenticated() -> bool:
    if not st.session_state.get("authenticated"):
        return False
    if time.time() - st.session_state.get("auth_last_seen", 0) > AUTH_SESSION_TIMEOUT_S:
        st.session_state["authenticated"] = False
        LOG.info("AUTH session expirée")
        return False
    st.session_state["auth_last_seen"] = time.time()
    return True


# ==========================================================================================
# 11. REGISTRE D'EXPÉRIENCES (reproductibilité)
# ==========================================================================================
EXPERIMENTS_PATH = os.path.join("runs", "experiments.jsonl")


def load_experiments() -> list:
    out = []
    try:
        if os.path.exists(EXPERIMENTS_PATH):
            with open(EXPERIMENTS_PATH, encoding="utf-8") as f:
                out = [json.loads(line) for line in f if line.strip()]
    except Exception as err:
        LOG.warning("Lecture registre échouée : %s", err)
    for e in st.session_state.get("experiments", []):
        if e["run_id"] not in {x["run_id"] for x in out}:
            out.append(e)
    return out


def save_experiment(rec: dict) -> bool:
    st.session_state.setdefault("experiments", []).append(rec)
    try:
        os.makedirs("runs", exist_ok=True)
        with open(EXPERIMENTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        LOG.info("Expérience enregistrée %s", rec["run_id"])
        return True
    except Exception as err:
        LOG.warning("Écriture registre impossible (%s) — conservé en session uniquement.", err)
        return False


def build_experiment_record(params: dict, fingerprint: str, audit: dict, live_cal_info: dict) -> dict:
    df = audit["df_audit"]
    best = df[(df["Protocole"] == audit["target_proto"]) & (df["Modèle IA"] == audit["best_model_name"])].iloc[0]
    body = json.dumps(params, sort_keys=True, default=str) + fingerprint
    return {
        "run_id": datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha1(body.encode()).hexdigest()[:6],
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "params": params,
        "data_fingerprint": fingerprint, "versions": environment_versions(), "seeds": {"models": 42, "bootstrap": 42},
        "scientific_params": SCI, "periods": {"train": audit["train_period"], "val": audit["val_period"], "test": audit["test_period"]},
        "sizes": audit["seg_sizes"], "best_model": audit["best_model_name"], "protocol": audit["target_proto"],
        "calibration_live": {"applied": live_cal_info.get("applied"), "reason": live_cal_info.get("reason")},
        "metrics": {k: (None if pd.isna(best[k]) else float(best[k])) for k in
                    ("Test Accuracy", "Balanced Acc.", "BalAcc IC95 bas", "BalAcc IC95 haut", "Macro-F1", "Test Log-Loss", "Brier Score", "ECE", "Val Log-Loss")},
        "segment_check": audit["seg_check"][["Segment", "Contrôle"]].to_dict("records"),
    }


# ==========================================================================================
# 12. AUTO-TESTS (python bk16_market_lab.py --selftest   |   bouton dans Data Quality Center)
# ==========================================================================================
def run_self_tests() -> pd.DataFrame:
    res = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as err:
            ok, detail = False, f"Exception {type(err).__name__}: {err}"
        res.append({"Test": name, "Résultat": "✅ PASS" if ok else "❌ FAIL", "Détail": detail})

    def t_pit_monthly():
        s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
        tgt = pd.date_range("2024-01-01", "2024-03-31", freq="D")
        al = _align_point_in_time_series(s, "M", 15, tgt)
        # Janvier (fin 31/01) + 15j => dispo le 15/02 ; jamais avant.
        before = al.loc["2024-01-01":"2024-02-14"].notna().sum()
        first = al.dropna().index[0]
        return before == 0 and first == pd.Timestamp("2024-02-15"), f"1re valeur disponible le {first.date()} (attendu 2024-02-15)"

    def t_pit_daily():
        s = pd.Series([5.0], index=pd.to_datetime(["2024-03-04"]))
        al = _align_point_in_time_series(s, "D", 1, pd.date_range("2024-03-01", "2024-03-10"))
        return al.dropna().index[0] == pd.Timestamp("2024-03-05"), f"dispo {al.dropna().index[0].date()}"

    def t_purge_and_features():
        px = make_synthetic_prices("1h", n_days=260, holes=False)
        tr, full, _ = build_features.__wrapped__(px, pd.DataFrame(), [], 10, 0.0025, 20, 50, True, 1.0, True)
        seg = make_segments(tr)
        chk = verify_segments(tr, seg)
        ok = all(("PASS" in c) or ("dernier" in c) for c in chk["Contrôle"])
        # Target_End doit être exactement t + h bougies dans l'index complet
        pos0 = full.index.get_loc(tr.index[0])
        exact = tr['Target_End'].iloc[0] == full.index[pos0 + 10] if pos0 + 10 < len(full) else True
        return ok and exact, f"segments {[len(seg[k]) for k in ('train', 'val', 'test')]} ; Target_End exact={exact}"

    def t_no_label_in_features():
        px = make_synthetic_prices("1h", n_days=200, holes=False)
        tr, _, _ = build_features.__wrapped__(px, pd.DataFrame(), [], 5, 0.0025, 20, 50, True, 1.0, True)
        forbidden = {"Target", "Future_Ret", "Target_End"}
        return forbidden.isdisjoint(set(BASE_TECH_COLS + MACRO_FEATURE_COLS + ["OBV"])), "aucune colonne cible dans les variables"

    def t_causal_features():
        px = make_synthetic_prices("1h", n_days=200, holes=False)
        a, fa, _ = build_features.__wrapped__(px, pd.DataFrame(), [], 5, 0.0025, 20, 50, True, 1.0, True)
        px2 = px.copy()
        px2.iloc[-50:, px2.columns.get_indexer(["Close", "High", "Low", "Open"])] *= 1.5   # on altère le FUTUR
        b, fb, _ = build_features.__wrapped__(px2, pd.DataFrame(), [], 5, 0.0025, 20, 50, True, 1.0, True)
        cut = px.index[-60]
        same = np.allclose(fa.loc[:cut, BASE_TECH_COLS].to_numpy(), fb.loc[:cut, BASE_TECH_COLS].to_numpy(), equal_nan=True)
        return same, "modifier le futur ne change pas les variables passées"

    def t_proba():
        p = align_proba_matrix(np.array([[0.2, 0.8], [0.6, 0.4]]), np.array([0, 1]))
        validate_probability_matrix(p)
        return True, "alignement 3 classes normalisé"

    def t_calibration_rule():
        rng = np.random.default_rng(3)
        n = 900
        idx = pd.date_range("2022-01-01", periods=n, freq="h")
        X = pd.DataFrame(rng.normal(size=(n, 4)), index=idx, columns=list("abcd"))
        y = pd.Series(np.where(X.a > 0.4, 1, np.where(X.a < -0.4, -1, 0)), index=idx)
        te = pd.Series(idx, index=idx).shift(-5).fillna(idx[-1] + pd.Timedelta(hours=5))
        m, info = fit_with_calibration_decision(lambda: HistGradientBoostingClassifier(max_iter=40, random_state=1), X, y, te, True)
        ok = isinstance(info["applied"], bool) and info["reason"] != "" and info["n_cal"] > 0
        return ok, info["reason"][:110]

    def t_calendar():
        px = make_synthetic_prices("1h", n_days=120, holes=False)
        px = px[px.index.weekday < 5]
        clean, aud = _filter_complete_resampled_bins(px, "4h", 240, 60, False)
        full_ok = len(clean) > 0 and aud["partial_removed"] == 0
        # on retire UNE bougie horaire au milieu : le bin doit être exclu comme partiel
        victim = px.index[len(px) // 2]
        px2 = px.drop(victim)
        c2, a2 = _filter_complete_resampled_bins(px2, "4h", 240, 60, False)
        return full_ok and (a2["partial_removed"] + a2["atypical_day_removed"]) >= 1 and len(c2) < len(clean), \
            f"bins {len(clean)} → {len(c2)} après suppression d'1 bougie (partiels={a2['partial_removed']}, atypiques={a2['atypical_day_removed']})"

    def t_psi():
        rng = np.random.default_rng(1)
        a = rng.normal(0, 1, 2000)
        same, shifted = compute_psi(a, rng.normal(0, 1, 800)), compute_psi(a, rng.normal(2, 1, 800))
        return same < 0.1 and shifted > 0.25, f"PSI identique={same:.3f}, décalé={shifted:.3f}"

    def t_auth():
        return get_audit_secret()[0] != "" and not hmac.compare_digest(_digest("x"), _digest("y")), "comparaison à temps constant"

    for name, fn in [("Point-in-time mensuel (fin de mois + délai)", t_pit_monthly), ("Point-in-time quotidien", t_pit_daily),
                     ("Purge par intervalles + Target_End exact", t_purge_and_features), ("Aucune cible dans les variables", t_no_label_in_features),
                     ("Causalité des variables (futur modifié)", t_causal_features), ("Matrice de probabilités valide", t_proba),
                     ("Règle de décision de calibration documentée", t_calibration_rule), ("Calendrier H4 : bougie manquante détectée", t_calendar),
                     ("PSI discrimine stable / décalé", t_psi), ("Authentification à temps constant", t_auth)]:
        check(name, fn)
    return pd.DataFrame(res)


if "--selftest" in sys.argv:
    _df_t = run_self_tests()
    print(_df_t.to_string(index=False))
    sys.exit(0 if (_df_t["Résultat"] == "✅ PASS").all() else 1)
bk16_finance_icon = """data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="%230b0f19" stroke="%2310b981" stroke-width="3"/><line x1="18" y1="16" x2="18" y2="48" stroke="%23ef4444" stroke-width="2.5"/><rect x="14" y="24" width="8" height="16" rx="1.5" fill="%23ef4444"/><line x1="32" y1="12" x2="32" y2="46" stroke="%2310b981" stroke-width="2.5"/><rect x="28" y="18" width="8" height="18" rx="1.5" fill="%2310b981"/><line x1="46" y1="10" x2="46" y2="40" stroke="%2310b981" stroke-width="2.5"/><rect x="42" y="14" width="8" height="16" rx="1.5" fill="%2310b981"/><path d="M12 46 Q 28 38, 52 14" fill="none" stroke="%2338bdf8" stroke-width="3" stroke-linecap="round"/></svg>"""

st.set_page_config(
    page_title="BK16 Market Intelligence Lab | Quant V4.2",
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
         &nbsp; BK16 MARKET INTELLIGENCE LAB &nbsp;&bull;&nbsp; 
        QUANTITATIVE ENGINE V4.2 (SCIENTIFIC INTEGRITY: TARGET-END PURGE &amp; CALIBRATION GATE) &nbsp;&bull;&nbsp; 
        SESSION-CALENDAR RESAMPLING &amp; DRIFT WITH CONFIDENCE INTERVALS &nbsp;&bull;&nbsp; 
        SYSTEM STATUS: ONLINE 
    </marquee>
</div>
""", unsafe_allow_html=True)


# ==========================================================================================
# INTERFACE — helpers & thème complémentaire
# ==========================================================================================
import inspect
import html as _html

_PLOTLY_NEW_API = "width" in inspect.signature(st.plotly_chart).parameters
_BUTTON_NEW_API = "width" in inspect.signature(st.button).parameters


def show_plot(fig):
    if _PLOTLY_NEW_API:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def wide_button(label, **kw):
    return st.button(label, width="stretch", **kw) if _BUTTON_NEW_API else st.button(label, use_container_width=True, **kw)


def header(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def pill(text, tone="ok"):
    col = {"ok": "#10b981", "warn": "#f59e0b", "bad": "#ef4444", "info": "#38bdf8"}[tone]
    return (f'<span style="background:{col}22;color:{col};border:1px solid {col}66;padding:2px 10px;'
            f'border-radius:14px;font-size:0.78rem;font-weight:700;">{_html.escape(text)}</span>')


def theme_fig(fig, height=380, title=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", height=height,
                      margin=dict(l=10, r=10, t=50 if title else 20, b=10), title=title,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def fmt_pct(v, d=2):
    return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.{d}f}%"


st.markdown("""
<style>
    .stTabs [data-baseweb="tab"] { color:#94a3b8; font-weight:600; }
    .stTabs [aria-selected="true"] { color:#38bdf8 !important; }
    .gate { border:1px solid #1e293b; border-left:4px solid #38bdf8; background:#0f1626; border-radius:8px;
            padding:10px 14px; margin-bottom:8px; }
    .demo-banner { background:#7f1d1d; color:#fecaca; border:1px solid #ef4444; border-radius:8px;
                   padding:8px 14px; font-weight:700; margin-bottom:10px; }
    .disclaimer { color:#64748b; font-size:0.78rem; border-top:1px solid #1e293b; margin-top:30px; padding-top:10px; }
</style>
""", unsafe_allow_html=True)

if DEMO_MODE:
    st.markdown('<div class="demo-banner"> MODE DÉMO — DONNÉES SYNTHÉTIQUES (BK16_DEMO=1). Aucun résultat ne reflète un marché réel.</div>',
                unsafe_allow_html=True)

P_LIVE, P_MULTI, P_DQ = " Terminal d'Analyse Live", " Multi-Asset Research", " Data Quality Center"
P_CAL, P_XAI, P_MON = " Probability Calibration Lab ", " Explainability Center ", " Model Monitoring Center "
P_RES, P_AUDIT, P_ABOUT = " Research Comparison Center ", "Audit & Intégrité Scientifique ", " À propos & Méthodologie"
SECURE_PAGES = {P_CAL, P_XAI, P_MON, P_RES, P_AUDIT}
MARKET_PAGES = {P_LIVE, P_DQ} | SECURE_PAGES

# --- BARRE LATÉRALE ---
with st.sidebar:
    st.markdown('<div class="fixed-avatar-container">', unsafe_allow_html=True)
    try:
        with open("IMG_20241025_095324_348.jpg", "rb") as img_file:
            encoded_img = base64.b64encode(img_file.read()).decode()
        st.markdown(f"""
            <div style="display:flex;justify-content:center;align-items:center;margin-bottom:12px;margin-top:5px;">
                <img src="data:image/jpeg;base64,{encoded_img}" style="width:90px;height:90px;border-radius:50%;object-fit:cover;object-position:center 20%;border:3px solid #10b981;box-shadow:0 0 15px rgba(16,185,129,0.4);">
            </div>""", unsafe_allow_html=True)
    except Exception:
        pass
    st.markdown("## BK16 LAB TERMINAL")
    st.markdown(f'<span class="status-badge">● MOTEUR QUANTITATIF {APP_VERSION}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    page = st.radio("NAVIGATION", [P_LIVE, P_MULTI, P_DQ, P_CAL, P_XAI, P_MON, P_RES, P_AUDIT, P_ABOUT], index=0)

    if page in MARKET_PAGES:
        st.markdown("---")
        st.markdown("### Paramètres du Marché")
        category = st.selectbox("Classe d'actifs", list(ASSETS.keys()))
        asset_name = st.selectbox("Instrument", list(ASSETS[category].keys()))
        ticker = ASSETS[category][asset_name]
        tf_label = st.selectbox("Unité de Temps (Timeframe)", list(TIMEFRAMES.keys()), index=3)
        tf_config = TIMEFRAMES[tf_label]
        horizon = st.slider("Horizon de prédiction futur (bougies)", 1, 100, 20, 1)

        st.markdown("---")
        st.markdown("### Calibration & Gouvernance")
        use_atr_dynamic = st.checkbox("Barrière dynamique ATR × √Horizon", value=True)
        atr_k = st.slider("Multiplicateur ATR (k)", 0.8, 1.5, 1.0, 0.05, disabled=not use_atr_dynamic)
        use_calibrated_probs = st.checkbox("Calibration probabiliste (décision automatique)", value=True,
                                           help="Retenue seulement si Log-Loss ET Brier s'améliorent sur une période indépendante.")
        use_macro = st.checkbox("Utiliser les variables macro (si disponibles)", value=True)
        block_unclosed_candle = st.checkbox("Abstention si dernière bougie non clôturée ou périmée", value=True)
        conf_threshold = st.slider("Seuil de confiance minimum (%)", 40, 80, 55) / 100.0
        margin_threshold = st.slider("Écart minimum vs 2e scénario (%)", 5, 30, 12) / 100.0
        st.markdown("---")
        if wide_button("Actualiser les flux en direct"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    if page in SECURE_PAGES and st.session_state.get("authenticated"):
        st.markdown("---")
        if wide_button(" Verrouiller la session"):
            st.session_state["authenticated"] = False
            LOG.info("AUTH déconnexion")
            st.rerun()


def require_auth(title: str):
    """Porte d'accès commune à toutes les pages sécurisées."""
    if is_authenticated():
        return
    secret, is_default = get_audit_secret()
    st.markdown(f"# {title}")
    st.markdown("""
    <div class="pro-card" style="max-width:560px;margin:30px auto;text-align:left;">
        <h3 style="color:#38bdf8;margin-top:0;">Accès restreint — Centre de recherche BK16</h3>
        <p style="color:#94a3b8;font-size:0.9rem;">Saisissez la clé d'accès pour afficher les modèles, leurs performances et les audits.
        La session expire après 30 minutes d'inactivité ; les tentatives répétées entraînent un verrouillage progressif.</p>
    </div>""", unsafe_allow_html=True)
    if is_default:
        st.warning(" Clé par défaut active. Avant tout déploiement, définissez `BK16_AUTH` (ou `BK16_AUDIT_PASSWORD`) "
                   "dans `.streamlit/secrets.toml` ou en variable d'environnement.")
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        with st.form("bk16_login", clear_on_submit=True):
            pwd = st.text_input("Clé d'accès", type="password", placeholder="Entrez la clé d'accès…")
            ok_btn = st.form_submit_button("Déverrouiller")
        if ok_btn:
            ok, msg = auth_check(pwd)
            if ok:
                st.session_state["authenticated"] = True
                st.session_state["auth_last_seen"] = time.time()
                st.rerun()
            else:
                st.error("❌ " + msg)
    st.stop()


# --- PIPELINE COMMUN (pages de marché) ---
if page in MARKET_PAGES:
    if page in SECURE_PAGES:
        require_auth(page)
    with st.spinner(f"Synchronisation et contrôle qualité pour {asset_name} ({tf_label})…"):
        raw_price, price_quality = fetch_data(
            ticker, tf_config["interval"], tf_config["period"], tf_config.get("resample"), tf_config.get("delta"),
            category_name=category, bin_min=tf_config.get("bin_min"), native_min=tf_config.get("native_min", 5),
            bins_native=tf_config.get("bins_native"))
        raw_macro, macro_meta = fetch_macro_data()

    min_required_bars = max(25 if tf_config["ma_slow"] <= 10 else 70, horizon + 60)
    if raw_price.empty or len(raw_price) < min_required_bars:
        st.error(f"Historique insuffisant ({len(raw_price)} bougies sur {min_required_bars} requises) pour {asset_name} sur {tf_label}.")
        if not (page == P_DQ and not raw_price.empty):
            st.stop()

    vol_ok = bool(price_quality["volume_info"]["available"])
    macro_cols_used = list(macro_meta["usable_cols"]) if use_macro else []
    if page != P_DQ or len(raw_price) >= min_required_bars:
        data_train_able, data_full_live, active_thresh = build_features(
            raw_price, raw_macro, tuple(macro_cols_used), horizon, tf_config["thresh"], tf_config["ma_fast"], tf_config["ma_slow"],
            use_atr=use_atr_dynamic, k_atr=atr_k, volume_available=vol_ok)
        if len(data_train_able) < 80:
            st.warning(f"Horizon de +{horizon} bougies trop grand pour l'historique exploitable ({len(data_train_able)} lignes).")
            st.stop()
        active_feature_cols = list(BASE_TECH_COLS) + (['OBV'] if vol_ok else []) + macro_cols_used
        # Colonnes sans AUCUNE valeur réelle exclues : pas de médiane fictive à 0
        active_feature_cols = [c for c in active_feature_cols if data_train_able[c].notna().any()]
        macro_active = any(c in MACRO_FEATURE_COLS for c in active_feature_cols)
        live_train_medians = fit_train_imputers(data_train_able, active_feature_cols)
        X_train_live, train_miss_pct = transform_with_train_imputers(data_train_able, active_feature_cols, live_train_medians)
        y_train_live = data_train_able['Target']
        param_dict = {"ticker": ticker, "timeframe": tf_label, "horizon": horizon, "use_atr": use_atr_dynamic, "atr_k": atr_k,
                      "calibration": use_calibrated_probs, "macro_cols": macro_cols_used, "conf": conf_threshold,
                      "margin": margin_threshold, "base_thresh": tf_config["thresh"], "features": active_feature_cols}
        cache_key = hashlib.sha256((json.dumps(param_dict, sort_keys=True, default=str) + price_quality["fingerprint"] + CODE_VERSION).encode()).hexdigest()[:20]
    else:
        data_train_able = None


def get_audit():
    try:
        with st.spinner("Audit scientifique : segments purgés, calibration, walk-forward, importance, dérive…"):
            return run_full_scientific_audit(data_train_able, active_feature_cols, horizon, use_calibrated_probs,
                                             conf_threshold, margin_threshold, cache_key)
    except ValueError as err:
        st.error(f"**Contrôle pré-audit bloquant** : {err}")
        st.stop()


# ==========================================================================================
# PAGE : TERMINAL D'ANALYSE LIVE
# ==========================================================================================
if page == P_LIVE:
    primary_model, live_cal = train_primary_live_engine(X_train_live, y_train_live, data_train_able['Target_End'], use_calibrated_probs, cache_key)
    calibration_applied = live_cal["applied"]

    current_candle = data_full_live.iloc[[-1]]
    current_time = current_candle.index[-1]
    current_price = float(current_candle['Close'].iloc[-1])
    now_local_time = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    candle_state, lag_minutes = price_quality["candle_state"], price_quality["lag_minutes"]
    target_future_time = current_time + (tf_config["delta"] * horizon)

    latest_X, latest_miss_pct = transform_with_train_imputers(current_candle, active_feature_cols, live_train_medians)
    probs = align_proba_matrix(primary_model.predict_proba(latest_X), primary_model.classes_)[0]
    validate_probability_matrix(probs.reshape(1, 3), "prédiction live")
    p_bear, p_neut, p_bull = (float(probs[0]) * 100, float(probs[1]) * 100, float(probs[2]) * 100)

    probs_dict = {"Haussier (+1)": probs[2], "Neutre (0)": probs[1], "Baissier (-1)": probs[0]}
    srt = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
    top_label, top_prob, second_prob = srt[0][0], float(srt[0][1]), float(srt[1][1])
    vol_regime_now = float(current_candle['Vol_Regime'].iloc[-1])
    bb_width_now = float(current_candle['BB_Width'].iloc[-1])
    bb_width_median = float(data_full_live['BB_Width'].tail(100).median())

    if block_unclosed_candle and candle_state != "BOUGIE CLÔTURÉE":
        high_confidence = False
        verdict_signal = f"ABSTENTION OBLIGATOIRE ({candle_state}) — Observation provisoire ou périmée non validée"
        verdict_color = "#f59e0b"
    else:
        if top_label == "Neutre (0)":
            low_vol = (vol_regime_now <= 1.15) or (bb_width_now <= bb_width_median * 1.10)
            high_confidence = (top_prob >= conf_threshold) and ((top_prob - second_prob) >= margin_threshold) and low_vol
        else:
            high_confidence = (top_prob >= conf_threshold) and ((top_prob - second_prob) >= margin_threshold)
        if high_confidence:
            verdict_signal = f"CONVICTION STATISTIQUE ÉLEVÉE : {top_label} ({top_prob * 100:.1f}% | Écart +{(top_prob - second_prob) * 100:.1f}%)"
            verdict_color = "#10b981" if "Haussier" in top_label else ("#ef4444" if "Baissier" in top_label else "#f59e0b")
        else:
            verdict_signal = f"FILTRE D'INCERTITUDE ACTIF — Dominant : {top_label} ({top_prob * 100:.1f}%, Écart {(top_prob - second_prob) * 100:.1f}%)"
            verdict_color = "#38bdf8"

    target_rule_txt = f"ATR × {atr_k:.2f} × √{horizon}" if use_atr_dynamic else f"Seuil fixe × √{horizon}"
    st.markdown(f"# {asset_name} <span style='font-size:1rem;color:#38bdf8;'>({price_quality['source']} • {tf_label})</span>", unsafe_allow_html=True)
    st.caption(f"Heure locale : **{now_local_time.strftime('%Y-%m-%d %H:%M')}** &bull; Dernière bougie : **{current_time.strftime('%Y-%m-%d %H:%M')}** "
               f"[**{candle_state}** • Écart : **{lag_minutes} min**] &bull; Prix : **{current_price:.4f}** ➔ Horizon indicatif : "
               f"**{target_future_time.strftime('%Y-%m-%d %H:%M')}** (+{horizon} bougies)")
    st.caption(f"**Cible conditionnelle** : Haussier (+1) si rendement +{horizon}b > **+{active_thresh * 100:.2f}%** | Baissier (−1) < **−{active_thresh * 100:.2f}%** | "
               f"Neutre (0) sinon (*{target_rule_txt}*) • **Fenêtre d'apprentissage** : `{data_train_able.index[0].strftime('%Y-%m-%d %H:%M')}` → "
               f"`{data_train_able.index[-1].strftime('%Y-%m-%d %H:%M')}` (**{len(X_train_live):,}** obs., ≈ **{max(1, len(X_train_live) // horizon):,}** indépendantes)")

    if candle_state == "BOUGIE EN FORMATION":
        st.info("**Bougie en formation** : l'observation courante est provisoire avant sa clôture.")
    elif candle_state == "DONNÉES PÉRIMÉES":
        st.warning("**Données périmées** : la dernière bougie disponible est trop ancienne par rapport à l'heure actuelle.")
    if macro_meta["status"] != "DATA_OK":
        st.info(f"**Macro {macro_meta['status']}** : {macro_meta['message']} Modèle entraîné sur {len(active_feature_cols)} variables (macro actives : {macro_active}).")

    cal_txt = "Active (Sigmoid)" if calibration_applied else ("Brute — calibration rejetée/impossible" if use_calibrated_probs else "Brute")
    st.markdown(f"""
    <div class="verdict-box" style="border-left-color:{verdict_color};">
        <div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:1px;color:#94a3b8;font-weight:700;">
            Synthèse Probabiliste Conditionnelle &amp; Gouvernance de Clôture (Seuil {conf_threshold * 100:.0f}% • Marge {margin_threshold * 100:.0f}%)</div>
        <div style="font-size:1.12rem;font-weight:800;color:{verdict_color};margin-top:4px;">{verdict_signal}</div>
        <div style="font-size:0.8rem;color:#64748b;margin-top:4px;">
            État Bougie : <b>{candle_state}</b> &bull; Régime Vol : <b>{vol_regime_now:.2f}x</b> &bull; Barrière : <b>±{active_thresh * 100:.2f}%</b> &bull;
            Volume : <b>{price_quality['volume_info']['nature']}</b> &bull; Calibration : <b>{cal_txt}</b> &bull;
            Manquants Train/Live : <b>{train_miss_pct:.2f}% / {latest_miss_pct:.2f}%</b></div>
    </div>""", unsafe_allow_html=True)
    st.caption(f"Décision de calibration : {live_cal['reason']}")

    header(f"Matrice de Probabilités Conditionnelles à la Barrière (Horizon +{horizon} bougie(s))")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="pro-card"><div class="card-title">Scénario Haussier (+1)</div><div class="card-value-bull">{p_bull:.1f}%</div>
            <div class="card-sub">Clôture +{horizon}b &gt; {current_price * (1 + active_thresh):.4f} (+{active_thresh * 100:.2f}%)</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="pro-card"><div class="card-title">Scénario Neutre (0)</div><div class="card-value-neut">{p_neut:.1f}%</div>
            <div class="card-sub">Zone ±{active_thresh * 100:.2f}% autour de {current_price:.4f}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="pro-card"><div class="card-title">Scénario Baissier (−1)</div><div class="card-value-bear">{p_bear:.1f}%</div>
            <div class="card-sub">Clôture +{horizon}b &lt; {current_price * (1 - active_thresh):.4f} (−{active_thresh * 100:.2f}%)</div></div>""", unsafe_allow_html=True)
    with c4:
        def _v(col):
            return float(current_candle[col].iloc[-1]) if (col in current_candle and pd.notna(current_candle[col].iloc[-1])) else np.nan
        cpi_now, pce_now = _v('CPI_YoY'), _v('Core_PCE')
        badge = "FRED PIT" if macro_active else "INDISPONIBLE"
        st.markdown(f"""<div class="pro-card"><div class="card-title">Macro Inflation ({badge})</div>
            <div class="card-value-info" style="font-size:1.6rem;">{f'{cpi_now:.1f}%' if pd.notna(cpi_now) else 'N/A'}
            <span style="font-size:1rem;color:#94a3b8;">| {f'{pce_now:.1f}%' if pd.notna(pce_now) else 'N/A'}</span></div>
            <div class="card-sub">CPI YoY | Core PCE (disponibilité décalée)</div></div>""", unsafe_allow_html=True)

    header("Structure Technique & Enveloppe Illustrative des Scénarios")
    st.caption("Illustration géométrique des barrières conditionnelles (±seuil) et de l'asymétrie probabiliste ; il ne s'agit pas d'une trajectoire prédite par régression.")
    plot_df = data_full_live.iloc[-150:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(x=plot_df.index, open=plot_df['Open'], high=plot_df['High'], low=plot_df['Low'], close=plot_df['Close'],
                                 name="Prix Historique", increasing_line_color='#10b981', decreasing_line_color='#ef4444'), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['MA_Fast'], name=f"MA {tf_config['ma_fast']}", line=dict(color='#38bdf8', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Upper'], name="BB Sup", line=dict(color='rgba(148,163,184,0.4)', width=1, dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Lower'], name="BB Inf", line=dict(color='rgba(148,163,184,0.4)', width=1, dash='dot'),
                             fill='tonexty', fillcolor='rgba(56,189,248,0.05)'), row=1, col=1)
    fut = [current_time + tf_config["delta"] * i for i in range(0, horizon + 1)]
    sq = [np.sqrt(i / horizon) for i in range(0, horizon + 1)]
    fig.add_trace(go.Scatter(x=fut, y=[current_price * (1 + active_thresh * s) for s in sq], name=f"Borne Haussière ({p_bull:.1f}%)", line=dict(color='#10b981', width=2, dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=fut, y=[current_price * (1 - active_thresh * s) for s in sq], name=f"Borne Baissière ({p_bear:.1f}%)", line=dict(color='#ef4444', width=2, dash='dash'),
                             fill='tonexty', fillcolor='rgba(56,189,248,0.08)'), row=1, col=1)
    asym = (p_bull - p_bear) / 100.0
    fig.add_trace(go.Scatter(x=fut, y=[current_price * (1 + asym * active_thresh * s) for s in sq], name="Barycentre Probabiliste", line=dict(color='#f59e0b', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['RSI'], name="RSI", line=dict(color='#a855f7', width=1.8)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239,68,68,0.5)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(16,185,129,0.5)", row=2, col=1)
    fig.update_layout(height=600, template="plotly_dark", paper_bgcolor="#0b0f19", plot_bgcolor="#111827", xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    show_plot(fig)
    st.markdown('<div class="disclaimer">Laboratoire de recherche statistique : une probabilité bien calibrée n\'est pas une garantie de résultat de marché.</div>', unsafe_allow_html=True)

# ==========================================================================================
# PAGE : MULTI-ASSET RESEARCH
# ==========================================================================================
elif page == P_MULTI:
    st.markdown("# Multi-Asset Research Dashboard")
    st.markdown("<p style='color:#94a3b8;'>Comparaison statistique des actifs en D1 : état de clôture, historique, ATR et volatilité annualisée (sans garantie de performance).</p>", unsafe_allow_html=True)
    selected_cat = st.selectbox("Sélectionner une classe d'actifs", list(ASSETS.keys()))
    if st.button("Lancer le diagnostic comparatif Multi-Actifs"):
        rows_ma = []
        with st.spinner(f"Analyse de {selected_cat}…"):
            for name_a, sym_a in ASSETS[selected_cat].items():
                df_a, q_a = fetch_data(sym_a, "1d", "5y", None, pd.Timedelta(days=1), category_name=selected_cat, native_min=1440)
                if not df_a.empty and len(df_a) > 30:
                    r_a = df_a['Close'].pct_change().dropna()
                    tr_a = pd.concat([df_a['High'] - df_a['Low'], (df_a['High'] - df_a['Close'].shift()).abs(), (df_a['Low'] - df_a['Close'].shift()).abs()], axis=1).max(axis=1)
                    rows_ma.append({"Instrument": name_a, "Ticker": sym_a, "État": q_a["candle_state"], "Bougies D1": len(df_a),
                                    "Dernière Date": q_a["last_timestamp"][:10], "Dernier Prix": round(float(df_a['Close'].iloc[-1]), 4),
                                    "ATR 14j (%)": round(float((tr_a.rolling(14).mean() / df_a['Close']).iloc[-1] * 100), 2),
                                    "Volatilité Ann. (%)": round(float(r_a.std() * np.sqrt(252) * 100), 2),
                                    "CAGR période (%)": round(float(((df_a['Close'].iloc[-1] / df_a['Close'].iloc[0]) ** (252 / len(df_a)) - 1) * 100), 2),
                                    "Gaps détectés": q_a["gaps"]["n_gaps"], "Empreinte données": q_a["fingerprint"]})
                else:
                    rows_ma.append({"Instrument": name_a, "Ticker": sym_a, "État": "DATA_UNAVAILABLE", "Bougies D1": 0})
        show_df(pd.DataFrame(rows_ma))


# ==========================================================================================
# PAGE : DATA QUALITY CENTER
# ==========================================================================================
elif page == P_DQ:
    st.markdown("# Data Quality Center")
    st.markdown("<p style='color:#94a3b8;'>Fraîcheur, complétude, calendrier, volume et disponibilité des sources — chaque porte de contrôle est explicite.</p>", unsafe_allow_html=True)
    pq, ra = price_quality, price_quality["resample_audit"]

    gates = []
    gates.append(("Flux de prix", "ok" if pq["status"] == "DATA_OK" else "bad", f"{pq['clean_rows']} / {pq['raw_rows']} lignes • source : {pq['source']}"))
    cs = pq["candle_state"]
    gates.append(("Fraîcheur / état de la dernière bougie", "ok" if cs == "BOUGIE CLÔTURÉE" else ("warn" if cs == "BOUGIE EN FORMATION" else "bad"), f"{cs} • écart {pq['lag_minutes']} min"))
    gates.append(("Doublons", "ok" if pq["duplicates_removed"] == 0 else "warn", f"{pq['duplicates_removed']} supprimé(s)"))
    gates.append(("Valeurs OHLC manquantes", "ok" if pq["missing_values"] == 0 else "bad", f"{pq['missing_values']}"))
    g = pq["gaps"]
    gates.append(("Interruptions inattendues (hors week-end)", "ok" if g["n_gaps"] == 0 else "warn", f"{g['n_gaps']} • plus long : {g['largest']}"))
    if ra.get("applied"):
        miss = ra["missing_real_empty"] + ra["partial_removed"] + ra["atypical_day_removed"]
        gates.append(("Calendrier H2/H4 — bins exclus", "ok" if ra["bins_total"] and miss / max(1, ra["bins_total"]) < 0.03 else "warn",
                      f"{miss} exclus sur {ra['bins_total']} (manquants réels {ra['missing_real_empty']} • partiels {ra['partial_removed']} • jours atypiques {ra['atypical_day_removed']})"))
    gates.append(("Volume", "ok" if pq["volume_info"]["available"] else "warn", f"{pq['volume_info']['nature']} — {pq['volume_info']['note']}"))
    gates.append(("Macro FRED", {"DATA_OK": "ok", "PARTIAL": "warn", "DATA_UNAVAILABLE": "bad"}[macro_meta["status"]], f"{macro_meta['status']} • {len(macro_meta['usable_cols'])}/{len(MACRO_FEATURE_COLS)} variables utilisables"))
    gates.append(("Point-in-time macro", "warn", "Délais fixes (approximation) — vintages ALFRED non reconstruits"))
    n_ok = sum(1 for _, t, _ in gates if t == "ok")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portes de contrôle OK", f"{n_ok}/{len(gates)}")
    c2.metric("Dernière bougie", pq["last_timestamp"])
    c3.metric("Première bougie", pq["first_timestamp"])
    c4.metric("Empreinte des données", pq["fingerprint"])
    header("Portes de contrôle")
    colr = {"ok": "#10b981", "warn": "#f59e0b", "bad": "#ef4444"}
    for name, tone, detail in gates:
        st.markdown(f'<div class="gate" style="border-left-color:{colr[tone]};"><b>{_html.escape(name)}</b> &nbsp; {pill({"ok": "OK", "warn": "ATTENTION", "bad": "BLOQUANT"}[tone], tone)}'
                    f'<div style="color:#94a3b8;font-size:0.82rem;margin-top:3px;">{_html.escape(str(detail))}</div></div>', unsafe_allow_html=True)

    header("Calendrier de séance & rééchantillonnage")
    if ra.get("applied"):
        st.caption(f"Mode : **{ra['mode']}** • règle `{ra['rule']}` • {ra['bins_kept']} bins conservés / {ra['bins_total']}.")
        cc = st.columns(5)
        cc[0].metric("Fermeture week-end", ra["closed_weekend"]); cc[1].metric("Jour sans cotation", ra["closed_no_session_day"])
        cc[2].metric("Fermeture intra-journalière", ra["closed_intraday"]); cc[3].metric("Manquants réels", ra["missing_real_empty"])
        cc[4].metric("Partiels / atypiques", f"{ra['partial_removed']} / {ra['atypical_day_removed']}")
        if ra.get("template_days"):
            st.caption(f"Séances apprises : {ra['template_signatures']} signature(s) typique(s) sur {ra['template_days']} jours de cotation ({ra['template_typical_days']} jours typiques).")
        if ra["excluded_sample"]:
            with st.expander("Échantillon de bins exclus"):
                show_df(pd.DataFrame(ra["excluded_sample"]))
        st.caption("Une fermeture normale (week-end, hors séance) n'est jamais comptée comme donnée manquante ; un bin n'est valide que si TOUTES les bougies habituellement présentes ce jour-là le sont. "
                   "Limite : le calendrier est appris sur l'historique, pas lu dans un calendrier officiel des jours fériés.")
    else:
        st.info("Timeframe natif : aucun rééchantillonnage appliqué.")
    if len(g["table"]):
        with st.expander("Interruptions détectées"):
            show_df(g["table"])

    header("Disponibilité macro (FRED) & cohérence des fréquences")
    show_df(macro_meta["freq_table"])
    st.caption("Disponibilité = fin de la période de référence + délai de publication. Les révisions historiques ne sont pas reconstruites (ALFRED non utilisé) : l'étude reste « quasi point-in-time ».")

    header("Auto-tests du moteur")
    if st.button("Lancer les auto-tests (causalité, purge, point-in-time, calibration, calendrier)"):
        with st.spinner("Exécution…"):
            show_df(run_self_tests())

# ==========================================================================================
# PAGE : PROBABILITY CALIBRATION LAB
# ==========================================================================================
elif page == P_CAL:
    st.markdown("# Probability Calibration Lab")
    audit = get_audit()
    st.caption(f"Train `{audit['train_period']}` • Val `{audit['val_period']}` • Test `{audit['test_period']}` — purges calculées sur les horodatages réels des cibles.")
    y_val, y_test = audit["y_val"], audit["y_test"]
    proto = audit["target_proto"]

    header("1. Décision de calibration (par modèle)")
    rows = []
    for name in make_base_models():
        inf = audit["cal_infos"].get((proto, name), {})
        rows.append({"Modèle": name, "Demandée": "Oui" if inf.get("requested") else "Non", "Appliquée": "✅ Oui" if inf.get("applied") else "↩️ Non (brut)",
                     "N ajustement": inf.get("n_fit"), "N calibration": inf.get("n_cal"), "N contrôle indép.": inf.get("n_chk"),
                     "Classes en calibration (−1/0/+1)": "/".join(str(inf.get("cal_class_counts", {}).get(c, 0)) for c in (-1, 0, 1)),
                     "Log-Loss brut→cal (contrôle)": (f"{inf['raw']['log_loss']:.4f} → {inf['cal']['log_loss']:.4f}" if inf.get("raw") else "—"),
                     "Brier brut→cal (contrôle)": (f"{inf['raw']['brier']:.4f} → {inf['cal']['brier']:.4f}" if inf.get("raw") else "—"),
                     "Motif": inf.get("reason", "")})
    show_df(pd.DataFrame(rows))
    st.caption("Règle : la calibration n'est retenue que si Log-Loss ET Brier s'améliorent sur un segment de contrôle indépendant (postérieur à la calibration, purgé). Sinon le modèle brut est conservé et le résultat l'indique.")

    header("2. Brut vs calibré — validation et test")
    comp = []
    for name in make_base_models():
        for proto_name in ("Brut", "Calibré (décision auto)"):
            if (proto_name, name) not in audit["probs_test"]:
                continue
            for seg_name, yy, pp in (("Validation", y_val, audit["probs_val"][(proto_name, name)]), ("Test", y_test, audit["probs_test"][(proto_name, name)])):
                m = prob_metrics(yy, pp)
                comp.append({"Modèle": name, "Protocole": proto_name, "Segment": seg_name, "Log-Loss": m["log_loss"], "Brier": m["brier"], "ECE": m["ece"]})
    comp_df = pd.DataFrame(comp)
    show_df(comp_df.round(4))
    if comp_df["Protocole"].nunique() > 1:
        metric = st.radio("Métrique", ["Log-Loss", "Brier", "ECE"], horizontal=True)
        figc = go.Figure()
        for proto_name, col in (("Brut", "#94a3b8"), ("Calibré (décision auto)", "#10b981")):
            sub = comp_df[(comp_df["Protocole"] == proto_name) & (comp_df["Segment"] == "Test")]
            figc.add_trace(go.Bar(x=sub["Modèle"], y=sub[metric], name=proto_name, marker_color=col))
        show_plot(theme_fig(figc, 340, f"{metric} sur le Test (plus bas = meilleur)"))

    header("3. Courbes de fiabilité (Test)")
    model_sel = st.selectbox("Modèle", list(make_base_models().keys()), index=list(make_base_models()).index(audit["best_model_name"]))
    yb = label_binarize(y_test, classes=[-1, 0, 1])
    cols = st.columns(3)
    for i, cls in enumerate(CLASSES):
        with cols[i]:
            f = go.Figure()
            f.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color="gray"))
            for proto_name, dash in (("Brut", "dot"), ("Calibré (décision auto)", "solid")):
                if (proto_name, model_sel) in audit["probs_test"] and len(np.unique(yb[:, i])) == 2:
                    pt, pp = calibration_curve(yb[:, i], audit["probs_test"][(proto_name, model_sel)][:, i], n_bins=6, strategy="quantile")
                    f.add_trace(go.Scatter(x=pp, y=pt, mode="lines+markers", name=proto_name, line=dict(color=CLASS_COLORS[int(cls)], dash=dash)))
            f.update_layout(xaxis_title="Prob. prédite", yaxis_title="Fréquence observée")
            show_plot(theme_fig(f, 330, CLASS_LABELS[int(cls)]))
    st.caption("Ligne pointillée = brut, pleine = calibré ; si la calibration a été rejetée, les deux courbes sont identiques.")

    header(f"4. Validation de la confiance par tranches — {audit['best_model_name']} (Test)")
    show_df(audit["conf_bins_df"])

# ==========================================================================================
# PAGE : EXPLAINABILITY CENTER
# ==========================================================================================
elif page == P_XAI:
    st.markdown("# Explainability Center")
    audit = get_audit()
    if not audit["perm"]:
        st.warning("Importance par permutation indisponible.")
        st.stop()
    name = st.selectbox("Modèle", list(audit["perm"].keys()), index=list(audit["perm"].keys()).index(audit["best_model_name"]) if audit["best_model_name"] in audit["perm"] else 0)
    pdf = audit["perm"][name].sort_values("Importance_LogLoss")
    header("1. Importance par permutation (perte de Log-Loss sur le Test purgé)")
    fam_col = {"01": "#38bdf8", "02": "#818cf8", "03": "#10b981", "04": "#f59e0b"}
    figi = go.Figure(go.Bar(x=pdf["Importance_LogLoss"], y=pdf["Variable"], orientation="h",
                            error_x=dict(type="data", array=pdf["Std"], color="#64748b"),
                            marker_color=[fam_col.get(f[:2], "#94a3b8") for f in pdf["Famille"]], text=pdf["Famille"], textposition="auto"))
    show_plot(theme_fig(figi, 520, "Valeur positive = la variable aide ; ≈ 0 ou < 0 = aucun apport démontré"))
    pdf2 = pdf.assign(Significative=np.where(pdf["Importance_LogLoss"] - 2 * pdf["Std"] > 0, "✅ > 2σ", "— non démontrée"))
    show_df(pdf2.sort_values("Importance_LogLoss", ascending=False).round(5))

    header("2. Apport par famille de variables")
    fam = pdf.groupby("Famille")["Importance_LogLoss"].sum().sort_values()
    show_plot(theme_fig(go.Figure(go.Bar(x=fam.values, y=fam.index, orientation="h", marker_color="#38bdf8")), 300))
    st.caption("Les variables corrélées se partagent l'importance (la permutation d'une seule est compensée par les autres) : lire les familles plutôt que des variables isolées. "
               "Une importance n'est pas une causalité.")

    header("3. SHAP (optionnel)")
    try:
        import shap  # noqa
        have_shap = True
    except Exception:
        have_shap = False
    if not have_shap:
        st.info("Installez `shap` (`pip install shap`) pour activer cette section. Calcul sur la Random Forest brute, échantillon du Test.")
    elif st.button("Calculer SHAP (Random Forest, ≤ 300 obs. du Test)"):
        with st.spinner("Calcul SHAP…"):
            import shap
            rf = audit["models"][("Brut", "Random Forest")]
            Xs = audit["X_test"].tail(300)
            sv = shap.TreeExplainer(rf).shap_values(Xs)
            arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
            imp = np.abs(arr).mean(axis=(0, 2)) if arr.ndim == 3 else np.abs(arr).mean(axis=0)
            sdf = pd.DataFrame({"Variable": Xs.columns, "Mean |SHAP|": imp}).sort_values("Mean |SHAP|")
            show_plot(theme_fig(go.Figure(go.Bar(x=sdf["Mean |SHAP|"], y=sdf["Variable"], orientation="h", marker_color="#a855f7")), 500, "Importance moyenne |SHAP| (toutes classes)"))

# ==========================================================================================
# PAGE : MODEL MONITORING CENTER
# ==========================================================================================
elif page == P_MON:
    st.markdown("# Model Monitoring Center")
    audit = get_audit()
    cdf, dg, dw = audit["concept_df"], audit["drift_global"], audit["drift_windows"]

    header("Alertes de qualité")
    alerts = []
    if price_quality["candle_state"] != "BOUGIE CLÔTURÉE":
        alerts.append(("warn", f"Dernière bougie : {price_quality['candle_state']}"))
    if macro_meta["status"] != "DATA_OK":
        alerts.append(("warn", f"Macro {macro_meta['status']}"))
    n_rupt = int((dg["Diagnostic"] == "RUPTURE DE RÉGIME").sum())
    n_mod = int((dg["Diagnostic"] == "DÉRIVE MODÉRÉE").sum())
    if n_rupt:
        alerts.append(("bad", f"{n_rupt} variable(s) en rupture de régime (PSI/|Z| élevés ET KS significatif)"))
    if n_mod:
        alerts.append(("warn", f"{n_mod} variable(s) en dérive modérée"))
    neff = audit["target_doc"].get("n_effective", 0)
    if neff < 300:
        alerts.append(("warn", f"Échantillon effectif faible (≈ {neff} observations indépendantes pour h={horizon}) : résultats peu précis."))
    inf = audit["cal_infos"].get((audit["target_proto"], audit["best_model_name"]), {})
    if inf.get("requested") and not inf.get("applied"):
        alerts.append(("info", "Calibration rejetée : probabilités brutes utilisées."))
    if not cdf.empty:
        sub = cdf[cdf["Modèle"] == audit["best_model_name"]]
        if len(sub) and sub["Balanced Acc. (%)"].min() < 100 / 3:
            alerts.append(("warn", "Au moins un bloc walk-forward sous le hasard (33,3 % de précision équilibrée)."))
    if not alerts:
        st.success("Aucune alerte.")
    for tone, msg in alerts:
        st.markdown(f'<div class="gate" style="border-left-color:{ {"warn": "#f59e0b", "bad": "#ef4444", "info": "#38bdf8"}[tone] };">{pill({"warn": "ATTENTION", "bad": "CRITIQUE", "info": "INFO"}[tone], tone)} &nbsp;{_html.escape(msg)}</div>', unsafe_allow_html=True)

    header("Concept / Performance Drift — avec effectifs et IC95 (bootstrap par blocs de longueur h)")
    if cdf.empty:
        st.info("Walk-forward indisponible (historique trop court).")
    else:
        mname = st.selectbox("Modèle", sorted(cdf["Modèle"].unique()), index=sorted(cdf["Modèle"].unique()).index(audit["best_model_name"]) if audit["best_model_name"] in set(cdf["Modèle"]) else 0)
        sub = cdf[cdf["Modèle"] == mname].copy()
        ref = sub["Balanced Acc. (%)"].mean()
        def _flag(r):
            if r["N effectif (≈N/h)"] < 10 or r["N"] < SCI["min_obs_fold"]:
                return "Non concluant (effectif)"
            if r["IC95 haut (%)"] < ref:
                return "Baisse significative"
            if r["IC95 bas (%)"] > ref:
                return "Hausse significative"
            return "Stable (IC contient la moyenne)"
        sub["Lecture"] = sub.apply(_flag, axis=1)
        figm = go.Figure()
        figm.add_trace(go.Scatter(x=sub["Bloc"], y=sub["Balanced Acc. (%)"], mode="lines+markers", name="Balanced Acc.", line=dict(color="#38bdf8", width=3),
                                  error_y=dict(type="data", symmetric=False, array=sub["IC95 haut (%)"] - sub["Balanced Acc. (%)"], arrayminus=sub["Balanced Acc. (%)"] - sub["IC95 bas (%)"], color="#64748b")))
        figm.add_hline(y=100 / 3, line_dash="dash", line_color="#ef4444", annotation_text="Hasard (33,3 %)")
        figm.add_hline(y=ref, line_dash="dot", line_color="#10b981", annotation_text="Moyenne des blocs")
        show_plot(theme_fig(figm, 360, f"{mname} — précision équilibrée par bloc (barres = IC95)"))
        show_df(sub)
        st.caption("Une variation entre blocs n'est interprétée comme une rupture que si son IC exclut la moyenne ET si l'effectif effectif est suffisant. Les cibles se chevauchant sur h bougies, N effectif ≈ N/h.")

    header("Data Drift — Train vs Test (valeurs brutes, avec effectifs et p-value KS)")
    cnt = dg["Diagnostic"].value_counts()
    cc = st.columns(4)
    for i, k in enumerate(["STABLE", "DÉRIVE MODÉRÉE", "RUPTURE DE RÉGIME", "EFFECTIF INSUFFISANT"]):
        cc[i].metric(k.title(), int(cnt.get(k, 0)))
    show_df(dg.sort_values("PSI", ascending=False, na_position="last"))

    header("PSI par fenêtres temporelles successives (référence = Train)")
    mat = dw.set_index("Variable")
    figh = go.Figure(go.Heatmap(z=mat.values, x=list(mat.columns), y=list(mat.index), colorscale=[[0, "#10b981"], [0.4, "#f59e0b"], [1, "#ef4444"]], zmin=0, zmax=0.4,
                                colorbar=dict(title="PSI")))
    show_plot(theme_fig(figh, 520, "PSI < 0,10 stable • 0,10–0,25 modéré • > 0,25 rupture (cases vides = effectif insuffisant)"))

# ==========================================================================================
# PAGE : RESEARCH COMPARISON CENTER
# ==========================================================================================
elif page == P_RES:
    st.markdown("# ⚖️ Research Comparison Center")
    audit = get_audit()
    dfa = audit["df_audit"]
    proto = audit["target_proto"]

    header("1. Classement multi-critères (protocole " + proto + ")")
    sub = dfa[dfa["Protocole"] == proto].copy()
    sub["Rang Log-Loss"] = sub["Test Log-Loss"].rank()
    sub["Rang Brier"] = sub["Brier Score"].rank()
    sub["Rang BalAcc"] = sub["Balanced Acc."].rank(ascending=False)
    sub["Rang ECE"] = sub["ECE"].rank()
    sub["Rang moyen"] = sub[["Rang Log-Loss", "Rang Brier", "Rang BalAcc", "Rang ECE"]].mean(axis=1)
    disp = sub[["Modèle IA", "Calibration appliquée", "Val Log-Loss", "Test Log-Loss", "Brier Score", "ECE", "Balanced Acc.", "BalAcc IC95 bas", "BalAcc IC95 haut", "Macro-F1", "Rang moyen"]].sort_values("Rang moyen")
    show_df(disp.round(4))
    st.caption("Si les IC95 de la précision équilibrée de deux modèles se recouvrent, leur écart n'est pas démontré. La sélection du meilleur modèle se fait sur la Log-Loss de VALIDATION ; le Test n'est pas utilisé pour choisir.")

    header("2. Modèles × périodes (précision équilibrée, %)")
    mat_rows = {}
    for name in make_base_models():
        r = {}
        pv, pt = audit["probs_val"][(proto, name)], audit["probs_test"][(proto, name)]
        r["Validation"] = balanced_accuracy_score(audit["y_val"], CLASSES[np.argmax(pv, axis=1)]) * 100
        r["Test"] = balanced_accuracy_score(audit["y_test"], CLASSES[np.argmax(pt, axis=1)]) * 100
        for _, row in audit["concept_df"][audit["concept_df"]["Modèle"] == name].iterrows():
            r[row["Bloc"]] = row["Balanced Acc. (%)"]
        mat_rows[name] = r
    mat = pd.DataFrame(mat_rows).T
    fig = go.Figure(go.Heatmap(z=mat.values, x=list(mat.columns), y=list(mat.index), colorscale="RdYlGn", zmid=100 / 3, text=np.round(mat.values, 1), texttemplate="%{text}"))
    show_plot(theme_fig(fig, 320, "Vert > hasard (33,3 %) • rouge < hasard"))

    header("3. Reproductibilité — enregistrer / comparer des expériences")
    live_inf = {"applied": None, "reason": ""}
    rec = build_experiment_record(param_dict, price_quality["fingerprint"], audit, audit["cal_infos"].get((proto, audit["best_model_name"]), live_inf))
    st.caption(f"Expérience courante : `{rec['run_id']}` • empreinte données `{rec['data_fingerprint']}` • versions : {rec['versions']}")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Enregistrer cette expérience"):
            ok = save_experiment(rec)
            st.success("Enregistrée" + (" (runs/experiments.jsonl)." if ok else " (session uniquement)."))
    with c2:
        st.download_button("Télécharger l'expérience (JSON)", data=json.dumps(rec, ensure_ascii=False, indent=2, default=str), file_name=f"bk16_{rec['run_id']}.json", mime="application/json")
    exps = load_experiments()
    if exps:
        tbl = pd.DataFrame([{"Run": e["run_id"], "Date": e["timestamp"], "Actif": e["params"]["ticker"], "TF": e["params"]["timeframe"], "h": e["params"]["horizon"],
                             "Modèle": e["best_model"], "Bal.Acc.": e["metrics"]["Balanced Acc."], "Log-Loss": e["metrics"]["Test Log-Loss"], "Brier": e["metrics"]["Brier Score"],
                             "Empreinte": e["data_fingerprint"]} for e in exps])
        show_df(tbl.round(4))
        pick = st.multiselect("Comparer (2 expériences)", [e["run_id"] for e in exps], max_selections=2)
        if len(pick) == 2:
            a, b = [next(e for e in exps if e["run_id"] == p) for p in pick]
            keys = sorted(set(a["metrics"]) | set(b["metrics"]))
            show_df(pd.DataFrame({"Métrique": keys, pick[0]: [a["metrics"].get(k) for k in keys], pick[1]: [b["metrics"].get(k) for k in keys]}).round(4))
            diff = {k: (a["params"].get(k), b["params"].get(k)) for k in set(a["params"]) | set(b["params"]) if a["params"].get(k) != b["params"].get(k)}
            st.caption("Paramètres différents : " + (json.dumps(diff, default=str, ensure_ascii=False) if diff else "aucun"))
    else:
        st.info("Aucune expérience enregistrée.")

# ==========================================================================================
# PAGE : AUDIT & INTÉGRITÉ SCIENTIFIQUE
# ==========================================================================================
elif page == P_AUDIT:
    st.markdown("# Audit & Intégrité Scientifique")
    audit = get_audit()
    doc = audit["target_doc"]

    header("1. Documentation des cibles")
    c = st.columns(4)
    c[0].metric("Observations étiquetées", f"{doc['n']:,}")
    c[1].metric("N effectif ≈ N/h", f"{doc['n_effective']:,}")
    c[2].metric("Chevauchement des cibles", f"{doc['overlap_ratio'] * 100:.0f}%")
    c[3].metric("Horizon h", f"{doc['horizon']} bougies")
    st.caption(f"Première observation `{doc['first_feature_time']}` → cible finissant `{doc['first_target_end']}` • Dernière observation `{doc['last_feature_time']}` → cible finissant `{doc['last_target_end']}` • "
               f"Répartition des classes : " + " | ".join(f"{CLASS_LABELS[k]} {v * 100:.1f}%" for k, v in doc["class_dist"].items()))
    header("2. Vérification de la purge sur intervalles réels")
    show_df(audit["seg_check"])
    st.caption(f"Une observation d'entraînement n'est conservée que si l'horodatage de FIN de sa cible précède le début du segment suivant. Tailles : {audit['seg_sizes']}.")

    header("3. Comparatif équitable — modèles bruts vs calibrés (décision automatique)")
    dd = audit["df_audit"].copy()
    for cpct in ["Test Accuracy", "Balanced Acc.", "BalAcc IC95 bas", "BalAcc IC95 haut", "ECE"]:
        dd[cpct] = (dd[cpct] * 100).map("{:.2f}%".format)
    for cfl in ["Val Log-Loss", "Val Brier", "Macro-F1", "Test Log-Loss", "Brier Score"]:
        dd[cfl] = dd[cfl].map("{:.4f}".format)
    show_df(dd)
    st.caption(f"Périmètre Test : `{audit['test_period']}` • manquants imputés sur Test : {audit['test_miss_pct']:.2f}% • Meilleur modèle (Log-Loss de validation) : **{audit['best_model_name']}**.")

    header(f"4. Validation de la confiance par tranches — {audit['best_model_name']}")
    show_df(audit["conf_bins_df"])
    header("5. Walk-forward purgé")
    if not audit["wf_df"].empty:
        show_df(audit["wf_df"])

    header("6. Courbes ROC (Test)")
    y_test = audit["y_test"]
    yb = label_binarize(y_test, classes=[-1, 0, 1])
    score = audit["probs_test"][audit["best_key"]]
    fr = go.Figure()
    fr.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color="gray"))
    for i, cls in enumerate(CLASSES):
        if len(np.unique(yb[:, i])) == 2:
            fpr, tpr, _ = roc_curve(yb[:, i], score[:, i])
            fr.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{CLASS_LABELS[int(cls)]} (AUC={auc(fpr, tpr):.2f})", line=dict(color=CLASS_COLORS[int(cls)], width=2.5)))
    show_plot(theme_fig(fr, 380, "ROC par classe (un-contre-tous)"))
    st.caption("Mise à jour de journal : toutes les opérations d'authentification et d'enregistrement sont tracées dans `logs/bk16_lab.log`.")

# ==========================================================================================
# PAGE : À PROPOS & MÉTHODOLOGIE
# ==========================================================================================
elif page == P_ABOUT:
    st.markdown(f"# BK16 Market Intelligence Lab — Quant {APP_VERSION}")
    st.markdown("<p style='color:#94a3b8;'>Laboratoire de recherche probabiliste sous contraintes de causalité temporelle, de calibration vérifiée et de mesure d'incertitude.</p>", unsafe_allow_html=True)
    tabs = st.tabs(["Registre des variables", "Méthodologie V4.2", "Limites connues", "Feuille de route"])
    with tabs[0]:
        show_df(pd.DataFrame([{"Variable": k, "Famille": v["family"], "Fréquence": v["freq"], "Source": v["source"], "Définition": v["desc"]} for k, v in VARIABLE_REGISTRY.items()]))
    with tabs[1]:
        st.markdown("""
- **Cibles** : `Target(t)` dépend du rendement t → t+h ; `Target_End(t)` = horodatage réel de la bougie t+h.
- **Purge** : une observation d'entraînement n'est gardée que si `Target_End < début du segment suivant` (Train/Val/Test et chaque bloc walk-forward).
- **Imputation** : médianes apprises sur le Train uniquement ; colonnes sans aucune valeur réelle exclues (jamais de valeur fictive).
- **Calibration** : segments FIT | CALIBRATION | CONTRÔLE ; retenue seulement si Log-Loss **et** Brier s'améliorent sur le contrôle ; sinon retour explicite au brut.
- **Calendrier H2/H4** : créneaux attendus appris par actif et jour de semaine ; un bin n'est valide que complet ; fermetures normales distinguées des trous.
- **Macro** : disponibilité = fin de période + délai (mensuelles) ou date + délai (quotidiennes) ; fréquences vérifiées.
- **Incertitude** : IC95 par bootstrap en blocs de longueur h ; N effectif ≈ N/h ; diagnostics de dérive soumis à un effectif minimum et au test KS.
- **Reproductibilité** : empreinte SHA-256 des données, versions, graines, paramètres et périodes enregistrés par expérience.""")
    with tabs[2]:
        st.markdown("""
- Pas de vintages ALFRED : les révisions historiques de la macro ne sont pas reconstruites (délais fixes = approximations).
- Le calendrier de séance est appris sur l'historique, pas lu dans un calendrier officiel (jours fériés).
- Données Yahoo Finance : limites d'historique intraday, volumes de ticks FX/CFD, futures vs spot (GC=F ≠ XAUUSD spot).
- Le verrouillage et le mot de passe protègent l'accès à l'application ; ce n'est pas un système d'authentification pour un déploiement public (utiliser un proxy d'identité / SSO).
- Une probabilité calibrée ou une bonne métrique historique ne garantit aucun résultat de trading.""")
    with tabs[3]:
        st.markdown("""
- **V4.2** — Scientific Integrity
- **V4.3** — Architecture : séparation en modules (`config/`, `data/`, `features/`, `models/`, `monitoring/`, `dashboard/`, `security/`) + tests pytest
- **V4.4** — Institutional Design : thèmes, exports PDF des rapports
- **V5.0** — Quality Assurance : documentation complète, intégration continue, déploiement vérifié""")
    st.caption("Lancer les auto-tests : `python bk16_market_lab.py --selftest`")
