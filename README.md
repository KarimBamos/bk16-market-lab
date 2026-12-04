<div align="center">

# 🏛️ BK16 Market Intelligence Lab | Pro Terminal
### Moteur Quantitatif d'Analyse Multi-Actifs & Modélisation Probabiliste sans Fuite Temporelle (v3.0)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Terminal_Pro-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Purged_CV-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Quantitative Finance](https://img.shields.io/badge/Domain-Quantitative_Research-10B981?style=for-the-badge)]()

*Une plateforme de recherche quantitative institutionnelle combinant ingénierie de caractéristiques techniques, données macroéconomiques causales (FRED), validation croisée purgée et calibration probabiliste.*

</div>

---

## 📋 Table des Matières

1. [Vue d'ensemble & Philosophie](#-vue-densemble--philosophie)
2. [Architecture Technique & Pipeline](#-architecture-technique--pipeline)
3. [Univers d'Investissement & Résilience des Flux](#-univers-dinvestissement--résilience-des-flux)
4. [Ingénierie des Variables (Taxonomie en 5 Familles)](#-ingénierie-des-variables-taxonomie-en-5-familles)
5. [Protocole Scientifique Anti-Fuite (Leak-Free)](#-protocole-scientifique-anti-fuite-leak-free)
6. [Modules Fonctionnels du Terminal](#-modules-fonctionnels-du-terminal)
7. [Installation & Démarrage Rapide](#-installation--démarrage-rapide)
8. [Configuration & Sécurité](#-configuration--sécurité)
9. [Structure du Projet](#-structure-du-projet)
10. [Avertissement Réglementaire (Disclaimer)](#-avertissement-réglementaire-disclaimer)

---

## 🎯 Vue d'ensemble & Philosophie

**BK16 Market Intelligence Lab** est un environnement d'aide à la recherche quantitative conçu pour estimer les probabilités conditionnelles de régimes de marché futurs (**Haussier `+1`**, **Neutre `0`**, **Baissier `-1`**) sur un horizon paramétrable de $h$ bougies.

Contrairement aux approches naïves de *Machine Learning* financier qui souffrent de surapprentissage (*overfitting*) et de fuite de données (*data leakage*), cette architecture repose sur quatre piliers institutionnels :

* **Causalité stricte** : Aucune opération rétroactive (`bfill`) et prise en compte des délais réels de publication macroéconomique.
* **Barrières adaptatives à la volatilité** : Définition dynamique des cibles via l'ATR normalisé ($\pm k \cdot \text{ATR}_t \cdot \sqrt{h}$).
* **Validation temporelle purgée** : Séparation chronologique stricte avec zones de purge de $h$ périodes pour éliminer tout chevauchement d'étiquettes.
* **Calibration probabiliste** : Transformation des scores bruts en probabilités fiables via régression sigmoïde (Platt Scaling) évaluée par *Log-Loss* et *Score de Brier*.

---

## 🏗️ Architecture Technique & Pipeline

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        1. COLLECTE & SYNCHRONISATION                        │
│  • Yahoo Finance (OHLCV Multi-TF) + Fallback automatique Gold (XAUUSD→GC=F) │
│  • FRED API (Séries quotidiennes & mensuelles en fréquence native)          │
│  • Normalisation horaire stricte vers Africa/Ouagadougou (GMT)              │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     2. FEATURE ENGINEERING CAUSAL (SANS BFILL)              │
│  • Famille 01 : Market Data (Returns, OBV)                                  │
│  • Famille 02 : Technical Stats (MA, RSI, Bollinger, MACD, ATR)             │
│  • Famille 03 : Macro FRED (Taux, Spreads, VIX, CPI/PPI/PCE YoY, NFP)       │
│  • Famille 04 : Market Regimes (Normalisation par volatilité & Vol_Regime)  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  3. VALIDATION PURGÉE & CALIBRATION SIGMOID                 │
│  [ Train (65%) ] ──(Purge -h)──▶ [ Val (15%) ] ──(Purge -h)──▶ [ Test (20%)]│
│  • HistGradientBoostingClassifier + CalibratedClassifierCV (Chronologique)  │
│  • Audit : Walk-Forward Purgé, Brier Score par classe, ROC, Drift Monitor   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     4. TERMINAL DÉCISIONNEL & GOUVERNANCE                   │
│  • Filtre de conviction (Seuil de probabilité + Marge vs 2e scénario)       │
│  • Enveloppe visuelle de volatilité & Data Quality Monitor en temps réel    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🌍 Univers d'Investissement & Résilience des Flux

Le terminal couvre **4 classes d'actifs** sur **10 unités de temps** (du scalping `M5` à l'horizon annuel `Y1`) :

| Classe d'Actifs | Instruments Disponibles | Gestion de Résilience & Horodatage |
| :--- | :--- | :--- |
| **Forex (Devises)** | `EUR/USD`, `GBP/USD`, `USD/JPY`, `USD/CHF`, `AUD/USD`, `USD/CAD`, `EUR/JPY`, `GOLD(AUUUSD)` | Conversion horaire explicite `GMT`. Repli automatique de `XAUUSD=X` vers `GC=F` en cas de latence $> 15\text{ min}$. |
| **Cryptomonnaies** | `BTC/USD`, `ETH/USD`, `SOL/USD`, `XRP/USD` | Cotation continue $24/7$ avec détection de clôture de bougie en temps réel. |
| **Indices Boursiers** | `Nasdaq 100`, `S&P 500`, `Dow Jones 30`, `DAX 40`, `CAC 40` | Filtrage des doublons d'index et contrôle d'intégrité des séances. |
| **Matières Premières** | `Or (GC=F)`, `Argent (SI=F)`, `Pétrole WTI (CL=F)`, `Gaz Naturel (NG=F)` | Synchronisation multi-horizontale et calcul de volatilité annualisée. |

---

## 🧬 Ingénierie des Variables (Taxonomie en 5 Familles)

Le moteur exploite **22 variables explicatives** réparties en familles fonctionnelles documentées dans le registre interne (`VARIABLE_REGISTRY`) :

### 01 — Market Data (Flux Natifs)
* `Returns` : Rendement arithmétique d'une bougie à l'autre.
* `OBV` : *On-Balance Volume* cumulé mesurant la pression nette acheteuse/vendeuse.

### 02 — Technical Statistics (Indicateurs Stationnarisés)
* `Dist_MA_Fast` / `Dist_MA_Slow` : Écart relatif normalisé entre le prix de clôture et les moyennes mobiles.
* `RSI` : Oscillateur de momentum (période adaptative 14 ou 6 selon le timeframe).
* `BB_Width` & `BB_Pos` : Largeur relative des bandes de Bollinger et position normalisée dans le canal $[0, 1]$.
* `MACD` : Convergence/divergence des moyennes exponentielles normalisée par le prix.
* `ATR` : *Average True Range* normalisé mesurant la volatilité réelle relative.

### 03 — Macroeconomic Data (Réserve Fédérale — FRED)
* **Taux & Courbe** : `Fed_Rate` (`FEDFUNDS`), `Yield_10Y` (`DGS10`), `Yield_Spread` (`DGS10 - FEDFUNDS`).
* **Stress de Marché** : `VIX_Level` (`VIXCLS`) et `VIX_Momentum`.
* **Inflation & Emploi** : `CPI_YoY` (`CPIAUCSL`), `PPI_YoY` (`PPIACO`), `Core_PCE` (`PCEPI`), `NFP_Change` (`PAYEMS`).
> **Note méthodologique** : Les variations annuelles (*YoY*) et mensuelles (*Diff*) sont calculées sur la fréquence mensuelle **native** avant toute réindexation, avec un **décalage conservateur de publication de +15 jours** et un alignement strictement causal (`ffill`).

### 04 — Market Regimes & Interactions
* `Ret_Vol_Norm` : Rendement instantané normalisé par l'ATR courant.
* `MACD_Vol_Norm` : Momentum MACD ajusté du régime de volatilité.
* `Trend_Spread_Norm` : Écart entre moyennes mobiles normalisé par l'ATR.
* `Vol_Regime` : Ratio entre l'ATR courant et sa moyenne mobile lente (détection d'expansion/compression de volatilité).

---

## 🔬 Protocole Scientifique Anti-Fuite (Leak-Free)

1. **Définition de la Cible ($Y_{t+h}$)** :
   Pour un horizon futur $h$, le rendement futur $R_{t, t+h} = \frac{P_{t+h}}{P_t} - 1$ est comparé à un seuil dynamique $\tau_t$ :
   $$\tau_t = \max\left(k \cdot \text{ATR}_t \cdot \sqrt{h},\; 0.5 \cdot \tau_{\text{base}} \cdot \sqrt{h}\right)$$
   * $Y_{t+h} = +1$ (**Haussier**) si $R_{t, t+h} > \tau_t$
   * $Y_{t+h} = -1$ (**Baissier**) si $R_{t, t+h} < -\tau_t$
   * $Y_{t+h} = 0$ (**Neutre**) si $|R_{t, t+h}| \le \tau_t$

2. **Purge Temporelle (`Purged Split`)** :
   Étant donné que chaque cible dépend des $h$ bougies suivantes, un écart strict de $h$ observations est inséré entre :
   * **Train (65%)** $\rightarrow$ *Purge de $h$ bougies* $\rightarrow$ **Validation (15%)** $\rightarrow$ *Purge de $h$ bougies* $\rightarrow$ **Test Final (20%)**.

3. **Calibration Chronologique** :
   La calibration sigmoïde (`CalibratedClassifierCV`) est ajustée sur une sous-tranche chronologique dédiée située après une purge interne de $h$ bougies, empêchant toute fuite d'information vers l'estimateur principal.

---

## 🖥️ Modules Fonctionnels du Terminal

* **📊 Terminal d'Analyse Live** :
  * Matrice de probabilités conditionnelles ($P(+1)$, $P(0)$, $P(-1)$) et synthèse de conviction filtrée par seuil et marge minimum.
  * Graphique interactif *Plotly* en chandeliers japonais avec bandes de Bollinger, RSI et projection géométrique de l'enveloppe de volatilité ($\pm \tau_t \sqrt{i/h}$).
  * **Data Quality Monitor** : Audit en direct de la fraîcheur des flux, du statut de clôture de la dernière bougie et des dates de publication FRED.
* **🌐 Multi-Asset Research** :
  * Comparaison transversale sur 5 ans (D1) : ATR 14j, volatilité annualisée et taux de croissance annuel composé (CAGR).
* **🔐 Audit & Modèles (Sécurisé)** :
  * Espace protégé par authentification exécutant le benchmark scientifique (*HistGradientBoosting*, *Random Forest*, *Régression Logistique*), la validation *Walk-Forward* purgée, les diagrammes de fiabilité (calibration), les courbes ROC multi-classes, l'importance des variables par permutation et le **Model Drift Monitor** (détection de dérive $|Z|$ entre Train et Test).
* **📖 À propos** :
  * Documentation intégrée de la gouvernance statistique et dictionnaire exhaustif des 22 variables.

---

## 🚀 Installation & Démarrage Rapide

### 1. Prérequis
* Python **3.10** ou supérieur
* Connexion Internet active (pour les flux *Yahoo Finance* et *FRED* ; un mode dégradé sécurisé est prévu en cas d'indisponibilité FRED).

### 2. Installation des dépendances
```bash
git clone https://github.com/votre-utilisateur/bk16-market-intelligence-lab.git
cd bk16-market-intelligence-lab
python -m venv venv
source venv/bin/activate  # Sous Windows : venv\Scripts\activate
pip install -r requirements.txt
```

*(Si vous installez manuellement les bibliothèques principales :)*
```bash
pip install streamlit pandas numpy yfinance pandas-datareader plotly scikit-learn
```

### 3. Lancement de l'application
```bash
streamlit run app_7.py
```

---

## 🔐 Configuration & Sécurité

L'accès à l'onglet **🔐 Audit & Modèles (Sécurisé)** est verrouillé côté serveur afin d'éviter l'exécution non autorisée des calculs lourds de validation croisée.

Vous pouvez définir la clé d'accès de deux manières :

1. **Via les secrets Streamlit** (`.streamlit/secrets.toml`) :
   ```toml
   BK16_AUDIT_PASSWORD = "VOTRE_CLE_SECRETE_INSTITUTIONNELLE"
   ```
2. **Via variable d'environnement** :
   ```bash
   export BK16_AUDIT_PASSWORD="VOTRE_CLE_SECRETE_INSTITUTIONNELLE"
   ```
*(Valeur par défaut en environnement de développement local si non définie : `BK16_AUTH`)*

---

## 📁 Structure du Projet

```text
bk16-market-intelligence-lab/
├── app_7.py                        # Application principale Streamlit & Moteur Quantitatif V3.0
├── README.md                       # Documentation technique et scientifique complète
├── requirements.txt                # Dépendances Python du projet
├── IMG_20241025_095324_348.jpg     # Avatar / Identité visuelle de la barre latérale (optionnel)
└── .streamlit/
    └── secrets.toml                # Configuration locale des secrets d'audit (non versionné)
```

---

## ⚠️ Avertissement Réglementaire (Disclaimer)

> **Cadre de Recherche Quantitative Uniquement** :
> *BK16 Market Intelligence Lab* est un logiciel expérimental de recherche statistique et d'analyse de données financières. Les probabilités conditionnelles, métriques de calibration et visualisations générées par les modèles d'apprentissage automatique sont fournies à titre purement éducatif et scientifique.
>
> **Ce terminal ne constitue en aucun cas un conseil en investissement, une recommandation personnalisée d'achat ou de vente d'instruments financiers, ni une garantie de performance future.** Le trading sur marge (Forex, Matières Premières, Cryptomonnaies, Indices) comporte un niveau de risque élevé.

---

<div align="center">
  <sub>⚡ Engineered by <b>BK16 QUANT LAB</b> • Research Edition</sub>
</div>
