"""
Car Price Predictor — autobazar.eu
==================================
End-to-end ML pipeline:
  1. EDA (plots saved to figures/)
  2. Data cleaning & deduplication
  3. Feature engineering
  4. Model comparison via cross-validation
  5. Hyperparameter tuning
  6. Final evaluation

Usage:
    python car_price_predictor.py
"""

import os
import warnings

# LightGBM 4.x auto-generates internal feature names for numpy arrays, which
# causes sklearn to spuriously warn on every predict() call. Suppress it.
warnings.filterwarnings(
    "ignore",
    message=".*does not have valid feature names.*",
    category=UserWarning,
    module="sklearn",
)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not installed — skipping. Run: pip install xgboost")

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("LightGBM not installed — skipping. Run: pip install lightgbm")

try:
    from catboost import CatBoostRegressor, Pool
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost not installed — skipping. Run: pip install catboost")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
CURRENT_YEAR = 2026
DATA_PATH = "data/listings.csv"
FIGURES_DIR = "figures"

os.makedirs(FIGURES_DIR, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", "{:.2f}".format)

EUR_FMT = mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k€" if x >= 1000 else f"{x:.0f}€")


def savefig(name: str) -> None:
    path = os.path.join(FIGURES_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# Geographic helpers (defined early, used in clean_data)
# ---------------------------------------------------------------------------
_CZ_REGIONS = {
    "Česká republika", "Jihomoravský kraj", "Praha", "Moravskoslezský kraj",
    "Středočeský kraj", "Jihočeský kraj", "Olomoucký kraj", "Zlínský kraj",
    "Pardubický kraj", "Liberecký kraj", "Plzeňský kraj", "Ústecký kraj",
    "Královéhradecký kraj", "Vysočina", "Karlovarský kraj",
}
_SK_REGIONS = {
    "Bratislavský kraj", "Trnavský kraj", "Trenčiansky kraj", "Nitriansky kraj",
    "Žilinský kraj", "Banskobystrický kraj", "Prešovský kraj", "Košický kraj", "Slovensko",
}


def get_country(region) -> str:
    if pd.isna(region):
        return "unknown"
    if region in _CZ_REGIONS:
        return "CZ"
    if region in _SK_REGIONS:
        return "SK"
    return "other"


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns from {path}")
    return df


# ---------------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    print("\n── EDA ──────────────────────────────────────────────────────────")

    prices = pd.to_numeric(df["price_eur"], errors="coerce").dropna()
    prices = prices[prices > 500]

    # --- 2.1 Price distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(prices, bins=60, color="#3498db", edgecolor="white", alpha=0.9)
    axes[0].axvline(prices.median(), color="#e74c3c", linestyle="--", linewidth=2,
                    label=f"Median: {prices.median():,.0f}€")
    axes[0].axvline(prices.mean(), color="#f39c12", linestyle="--", linewidth=2,
                    label=f"Mean: {prices.mean():,.0f}€")
    axes[0].xaxis.set_major_formatter(EUR_FMT)
    axes[0].set_title("Price Distribution (EUR)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Price")
    axes[0].set_ylabel("Number of Listings")
    axes[0].legend()

    axes[1].hist(np.log1p(prices), bins=60, color="#2ecc71", edgecolor="white", alpha=0.9)
    axes[1].set_title("Log-Price Distribution (log1p)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("log(Price + 1)")
    axes[1].set_ylabel("Number of Listings")

    plt.suptitle("Target Variable Analysis", fontsize=15, fontweight="bold")
    savefig("01_price_distribution.png")

    print(f"  Price — min: {prices.min():,.0f}€ | max: {prices.max():,.0f}€ "
          f"| median: {prices.median():,.0f}€ | mean: {prices.mean():,.0f}€")

    # --- 2.2 Price by year ---
    df_yr = df.copy()
    df_yr["price_eur"] = pd.to_numeric(df_yr["price_eur"], errors="coerce")
    df_yr["year"] = pd.to_numeric(df_yr["year"], errors="coerce")
    df_yr = df_yr[(df_yr["price_eur"] > 500) & (df_yr["year"] >= 1995) & (df_yr["year"] <= CURRENT_YEAR)]

    yearly = df_yr.groupby("year")["price_eur"].agg(["median", "count"]).reset_index()
    yearly = yearly[yearly["count"] >= 5]

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()
    ax1.plot(yearly["year"], yearly["median"], marker="o", linewidth=2.5, color="#3498db", markersize=5)
    ax1.fill_between(yearly["year"], yearly["median"], alpha=0.12, color="#3498db")
    ax2.bar(yearly["year"], yearly["count"], alpha=0.25, color="#95a5a6")
    ax1.yaxis.set_major_formatter(EUR_FMT)
    ax1.set_xlabel("Manufacturing Year", fontsize=12)
    ax1.set_ylabel("Median Price (EUR)", fontsize=12, color="#3498db")
    ax2.set_ylabel("Number of Listings", fontsize=12, color="#95a5a6")
    ax1.set_title("Median Price & Listing Count by Manufacturing Year", fontsize=14, fontweight="bold")
    savefig("02_price_by_year.png")

    # --- 2.3 Price vs mileage ---
    df_sc = df.copy()
    df_sc["price_eur"] = pd.to_numeric(df_sc["price_eur"], errors="coerce")
    df_sc["mileage_km"] = pd.to_numeric(df_sc["mileage_km"], errors="coerce")
    df_sc = df_sc[(df_sc["price_eur"] > 500) & (df_sc["mileage_km"] > 0) & (df_sc["mileage_km"] < 600_000)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    hb = axes[0].hexbin(df_sc["mileage_km"], df_sc["price_eur"], gridsize=45, cmap="YlOrRd", mincnt=1)
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    axes[0].yaxis.set_major_formatter(EUR_FMT)
    axes[0].set_xlabel("Mileage (km)")
    axes[0].set_ylabel("Price (EUR)")
    axes[0].set_title("Price vs Mileage (density)", fontsize=13, fontweight="bold")
    plt.colorbar(hb, ax=axes[0], label="Count")

    hb2 = axes[1].hexbin(df_sc["mileage_km"], np.log1p(df_sc["price_eur"]), gridsize=45, cmap="YlOrRd", mincnt=1)
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    axes[1].set_xlabel("Mileage (km)")
    axes[1].set_ylabel("log(Price + 1)")
    axes[1].set_title("log(Price) vs Mileage", fontsize=13, fontweight="bold")
    plt.colorbar(hb2, ax=axes[1], label="Count")

    plt.suptitle("Price vs Mileage", fontsize=15, fontweight="bold")
    savefig("03_price_vs_mileage.png")

    # --- 2.4 Price by fuel type (using cleaned labels) ---
    df_fuel = df.copy()
    df_fuel["price_eur"] = pd.to_numeric(df_fuel["price_eur"], errors="coerce")
    df_fuel = df_fuel[df_fuel["price_eur"] > 500]
    df_fuel["fuel_clean"] = df_fuel["fuel_type"].apply(simplify_fuel)

    fuel_order = (
        df_fuel.groupby("fuel_clean")["price_eur"]
        .median()
        .sort_values(ascending=False)
        .index
    )
    fuel_counts = df_fuel["fuel_clean"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Build ordered list of arrays for ax.boxplot (pandas boxplot doesn't support order=)
    fuel_data = [df_fuel[df_fuel["fuel_clean"] == f]["price_eur"].dropna().values for f in fuel_order]
    bp = axes[0].boxplot(fuel_data, labels=fuel_order, showfliers=False, patch_artist=True,
                         medianprops=dict(color="#e74c3c", linewidth=2),
                         boxprops=dict(color="#2c3e50", facecolor="lightsteelblue"),
                         whiskerprops=dict(color="#2c3e50"),
                         capprops=dict(color="#2c3e50"))
    axes[0].yaxis.set_major_formatter(EUR_FMT)
    axes[0].set_title("Price by Fuel Type", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("")
    plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")

    fuel_counts.reindex(fuel_order).plot(kind="bar", ax=axes[1], color="#3498db", alpha=0.85, edgecolor="white")
    axes[1].set_title("Listing Count by Fuel Type", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Count")
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")

    plt.suptitle("Fuel Type Analysis", fontsize=15, fontweight="bold")
    savefig("04_fuel_type.png")

    # --- 2.5 Price by body type ---
    df_body = df_fuel.copy()
    df_body["body_clean"] = df_body["body_type"].apply(simplify_body)
    body_stats = (
        df_body.groupby("body_clean")["price_eur"]
        .agg(["median", "count"])
        .query("count >= 20")
        .sort_values("median", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    bar_colors = plt.cm.tab10(np.linspace(0, 1, len(body_stats)))
    bars = ax.bar(body_stats.index, body_stats["median"],
                  color=bar_colors, alpha=0.85, edgecolor="white")
    ax.yaxis.set_major_formatter(EUR_FMT)
    ax.set_title("Median Price by Body Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Body Type")
    ax.set_ylabel("Median Price")
    for bar, (_, row) in zip(bars, body_stats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{row['count']:,}\nlistings", ha="center", va="bottom", fontsize=9, color="#555")
    savefig("05_body_type.png")

    # --- 2.6 Top 10 models ---
    top_models = df_fuel["model"].value_counts().head(10).index.tolist()
    df_top = df_fuel[df_fuel["model"].isin(top_models)]
    model_order = df_top.groupby("model")["price_eur"].median().sort_values(ascending=False).index

    fig, ax = plt.subplots(figsize=(14, 6))
    data_to_plot = [df_top[df_top["model"] == m]["price_eur"].dropna().values for m in model_order]
    bp = ax.boxplot(data_to_plot, labels=model_order, showfliers=False, patch_artist=True,
                    medianprops=dict(color="#e74c3c", linewidth=2.5))
    colors_box = plt.cm.tab10(np.linspace(0, 1, len(model_order)))
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.yaxis.set_major_formatter(EUR_FMT)
    ax.set_title("Price Distribution — Top 10 Models", fontsize=14, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Price (EUR)")
    plt.xticks(rotation=30, ha="right")
    savefig("06_top_models.png")

    # --- 2.7 Geographic distribution ---
    df_geo = df.copy()
    df_geo["price_eur"] = pd.to_numeric(df_geo["price_eur"], errors="coerce")
    df_geo = df_geo[df_geo["price_eur"] > 500]
    df_geo["country_label"] = df_geo["region"].apply(get_country)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    country_counts = df_geo["country_label"].value_counts()
    axes[0].pie(country_counts.values, labels=country_counts.index, autopct="%1.1f%%",
                startangle=90, colors=["#3498db", "#e74c3c", "#95a5a6"])
    axes[0].set_title("Listings by Country", fontsize=13, fontweight="bold")

    sk_regions = df_geo[df_geo["country_label"] == "SK"]["region"].value_counts().head(8)
    sk_regions.plot(kind="barh", ax=axes[1], color="#3498db", alpha=0.85)
    axes[1].set_title("Top Slovak Regions", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Listings")

    plt.suptitle("Geographic Distribution", fontsize=15, fontweight="bold")
    savefig("07_geographic.png")

    for country in ["SK", "CZ"]:
        p = df_geo[df_geo["country_label"] == country]["price_eur"]
        print(f"  {country}: {len(p):,} listings | median {p.median():,.0f}€ | mean {p.mean():,.0f}€")

    # --- 2.8 Correlation matrix ---
    df_corr = df.copy()
    for col in ["price_eur", "mileage_km", "power_kw", "engine_cc", "year"]:
        df_corr[col] = pd.to_numeric(df_corr[col], errors="coerce")
    df_corr = df_corr[df_corr["price_eur"] > 500]
    df_corr["car_age"] = CURRENT_YEAR - df_corr["year"]
    df_corr["log_price"] = np.log1p(df_corr["price_eur"])
    df_corr["log_mileage"] = np.log1p(df_corr["mileage_km"])

    numeric_cols = ["log_price", "car_age", "log_mileage", "power_kw", "engine_cc"]
    corr = df_corr[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", mask=mask, ax=ax,
                center=0, vmin=-1, vmax=1, linewidths=0.5,
                annot_kws={"size": 11, "weight": "bold"})
    ax.set_title("Correlation Matrix (log-transformed)", fontsize=14, fontweight="bold")
    savefig("08_correlation.png")

    print("  Correlations with log(price):")
    for col in ["car_age", "log_mileage", "power_kw", "engine_cc"]:
        print(f"    {col:20s}: {corr.loc['log_price', col]:.3f}")

    # --- 2.9 Missing values ---
    df_check = df.replace("", np.nan)
    missing_pct = (df_check.isna().sum() / len(df_check) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#e74c3c" if v > 20 else "#e67e22" if v > 5 else "#3498db" for v in missing_pct.values]
    missing_pct.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Missing Values (%)", fontsize=12)
    ax.set_title("Missing Data by Column", fontsize=14, fontweight="bold")
    for bar, val in zip(ax.patches, missing_pct.values):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)
    savefig("09_missing_values.png")


# ---------------------------------------------------------------------------
# 3. Data Cleaning
# ---------------------------------------------------------------------------

# Condition codes from autobazar.eu
CONDITION_MAP = {"30924": "used", "30926": "demo", "30923": "new", "30925": "damaged"}


def simplify_fuel(f) -> str:
    """Normalize fuel type — handles both Slovak and English variants."""
    if pd.isna(f):
        return np.nan
    f = str(f).strip()

    # Exact-match lookup first (fastest, handles all current autobazar.eu values)
    _exact = {
        "Diesel": "diesel",
        "Nafta": "diesel",           # alternative Slovak word for diesel
        "Benzín": "petrol",
        "Natural": "petrol",         # old Slovak word for petrol/gasoline
        "Petrol": "petrol",
        "Gasoline": "petrol",
        "Elektromotor": "electric",
        "Electric": "electric",
        "LPG + benzín": "lpg",
        "LPG": "lpg",
        "CNG + benzín": "cng",
        "CNG": "cng",
        "Plug-in hybrid": "plugin_hybrid",
        "Hybrid (Elektrina - benzín)": "hybrid",
        "Nedefinované": np.nan,
        "Undefined": np.nan,
        "": np.nan,
    }
    if f in _exact:
        return _exact[f]

    # Fallback: substring matching for future/unknown values
    f_lower = f.lower()
    if "elektr" in f_lower:
        return "electric"
    if "plug-in" in f_lower or "phev" in f_lower:
        return "plugin_hybrid"
    if "hybrid" in f_lower or "mhev" in f_lower:
        return "hybrid"
    if "lpg" in f_lower:
        return "lpg"
    if "cng" in f_lower:
        return "cng"
    if "diesel" in f_lower or "nafta" in f_lower:
        return "diesel"
    if "benz" in f_lower or "petrol" in f_lower or "natural" in f_lower or "gasoline" in f_lower:
        return "petrol"
    return "other"


def simplify_transmission(t) -> str:
    if pd.isna(t):
        return np.nan
    t = str(t).lower()
    if "manu" in t:
        return "manual"
    if "auto" in t or "bez" in t:
        return "automatic"
    return np.nan


def simplify_body(b) -> str:
    if pd.isna(b):
        return np.nan
    b = str(b)
    if "SUV" in b or "Off-road" in b:
        return "suv"
    if "Combi" in b:
        return "combi"
    if "Hatchback" in b:
        return "hatchback"
    if "Sedan" in b:
        return "sedan"
    if "Liftback" in b:
        return "liftback"
    if "Van" in b or "Mpv" in b:
        return "van"
    return "other"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Cleaning ─────────────────────────────────────────────────────")
    df = df.copy()
    df = df.replace("", np.nan)

    # Drop identifier/metadata columns that are useless for prediction.
    # id/url/vin differ between duplicate listings so they must go BEFORE dedup.
    drop_cols = [
        "id", "url", "title", "vin", "scraped_at", "updated_at",
        "price_original", "price_original_currency", "seller_name",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Remove duplicate listings — same car re-posted with a different id/url.
    # After dropping identifier columns, exact row equality = same listing content.
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"  Removed {n_before - len(df):,} duplicate listings (same content, different id/url)")

    # Convert numeric types
    for col in ["price_eur", "mileage_km", "power_kw", "engine_cc", "year", "month"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove invalid prices
    # Cap at 200 000€ — the extreme luxury segment (G-Wagon 730k, AMG GT 400k) has
    # too few training examples to generalise from; those listings also likely contain
    # data-entry errors.  Separate model needed for that segment in the future.
    n = len(df)
    df = df[(df["price_eur"] > 500) & (df["price_eur"] <= 200_000)].copy()
    print(f"  Removed {n - len(df):,} rows with invalid/extreme price (≤500€ or >200k€)")

    # Valid years
    n = len(df)
    df = df[(df["year"] >= 1990) & (df["year"] <= CURRENT_YEAR)].copy()
    print(f"  Removed {n - len(df):,} rows with invalid year")

    # Mileage sanity (>500k km = mechanical error or fraud)
    n = len(df)
    df = df[(df["mileage_km"].isna()) | (df["mileage_km"] <= 500_000)].copy()
    print(f"  Removed {n - len(df):,} rows with mileage >500k km")

    # Decode columns
    df["condition"] = df["condition"].astype(str).map(CONDITION_MAP).fillna("unknown")
    df["fuel_type"] = df["fuel_type"].apply(simplify_fuel)
    df["transmission"] = df["transmission"].apply(simplify_transmission)
    df["body_type"] = df["body_type"].apply(simplify_body)
    df["drive_type"] = df["drive_type"].map(
        {"Predný": "front", "4x4": "4x4", "Zadný": "rear", "Iné": np.nan}
    )
    df["listing_country"] = df["region"].apply(get_country)

    # seller_type → binary (dealer vs private; missing treated as private)
    df["is_dealer"] = df["seller_type"].apply(
        lambda x: 1 if str(x).strip().lower() == "dealer" else 0
    )

    # Booleans → int
    df["is_authorized_dealer"] = (
        df["is_authorized_dealer"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype(int)
    )

    # Color stays as string category (autobazar.eu numeric codes, e.g. "31466")
    df["color"] = df["color"].astype(str).replace("nan", np.nan)

    print(f"  Final size: {len(df):,} rows")
    return df


# ---------------------------------------------------------------------------
# 4. Feature Engineering
# ---------------------------------------------------------------------------


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["car_age"] = (CURRENT_YEAR - df["year"]).clip(lower=0)
    df["car_age_sq"] = df["car_age"] ** 2          # non-linear depreciation curve
    df["log_mileage"] = np.log1p(df["mileage_km"])
    df["mileage_per_year"] = (df["mileage_km"] / df["car_age"].clip(lower=1)).clip(upper=200_000)
    df["power_per_cc"] = (df["power_kw"] / df["engine_cc"].replace(0, np.nan)).clip(upper=1.0)
    df["log_power"] = np.log1p(df["power_kw"])     # power range is wide (37–400 kW)

    return df


# ---------------------------------------------------------------------------
# 5. Modeling
# ---------------------------------------------------------------------------

def build_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=5)),
    ])
    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ], remainder="drop")


def build_models() -> dict:
    models = {
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=20, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=800, max_depth=6, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        )
    if HAS_LGB:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=800, max_depth=7, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=10,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
    return models


def run_cross_validation(models: dict, preprocessor, X_train, y_train) -> pd.DataFrame:
    print("\n── Cross-Validation (5-fold RMSE on log-scale) ─────────────────")
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    print(f"{'Model':<22} | {'RMSE (log)':>12} | {'Std':>8}")
    print("-" * 50)
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=kf,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        rmse = -scores.mean()
        std = scores.std()
        results.append({"Model": name, "RMSE_log": rmse, "Std": std})
        print(f"  {name:<20} | {rmse:>12.4f} | {std:>8.4f}")

    cv_df = pd.DataFrame(results).sort_values("RMSE_log")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_colors = ["#2ecc71"] + ["#3498db"] * (len(cv_df) - 1)
    ax.barh(cv_df["Model"], cv_df["RMSE_log"], xerr=cv_df["Std"], capsize=4,
            color=bar_colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("5-Fold CV RMSE (log-scale, lower is better)", fontsize=12)
    ax.set_title("Model Comparison — Cross-Validation", fontsize=14, fontweight="bold")
    for bar, val in zip(ax.patches, cv_df["RMSE_log"]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)
    savefig("10_cv_comparison.png")

    best = cv_df.iloc[0]["Model"]
    print(f"\n  Best model: {best}")
    return cv_df


def evaluate(y_true, y_pred, label: str = "") -> dict:
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    r2    = r2_score(y_true, y_pred)
    mape  = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    medae = np.median(np.abs(y_true - y_pred))
    w20   = np.mean(np.abs((y_true - y_pred) / y_true) <= 0.20) * 100

    if label:
        print(f"\n  {label}")
        print(f"  {'MAE':20s} {mae:>10,.0f} EUR")
        print(f"  {'Median AE':20s} {medae:>10,.0f} EUR")
        print(f"  {'RMSE':20s} {rmse:>10,.0f} EUR")
        print(f"  {'MAPE':20s} {mape:>10.1f} %")
        print(f"  {'R²':20s} {r2:>10.4f}")
        print(f"  {'Within ±20%':20s} {w20:>10.1f} %")
    return dict(mae=mae, rmse=rmse, r2=r2, mape=mape, medae=medae, w20=w20)


def plot_evaluation(y_true, y_pred, metrics: dict, title: str, fname: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Actual vs Predicted
    max_val = max(y_true.max(), y_pred.max()) * 1.05
    axes[0].scatter(y_true, y_pred, alpha=0.35, s=12, color="#3498db", edgecolors="none")
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect prediction")
    axes[0].plot([0, max_val], [0, max_val * 1.2], color="#e67e22", linestyle=":", linewidth=1,
                 alpha=0.5, label="±20% band")
    axes[0].plot([0, max_val], [0, max_val * 0.8], color="#e67e22", linestyle=":", linewidth=1, alpha=0.5)
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].xaxis.set_major_formatter(EUR_FMT)
    axes[0].yaxis.set_major_formatter(EUR_FMT)
    axes[0].set_xlabel("Actual Price (EUR)", fontsize=12)
    axes[0].set_ylabel("Predicted Price (EUR)", fontsize=12)
    axes[0].set_title("Actual vs Predicted", fontsize=13, fontweight="bold")
    axes[0].legend()
    axes[0].text(
        0.05, 0.90,
        f"R² = {metrics['r2']:.4f}\nMAE = {metrics['mae']:,.0f}€\n"
        f"MAPE = {metrics['mape']:.1f}%\nWithin ±20%: {metrics['w20']:.1f}%",
        transform=axes[0].transAxes, fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    # Residuals (%)
    res_pct = (y_true - y_pred) / y_true * 100
    axes[1].scatter(y_pred, res_pct, alpha=0.35, s=12, color="#e74c3c", edgecolors="none")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.5)
    axes[1].axhline(20, color="#e67e22", linestyle=":", linewidth=1, alpha=0.6, label="±20%")
    axes[1].axhline(-20, color="#e67e22", linestyle=":", linewidth=1, alpha=0.6)
    axes[1].set_ylim(-100, 100)
    axes[1].xaxis.set_major_formatter(EUR_FMT)
    axes[1].set_xlabel("Predicted Price (EUR)", fontsize=12)
    axes[1].set_ylabel("Residual (%)", fontsize=12)
    axes[1].set_title("Residuals (%)", fontsize=13, fontweight="bold")
    axes[1].legend()

    plt.suptitle(title, fontsize=15, fontweight="bold")
    savefig(fname)


def plot_feature_importance(pipe, numeric_features, categorical_features, model_name: str) -> None:
    model_obj = pipe.named_steps["model"]
    ohe_names = (
        pipe.named_steps["prep"]
        .named_transformers_["cat"]["ohe"]
        .get_feature_names_out(categorical_features)
        .tolist()
    )
    all_names = numeric_features + ohe_names

    if hasattr(model_obj, "feature_importances_"):
        importances = model_obj.feature_importances_
    elif hasattr(model_obj, "coef_"):
        importances = np.abs(model_obj.coef_)
    else:
        return

    feat_df = (
        pd.DataFrame({"feature": all_names[: len(importances)], "importance": importances})
        .sort_values("importance", ascending=False)
        .head(25)
    )

    def _group(name):
        if name.startswith("eq_"):        return "Equipment"
        if "model" in name:               return "Model"
        if name in ("car_age", "log_mileage", "mileage_per_year"): return "Age/Mileage"
        if name in ("power_kw", "engine_cc", "power_per_cc"):       return "Engine"
        if "fuel_type" in name:           return "Fuel"
        if "body_type" in name:           return "Body"
        return "Other"

    group_colors = {
        "Age/Mileage": "#3498db", "Engine": "#e74c3c", "Equipment": "#2ecc71",
        "Model": "#f39c12", "Fuel": "#9b59b6", "Body": "#1abc9c", "Other": "#95a5a6",
    }
    feat_df["color"] = feat_df["feature"].apply(_group).map(group_colors)

    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.barh(feat_df["feature"][::-1], feat_df["importance"][::-1],
            color=feat_df["color"][::-1], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Top 25 Feature Importances — {model_name}", fontsize=14, fontweight="bold")

    seen_groups = feat_df["feature"].apply(_group).unique()
    legend_elements = [Patch(facecolor=group_colors[g], label=g) for g in seen_groups]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)
    savefig("12_feature_importance.png")


def plot_error_distribution(y_true, y_pred) -> None:
    residuals = y_true - y_pred
    res_pct = np.abs((y_true - y_pred) / y_true) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(residuals, bins=60, color="#9b59b6", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1.5)
    axes[0].axvline(residuals.mean(), color="#e74c3c", linestyle="-", linewidth=2,
                    label=f"Mean: {residuals.mean():,.0f}€")
    axes[0].xaxis.set_major_formatter(EUR_FMT)
    axes[0].set_xlabel("Prediction Error (EUR)", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)
    axes[0].set_title("Distribution of Prediction Errors", fontsize=13, fontweight="bold")
    axes[0].legend()

    sorted_pct = np.sort(res_pct)
    cdf = np.arange(1, len(sorted_pct) + 1) / len(sorted_pct)
    axes[1].plot(sorted_pct, cdf * 100, color="#3498db", linewidth=2)
    for threshold in [10, 20, 30, 50]:
        within = np.mean(res_pct <= threshold) * 100
        axes[1].axvline(threshold, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)
        axes[1].annotate(f"{within:.1f}% within\n±{threshold}%",
                         xy=(threshold, within), xytext=(threshold + 2, within - 15),
                         fontsize=8, color="#e74c3c")
    axes[1].set_xlabel("Absolute Percentage Error (%)", fontsize=12)
    axes[1].set_ylabel("Cumulative % of Predictions", fontsize=12)
    axes[1].set_title("Cumulative Error Distribution", fontsize=13, fontweight="bold")
    axes[1].set_xlim(0, 80)
    axes[1].set_ylim(0, 102)

    plt.suptitle("Prediction Error Analysis", fontsize=15, fontweight="bold")
    savefig("13_error_distribution.png")


# ---------------------------------------------------------------------------
# 6. Hyperparameter Tuning
# ---------------------------------------------------------------------------

def tune_model(best_name: str, models: dict, preprocessor, X_train, y_train):
    print("\n── Hyperparameter Tuning (RandomizedSearchCV, n_iter=100) ───────")

    if HAS_LGB:
        # LightGBM tunes fastest and is competitive with XGBoost
        tuning_model = LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        param_dist = {
            "model__n_estimators":       [500, 700, 1000, 1500, 2000],
            "model__max_depth":          [5, 6, 7, 8, 10, -1],
            "model__learning_rate":      [0.005, 0.01, 0.02, 0.03, 0.05],
            "model__subsample":          [0.7, 0.8, 0.9, 1.0],
            "model__colsample_bytree":   [0.5, 0.6, 0.7, 0.8, 0.9],
            "model__min_child_samples":  [5, 10, 20, 30],
            "model__reg_alpha":          [0, 0.01, 0.05, 0.1, 0.5],
            "model__reg_lambda":         [0.1, 0.5, 1.0, 2.0, 5.0],
            "model__num_leaves":         [31, 63, 127, 255],
        }
        tuning_label = "LightGBM"
    elif HAS_XGB:
        tuning_model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
        param_dist = {
            "model__n_estimators":       [500, 700, 1000, 1500],
            "model__max_depth":          [4, 5, 6, 7, 8],
            "model__learning_rate":      [0.005, 0.01, 0.02, 0.03, 0.05],
            "model__subsample":          [0.7, 0.8, 0.9, 1.0],
            "model__colsample_bytree":   [0.5, 0.6, 0.7, 0.8, 0.9],
            "model__min_child_weight":   [1, 3, 5, 7, 10],
            "model__gamma":              [0, 0.05, 0.1, 0.2, 0.5],
            "model__reg_alpha":          [0, 0.01, 0.1, 0.5],
            "model__reg_lambda":         [0.5, 1.0, 2.0, 5.0],
        }
        tuning_label = "XGBoost"
    else:
        tuning_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
        param_dist = {
            "model__n_estimators":     [300, 500, 700],
            "model__max_depth":        [4, 5, 6],
            "model__learning_rate":    [0.01, 0.03, 0.05],
            "model__subsample":        [0.7, 0.8, 0.9],
            "model__min_samples_leaf": [1, 3, 5],
        }
        tuning_label = "Gradient Boosting"

    tuning_pipe = Pipeline([("prep", preprocessor), ("model", tuning_model)])
    search = RandomizedSearchCV(
        tuning_pipe, param_dist, n_iter=100, cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    print(f"  Model: {tuning_label} | 100 candidates × 5 folds = 500 fits")
    search.fit(X_train, y_train)

    print(f"  Best CV RMSE (log): {-search.best_score_:.4f}")
    print("  Best params:")
    for k, v in search.best_params_.items():
        print(f"    {k}: {v}")

    return search


def train_catboost(X_train, X_test, y_train, y_test,
                   numeric_features: list, categorical_features: list):
    """Train CatBoost with native categorical handling (no OHE needed)."""
    print("\n── CatBoost (native categoricals, early stopping) ───────────────")

    # Impute numerics with training medians; fill cat NaN with 'unknown'
    X_tr = X_train[numeric_features + categorical_features].copy()
    X_te = X_test[numeric_features + categorical_features].copy()

    num_medians = {col: X_tr[col].median() for col in numeric_features}
    for col in numeric_features:
        X_tr[col] = X_tr[col].fillna(num_medians[col])
        X_te[col] = X_te[col].fillna(num_medians[col])

    for col in categorical_features:
        X_tr[col] = X_tr[col].fillna("unknown").astype(str)
        X_te[col] = X_te[col].fillna("unknown").astype(str)

    cat_idx = list(range(len(numeric_features), len(numeric_features) + len(categorical_features)))

    train_pool = Pool(data=X_tr, label=y_train, cat_features=cat_idx)
    eval_pool  = Pool(data=X_te, label=y_test,  cat_features=cat_idx)

    model = CatBoostRegressor(
        iterations=3000,
        learning_rate=0.02,
        depth=8,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=RANDOM_STATE,
        verbose=300,
        early_stopping_rounds=150,
        od_type="Iter",
    )
    model.fit(train_pool, eval_set=eval_pool)
    return model, X_tr, X_te


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  Car Price Predictor — autobazar.eu")
    print("=" * 65)

    # 1. Load
    df_raw = load_data(DATA_PATH)

    # 2. EDA (uses raw data so we see the real distributions before cleaning)
    run_eda(df_raw)

    # 3. Clean
    df = clean_data(df_raw)

    # 4. Feature engineering
    df = engineer_features(df)

    # 5. Define feature groups
    NUMERIC_FEATURES = [
        "car_age", "car_age_sq", "log_mileage", "mileage_per_year",
        "power_kw", "log_power", "engine_cc", "power_per_cc",
        "is_authorized_dealer", "is_dealer",
    ]

    CATEGORICAL_FEATURES = [
        "make", "model", "fuel_type", "transmission",
        "body_type", "drive_type", "condition", "listing_country", "color",
    ]

    ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    TARGET = "price_eur"

    df_model = df[ALL_FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    X = df_model[ALL_FEATURES]
    y = np.log1p(df_model[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"\n── Train/Test Split ─────────────────────────────────────────────")
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {len(ALL_FEATURES)}")

    # 6. Preprocessing + models
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    preprocessor.fit(X_train)
    ohe_n = len(preprocessor.named_transformers_["cat"]["ohe"].get_feature_names_out(CATEGORICAL_FEATURES))
    print(f"  Features after OHE: {len(NUMERIC_FEATURES)} numeric + {ohe_n} categorical = {len(NUMERIC_FEATURES)+ohe_n} total")

    models = build_models()

    # 7. Cross-validation
    cv_df = run_cross_validation(models, preprocessor, X_train, y_train)
    best_name = cv_df.iloc[0]["Model"]

    # 8. Evaluate baseline best model
    print("\n── Baseline Evaluation ──────────────────────────────────────────")
    best_pipe = Pipeline([("prep", preprocessor), ("model", models[best_name])])
    best_pipe.fit(X_train, y_train)

    y_pred_log = best_pipe.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_true = np.expm1(y_test)

    baseline_metrics = evaluate(y_true, y_pred, label=f"Baseline — {best_name}")
    plot_evaluation(y_true, y_pred, baseline_metrics,
                    title=f"Baseline — {best_name}",
                    fname="11_baseline_evaluation.png")
    plot_feature_importance(best_pipe, NUMERIC_FEATURES, CATEGORICAL_FEATURES, best_name)

    # 9. Hyperparameter tuning
    search = tune_model(best_name, models, preprocessor, X_train, y_train)

    # 10. Final evaluation (tuned model)
    print("\n── Final Evaluation ─────────────────────────────────────────────")
    y_pred_tuned = np.expm1(search.predict(X_test))
    tuned_metrics = evaluate(y_true, y_pred_tuned, label="Tuned Model")
    plot_evaluation(y_true, y_pred_tuned, tuned_metrics,
                    title="Tuned Model — Final Evaluation",
                    fname="14_tuned_evaluation.png")
    plot_error_distribution(y_true, y_pred_tuned)

    # 11. Side-by-side comparison
    print("\n── Baseline vs Tuned ────────────────────────────────────────────")
    print(f"  {'Metric':<22} {'Baseline':>12} {'Tuned':>12} {'Δ':>12}")
    print("  " + "-" * 60)
    for key, fmt, better in [
        ("mae",   "{:>10,.0f}€", "lower"),
        ("medae", "{:>10,.0f}€", "lower"),
        ("rmse",  "{:>10,.0f}€", "lower"),
        ("mape",  "{:>10.1f}%",  "lower"),
        ("r2",    "{:>12.4f}",   "higher"),
        ("w20",   "{:>10.1f}%",  "higher"),
    ]:
        b, t = baseline_metrics[key], tuned_metrics[key]
        delta = t - b
        sign = "↑" if (better == "higher" and delta > 0) or (better == "lower" and delta < 0) else "↓"
        print(f"  {key.upper():<22} {fmt.format(b)} {fmt.format(t)} {sign}{fmt.format(abs(delta))}")

    # 11. CatBoost (optional — installed separately)
    final_pipeline = search.best_estimator_
    if HAS_CATBOOST:
        print("\n── CatBoost Training ────────────────────────────────────────────")
        cb_model, X_train_cb, X_test_cb = train_catboost(
            X_train, X_test, y_train, y_test, NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        y_pred_cb_log = cb_model.predict(X_test_cb)
        y_pred_cb = np.expm1(y_pred_cb_log)
        cb_metrics = evaluate(y_true, y_pred_cb, label="CatBoost")
        plot_evaluation(y_true, y_pred_cb, cb_metrics,
                        title="CatBoost — Evaluation",
                        fname="15_catboost_evaluation.png")

        # Ensemble: equal blend of tuned LightGBM + CatBoost (log-space average)
        print("\n── Ensemble (LightGBM + CatBoost) ───────────────────────────────")
        y_pred_lgb_log = search.predict(X_test)
        y_pred_ens_log = 0.5 * y_pred_lgb_log + 0.5 * y_pred_cb_log
        y_pred_ensemble = np.expm1(y_pred_ens_log)
        ens_metrics = evaluate(y_true, y_pred_ensemble, label="Ensemble")
        plot_evaluation(y_true, y_pred_ensemble, ens_metrics,
                        title="Ensemble (LightGBM + CatBoost) — Evaluation",
                        fname="16_ensemble_evaluation.png")
        plot_error_distribution(y_true, y_pred_ensemble)

        # Full comparison table
        print("\n── Model Comparison ─────────────────────────────────────────────")
        all_results = [
            ("Baseline", baseline_metrics),
            ("Tuned LightGBM", tuned_metrics),
            ("CatBoost", cb_metrics),
            ("Ensemble", ens_metrics),
        ]
        header_fmt = "  {:<22} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8}"
        row_fmt    = "  {:<22} {:>10,.0f} {:>10,.0f} {:>10,.0f} {:>7.1f}% {:>8.4f} {:>7.1f}%"
        print(header_fmt.format("Model", "MAE €", "MedAE €", "RMSE €", "MAPE", "R²", "±20%"))
        print("  " + "-" * 78)
        for name, m in all_results:
            print(row_fmt.format(name, m["mae"], m["medae"], m["rmse"],
                                 m["mape"], m["r2"], m["w20"]))

        # Pick best model by R² for inference
        best_r2 = max(all_results, key=lambda x: x[1]["r2"])
        print(f"\n  Best model by R²: {best_r2[0]}")

        # Save models
        try:
            import joblib
            os.makedirs("models", exist_ok=True)
            joblib.dump(search.best_estimator_, "models/lgb_tuned.joblib")
            cb_model.save_model("models/catboost_model.cbm")
            print("  Models saved → models/lgb_tuned.joblib, models/catboost_model.cbm")
        except Exception as e:
            print(f"  Could not save models: {e}")

        final_pipeline = search.best_estimator_  # use LightGBM pipeline for predict_price

    else:
        # Save tuned model only
        try:
            import joblib
            os.makedirs("models", exist_ok=True)
            path = "models/car_price_predictor.joblib"
            joblib.dump(search.best_estimator_, path)
            print(f"\n  Model saved → {path}")
        except ImportError:
            print("\n  Install joblib to save the model: pip install joblib")

    print(f"\n{'='*65}")
    print(f"  Done. Figures saved to: {os.path.abspath(FIGURES_DIR)}/")
    print(f"{'='*65}")

    # Example predictions
    run_examples(final_pipeline)


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------

def predict_price(pipeline, raw: dict) -> float:
    """
    Predict price for a single car from raw fields.
    Applies the same cleaning & feature engineering as the training pipeline.
    """
    r = dict(raw)

    # Decode / simplify (mirrors clean_data)
    r["fuel_type"]    = simplify_fuel(r.get("fuel_type"))
    r["transmission"] = simplify_transmission(r.get("transmission"))
    r["body_type"]    = simplify_body(r.get("body_type"))
    r["drive_type"]   = {"Predný": "front", "4x4": "4x4", "Zadný": "rear"}.get(
                            str(r.get("drive_type", "")), np.nan)
    r["condition"]    = CONDITION_MAP.get(str(r.get("condition", "")), "unknown")
    r["listing_country"] = get_country(r.get("region"))
    r["is_authorized_dealer"] = 1 if str(r.get("is_authorized_dealer", "False")) == "True" else 0
    r["color"]        = str(r.get("color", "")) or np.nan

    # Derived features (mirrors engineer_features)
    year = float(r.get("year", CURRENT_YEAR))
    mileage = float(r.get("mileage_km", 0) or 0)
    power   = float(r.get("power_kw", 0) or 0)
    cc      = float(r.get("engine_cc", 0) or 0)

    r["car_age"]          = max(CURRENT_YEAR - year, 0)
    r["car_age_sq"]       = r["car_age"] ** 2
    r["log_mileage"]      = np.log1p(mileage)
    r["mileage_per_year"] = min(mileage / max(r["car_age"], 1), 200_000)
    r["power_per_cc"]     = min(power / cc, 1.0) if cc > 0 else np.nan
    r["log_power"]        = np.log1p(power)
    r["is_dealer"]        = 1 if str(r.get("seller_type", "")) in ("1", "dealer", "True") else 0

    NUMERIC_FEATURES = [
        "car_age", "car_age_sq", "log_mileage", "mileage_per_year",
        "power_kw", "log_power", "engine_cc", "power_per_cc",
        "is_authorized_dealer", "is_dealer",
    ]
    CATEGORICAL_FEATURES = [
        "make", "model", "fuel_type", "transmission",
        "body_type", "drive_type", "condition", "listing_country", "color",
    ]

    row = {col: r.get(col, np.nan) for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    X = pd.DataFrame([row])
    log_pred = pipeline.predict(X)[0]
    return float(np.expm1(log_pred))


def run_examples(pipeline) -> None:
    print(f"\n{'='*65}")
    print("  Example Predictions")
    print(f"{'='*65}")

    examples = [
        {
            "label": "VW Passat Variant 2.0 TDI 147kW DSG 4Motion (2022, 170k km)",
            "actual": 20_490,
            "car": {
                "make": "Volkswagen", "model": "Passat Variant", "year": 2022,
                "body_type": "Combi", "condition": None, "color": None,
                "mileage_km": 170_798, "fuel_type": "Diesel",
                "transmission": "Automatická", "power_kw": 147, "engine_cc": 1968,
                "drive_type": "4x4", "region": "Bratislavský kraj",
                "is_authorized_dealer": False,
            },
        },
        {
            "label": "Mazda 3 1.6 Benzín 77kW Hatchback Manuál (2011, 130k km)",
            "actual": None,
            "car": {
                "make": "Mazda", "model": "3", "year": 2011,
                "body_type": "Hatchback", "condition": None, "color": None,
                "mileage_km": 130_000, "fuel_type": "Benzín",
                "transmission": "5-st. manuálna", "power_kw": 77, "engine_cc": 1598,
                "drive_type": "Predný", "region": None,
                "is_authorized_dealer": False,
            },
        },
        {
            "label": "BMW X3 3.0d 210kW Automatická 4x4 SUV (2022, 170k km)",
            "actual": None,
            "car": {
                "make": "BMW", "model": "X3", "year": 2022,
                "body_type": "SUV", "condition": None, "color": None,
                "mileage_km": 170_000, "fuel_type": "Diesel",
                "transmission": "Automatická", "power_kw": 210, "engine_cc": 2993,
                "drive_type": "4x4", "region": None,
                "is_authorized_dealer": False,
            },
        },
        {
            "label": "Audi A6 3.0 TDI 140kW Automatická Combi (2011, 300k km)",
            "actual": None,
            "car": {
                "make": "Audi", "model": "A6", "year": 2011,
                "body_type": "Combi", "condition": None, "color": None,
                "mileage_km": 300_000, "fuel_type": "Diesel",
                "transmission": "Automatická", "power_kw": 140, "engine_cc": 2967,
                "drive_type": "4x4", "region": None,
                "is_authorized_dealer": False,
            },
        },
        {
            "label": "Toyota Yaris Cross Hybrid 80kW SUV (2022, 60k km)",
            "actual": None,
            "car": {
                "make": "Toyota", "model": "Yaris Cross", "year": 2022,
                "body_type": "SUV", "condition": None, "color": None,
                "mileage_km": 60_000, "fuel_type": "Hybrid (Elektrina - benzín)",
                "transmission": "Automatická", "power_kw": 80, "engine_cc": 1490,
                "drive_type": "Predný", "region": None,
                "is_authorized_dealer": False,
            },
        },
    ]

    print()

    for ex in examples:
        predicted = predict_price(pipeline, ex["car"])
        actual    = ex["actual"]

        print(f"  {ex['label']}")
        print(f"  {'Predicted price:':22s} {predicted:>10,.0f} €", end="")
        if actual is not None:
            diff     = predicted - actual
            diff_pct = diff / actual * 100
            print(f"   (actual: {actual:,.0f} €, diff: {diff:+,.0f} € / {diff_pct:+.1f}%)")
        else:
            print()
        print()


if __name__ == "__main__":
    main()
