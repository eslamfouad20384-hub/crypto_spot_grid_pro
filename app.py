
from __future__ import annotations

import time
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st


# =========================================================
# SPOT GRID RESEARCH PRO — ADAPTIVE ENGINE
# =========================================================

APP_VERSION = "3.1"

COINBASE_API = "https://api.exchange.coinbase.com"
COINGECKO_API = "https://api.coingecko.com/api/v3"

TIMEOUT = 18

STABLES = {
    "USDC", "USDT", "DAI", "USDP",
    "PYUSD", "EURC", "GUSD"
}

MIN_GRIDS = 3
MAX_GRIDS = 30

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "SpotGridResearchPRO/3.1",
    "Accept": "application/json"
})


class MarketDataError(RuntimeError):
    pass


# =========================================================
# API
# =========================================================

def request_json(url: str, params: dict | None = None) -> Any:
    try:
        response = SESSION.get(
            url,
            params=params,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as exc:

        detail = ""

        if getattr(exc, "response", None) is not None:
            detail = (
                f" | HTTP {exc.response.status_code}: "
                f"{exc.response.text[:200]}"
            )

        raise MarketDataError(
            f"فشل الاتصال بالمصدر: {exc}{detail}"
        ) from exc

    except ValueError as exc:

        raise MarketDataError(
            "المصدر رجّع JSON غير صالح"
        ) from exc


def cb_get(path: str, params: dict | None = None) -> Any:

    return request_json(
        COINBASE_API + path,
        params
    )


# =========================================================
# GLOBAL TOP COINS
# =========================================================

@st.cache_data(ttl=900, show_spinner=False)
def get_global_top_coins(limit: int = 100) -> pd.DataFrame:

    limit = min(max(int(limit), 1), 100)

    data = request_json(
        f"{COINGECKO_API}/coins/markets",
        {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": limit,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "24h"
        }
    )

    df = pd.DataFrame(data)

    if df.empty:
        raise MarketDataError(
            "قائمة العملات العالمية فارغة"
        )

    columns = [
        "id",
        "symbol",
        "name",
        "current_price",
        "market_cap",
        "market_cap_rank",
        "total_volume",
        "price_change_percentage_24h"
    ]

    for col in columns:

        if col not in df.columns:
            df[col] = np.nan

    df = df[columns].copy()

    df["symbol"] = (
        df["symbol"]
        .astype(str)
        .str.upper()
    )

    df["id"] = df["id"].astype(str)

    return df


# =========================================================
# COINBASE PRODUCTS
# =========================================================

@st.cache_data(ttl=900, show_spinner=False)
def get_coinbase_products() -> pd.DataFrame:

    data = cb_get("/products")

    df = pd.DataFrame(data)

    required = {
        "id",
        "base_currency",
        "quote_currency",
        "status"
    }

    if df.empty or not required.issubset(df.columns):

        raise MarketDataError(
            "تعذر قراءة قائمة أزواج Coinbase"
        )

    df["base_currency"] = (
        df["base_currency"]
        .astype(str)
        .str.upper()
    )

    df["quote_currency"] = (
        df["quote_currency"]
        .astype(str)
        .str.upper()
    )

    df["status"] = (
        df["status"]
        .astype(str)
        .str.lower()
    )

    df = df[
        (df["quote_currency"] == "USD")
        & (df["status"] == "online")
        & (~df["base_currency"].isin(STABLES))
    ].copy()

    df = df.drop_duplicates("id")

    return (
        df.sort_values("id")
        .reset_index(drop=True)
    )


# =========================================================
# FIXED COIN MATCHING
# =========================================================

def match_global_coins(
    global_coins: pd.DataFrame,
    products: pd.DataFrame
) -> pd.DataFrame:

    coins = global_coins.copy()
    pairs = products.copy()

    if coins.empty:
        return pd.DataFrame()

    if pairs.empty:
        return pd.DataFrame()

    required_coins = {
        "id", "symbol", "name"
    }

    required_pairs = {
        "id", "base_currency"
    }

    if not required_coins.issubset(coins.columns):

        raise MarketDataError(
            "بيانات CoinGecko لا تحتوي على الأعمدة المطلوبة"
        )

    if not required_pairs.issubset(pairs.columns):

        raise MarketDataError(
            "بيانات Coinbase لا تحتوي على الأعمدة المطلوبة"
        )

    # الاحتفاظ بمعرف CoinGecko بشكل مستقل.
    coins = coins.rename(
        columns={"id": "coingecko_id"}
    )

    # الاحتفاظ بمعرف زوج Coinbase بشكل مستقل.
    pairs = pairs.rename(
        columns={"id": "product_id"}
    )

    coins["symbol"] = (
        coins["symbol"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    pairs["base_currency"] = (
        pairs["base_currency"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    pairs["product_id"] = (
        pairs["product_id"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    merged = coins.merge(
        pairs[
            ["product_id", "base_currency"]
        ],
        left_on="symbol",
        right_on="base_currency",
        how="inner"
    )

    if merged.empty:
        return pd.DataFrame()

    merged = merged.drop_duplicates(
        subset=["product_id"]
    )

    if "market_cap_rank" in merged.columns:

        merged = merged.sort_values(
            "market_cap_rank",
            na_position="last"
        )

    return merged.reset_index(drop=True)


# =========================================================
# CANDLE DATA
# =========================================================

@st.cache_data(ttl=300, show_spinner=False)
def fetch_candles(
    product_id: str,
    granularity: int = 3600,
    days: int = 180
) -> tuple[pd.DataFrame, dict]:

    allowed = {
        60, 300, 900,
        3600, 21600, 86400
    }

    granularity = int(granularity)
    days = int(days)

    if granularity not in allowed:

        raise ValueError(
            "الفريم الزمني غير مدعوم"
        )

    if days <= 0:
        raise ValueError("الفترة التاريخية غير صالحة")

    now = int(time.time())

    requested = int(
        days * 86400 / granularity
    )

    requested = min(
        max(requested, 80),
        5000
    )

    start = now - requested * granularity

    frames = []

    cursor = start

    api_requests = 0

    while cursor < now:

        end = min(
            cursor + 299 * granularity,
            now
        )

        payload = cb_get(
            f"/products/{product_id}/candles",
            {
                "granularity": granularity,
                "start": datetime.fromtimestamp(
                    cursor,
                    timezone.utc
                ).isoformat(),
                "end": datetime.fromtimestamp(
                    end,
                    timezone.utc
                ).isoformat()
            }
        )

        api_requests += 1

        if payload:

            part = pd.DataFrame(
                payload,
                columns=[
                    "epoch",
                    "low",
                    "high",
                    "open",
                    "close",
                    "volume"
                ]
            )

            frames.append(part)

        cursor = end

        time.sleep(0.08)

    if not frames:

        raise MarketDataError(
            f"لا توجد شموع للزوج {product_id}"
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    df = (
        df
        .drop_duplicates("epoch")
        .sort_values("epoch")
        .reset_index(drop=True)
    )

    for col in [
        "epoch",
        "low",
        "high",
        "open",
        "close",
        "volume"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["time"] = pd.to_datetime(
        df.pop("epoch"),
        unit="s",
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "time",
            "low",
            "high",
            "open",
            "close",
            "volume"
        ]
    )

    df = df[
        (df["low"] > 0)
        & (df["high"] > 0)
        & (df["close"] > 0)
        & (df["open"] > 0)
        & (df["volume"] >= 0)
        & (df["high"] >= df["low"])
    ].copy()

    df = (
        df.drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
    )

    source_rows = len(df)

    # استبعاد الشمعة غير المكتملة.

    if not df.empty:

        last_open = df["time"].iloc[-1]

        if (
            last_open
            + pd.Timedelta(seconds=granularity)
            > pd.Timestamp.now(tz="UTC")
        ):

            df = df.iloc[:-1].copy()

    df = df.reset_index(drop=True)

    if len(df) < 80:

        raise MarketDataError(
            f"الشموع المكتملة المتاحة {len(df)} فقط؛ "
            "الحد الأدنى 80"
        )

    missing = 0

    if len(df) > 1:

        gaps = (
            df["time"]
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        missing = int(
            np.maximum(
                0,
                np.round(gaps / granularity) - 1
            ).sum()
        )

    meta = {
        "requested_candles": requested,
        "source_rows": source_rows,
        "completed_candles": len(df),
        "missing_intervals": missing,
        "api_requests": api_requests,
        "granularity_seconds": granularity,
        "first_candle": df["time"].iloc[0].isoformat(),
        "last_candle": df["time"].iloc[-1].isoformat()
    }

    return df, meta


# =========================================================
# WILDER SMOOTHING
# =========================================================

def wilder(
    series: pd.Series,
    period: int
) -> pd.Series:

    values = series.astype(float)

    result = pd.Series(
        np.nan,
        index=values.index,
        dtype=float
    )

    valid = values.dropna()

    if len(valid) < period:
        return result

    first_index = valid.index[period - 1]

    previous = float(
        valid.iloc[:period].mean()
    )

    result.loc[first_index] = previous

    started = False

    for idx in values.index:

        if idx == first_index:

            started = True
            continue

        if not started:
            continue

        current = values.loc[idx]

        if pd.isna(current):
            continue

        previous = (
            previous * (period - 1)
            + float(current)
        ) / period

        result.loc[idx] = previous

    return result


# =========================================================
# INDICATORS
# =========================================================

def add_indicators(
    df: pd.DataFrame
) -> pd.DataFrame:

    x = df.copy()

    close = x["close"]

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = wilder(gain, 14)
    avg_loss = wilder(loss, 14)

    rs = (
        avg_gain
        / avg_loss.replace(0, np.nan)
    )

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50
    )

    x["rsi"] = rsi

    for period in (20, 50, 200):

        x[f"ema{period}"] = close.ewm(
            span=period,
            adjust=False,
            min_periods=period
        ).mean()

    fast = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    slow = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    x["macd"] = fast - slow

    x["macd_signal"] = x["macd"].ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    x["macd_hist"] = (
        x["macd"] - x["macd_signal"]
    )

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            x["high"] - x["low"],
            (x["high"] - previous_close).abs(),
            (x["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    x["atr"] = wilder(tr, 14)

    up = x["high"].diff()
    down = -x["low"].diff()

    plus_dm = up.where(
        (up > down) & (up > 0),
        0.0
    )

    minus_dm = down.where(
        (down > up) & (down > 0),
        0.0
    )

    plus_di = (
        100 * wilder(plus_dm, 14)
        / x["atr"].replace(0, np.nan)
    )

    minus_di = (
        100 * wilder(minus_dm, 14)
        / x["atr"].replace(0, np.nan)
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    x["plus_di"] = plus_di
    x["minus_di"] = minus_di
    x["adx"] = wilder(dx, 14)

    x["vol_ma20"] = x["volume"].rolling(
        20,
        min_periods=20
    ).mean()

    x["daily_return"] = close.pct_change()

    return x


# =========================================================
# SUPPORT AND RESISTANCE
# =========================================================

def swing_levels(
    df: pd.DataFrame,
    window: int = 5
) -> tuple[float, float]:

    x = df.tail(300).reset_index(drop=True)

    if len(x) < 2 * window + 1:

        raise MarketDataError(
            "بيانات غير كافية لحساب الدعم والمقاومة"
        )

    highs = x["high"].to_numpy()
    lows = x["low"].to_numpy()

    peaks = []
    troughs = []

    for i in range(
        window,
        len(x) - window
    ):

        if highs[i] >= np.max(
            highs[i-window:i+window+1]
        ):

            peaks.append(float(highs[i]))

        if lows[i] <= np.min(
            lows[i-window:i+window+1]
        ):

            troughs.append(float(lows[i]))

    price = float(x["close"].iloc[-1])

    supports = [
        v for v in troughs
        if v < price
    ]

    resistances = [
        v for v in peaks
        if v > price
    ]

    support = (
        max(supports)
        if supports
        else float(x["low"].tail(30).min())
    )

    resistance = (
        min(resistances)
        if resistances
        else float(x["high"].tail(30).max())
    )

    if not 0 < support < price:

        support = min(
            float(x["low"].tail(30).min()),
            price * 0.97
        )

    if resistance <= price:

        resistance = max(
            float(x["high"].tail(30).max()),
            price * 1.03
        )

    return support, resistance


# =========================================================
# TREND CLASSIFICATION
# =========================================================

def classify_trend(
    df: pd.DataFrame
) -> tuple[str, int]:

    r = df.iloc[-1]

    score = 0

    if pd.notna(r.ema200) and r.close > r.ema200:
        score += 25

    if (
        pd.notna(r.ema50)
        and pd.notna(r.ema200)
        and r.ema50 > r.ema200
    ):
        score += 15

    if (
        pd.notna(r.ema20)
        and pd.notna(r.ema50)
        and r.ema20 > r.ema50
    ):
        score += 15

    if (
        pd.notna(r.macd)
        and pd.notna(r.macd_signal)
        and r.macd > r.macd_signal
    ):
        score += 15

    if pd.notna(r.rsi):

        if 45 <= r.rsi <= 68:
            score += 15

        elif r.rsi > 68:
            score += 5

    if pd.notna(r.adx) and r.adx >= 20:
        score += 15
    else:
        score += 5

    if score >= 70:
        trend = "صاعد"

    elif score >= 45:
        trend = "عرضي/مختلط"

    else:
        trend = "هابط"

    return trend, int(score)


# =========================================================
# LIQUIDITY
# =========================================================

@st.cache_data(ttl=60, show_spinner=False)
def get_ticker(product_id: str) -> dict:

    data = cb_get(
        f"/products/{product_id}/ticker"
    )

    return data if isinstance(data, dict) else {}


@st.cache_data(ttl=60, show_spinner=False)
def get_order_book(product_id: str) -> dict:

    data = cb_get(
        f"/products/{product_id}/book",
        {"level": 2}
    )

    return data if isinstance(data, dict) else {}


def liquidity_snapshot(product_id: str) -> dict:

    ticker = get_ticker(product_id)

    book = get_order_book(product_id)

    bid = float(ticker.get("bid") or 0)
    ask = float(ticker.get("ask") or 0)
    last = float(ticker.get("price") or 0)

    spread_pct = np.nan

    if bid > 0 and ask >= bid:

        midpoint = (bid + ask) / 2

        if midpoint > 0:

            spread_pct = (
                (ask - bid) / midpoint
            ) * 100

    bids = book.get("bids", [])[:20]
    asks = book.get("asks", [])[:20]

    def calculate_depth(levels):

        total = 0.0

        for level in levels:

            try:

                if len(level) < 2:
                    continue

                price = float(level[0])
                quantity = float(level[1])

                if price > 0 and quantity > 0:
                    total += price * quantity

            except (TypeError, ValueError):
                continue

        return total

    bid_depth = calculate_depth(bids)
    ask_depth = calculate_depth(asks)

    return {
        "last": last,
        "bid": bid,
        "ask": ask,
        "spread_pct": spread_pct,
        "bid_depth_usd": bid_depth,
        "ask_depth_usd": ask_depth,
        "total_depth_usd": bid_depth + ask_depth
    }


# =========================================================
# ADAPTIVE GRID COUNT ENGINE
# =========================================================

def adaptive_grid_count(
    lower: float,
    upper: float,
    price: float,
    atr_pct: float,
    fee: float,
    slippage: float,
    min_grids: int = MIN_GRIDS,
    max_grids: int = MAX_GRIDS
) -> dict:

    if not (0 < lower < price < upper):

        raise ValueError(
            "نطاق الشبكة غير صالح"
        )

    if not (
        0 <= fee < 0.1
        and 0 <= slippage < 0.1
    ):

        raise ValueError(
            "الرسوم أو الانزلاق غير صالح"
        )

    if not np.isfinite(atr_pct) or atr_pct <= 0:

        raise ValueError(
            "بيانات ATR غير كافية لتحديد عدد الشبكات"
        )

    if min_grids < 1 or max_grids < min_grids:

        raise ValueError(
            "حدود عدد الشبكات غير صالحة"
        )

    cost_pct = (
        (
            (1 + fee) * (1 + slippage)
            / ((1 - fee) * (1 - slippage))
        ) - 1
    ) * 100

    safety_margin = max(
        0.20,
        cost_pct * 0.25
    )

    volatility_spacing = atr_pct * 0.80

    target_spacing_pct = max(
        cost_pct + safety_margin,
        volatility_spacing,
        0.50
    )

    target_spacing_pct = min(
        target_spacing_pct,
        5.0
    )

    range_ratio = upper / lower

    range_pct = (
        (upper / lower) - 1
    ) * 100

    target_ratio = (
        1 + target_spacing_pct / 100
    )

    raw_count = (
        math.log(range_ratio)
        / math.log(target_ratio)
    )

    suggested = int(
        math.floor(raw_count)
    )

    suggested = max(
        min_grids,
        min(max_grids, suggested)
    )

    levels = np.geomspace(
        lower,
        upper,
        suggested + 1
    )

    actual_spacing_pct = (
        levels[1] / levels[0] - 1
    ) * 100

    economic = actual_spacing_pct > cost_pct

    return {
        "grids": suggested,
        "target_spacing_pct": target_spacing_pct,
        "actual_spacing_pct": actual_spacing_pct,
        "cost_pct": cost_pct,
        "range_pct": range_pct,
        "economic": economic,
        "min_grids": min_grids,
        "max_grids": max_grids
    }


# =========================================================
# GRID CALCULATION
# =========================================================

def calculate_grid(
    price: float,
    lower: float,
    upper: float,
    atr_pct: float,
    capital: float,
    fee: float,
    slippage: float,
    cash_pct: float
) -> dict:

    if capital <= 0:
        raise ValueError("رأس المال غير صالح")

    if not 0 < cash_pct < 100:
        raise ValueError("نسبة النقد غير صالحة")

    adaptive = adaptive_grid_count(
        lower=lower,
        upper=upper,
        price=price,
        atr_pct=atr_pct,
        fee=fee,
        slippage=slippage
    )

    grids = adaptive["grids"]

    levels = np.geomspace(
        lower,
        upper,
        grids + 1
    )

    spacing = (
        levels[1] / levels[0]
    ) - 1

    net_cycle = (
        (1 + spacing)
        * (1 - fee)
        * (1 - slippage)
        / (
            (1 + fee)
            * (1 + slippage)
        )
        - 1
    ) * 100

    cash_budget = capital * cash_pct / 100

    asset_budget = capital - cash_budget

    buy_levels = max(
        1,
        grids // 2
    )

    sell_levels = max(
        1,
        grids - buy_levels
    )

    buy_order_usd = (
        cash_budget / buy_levels
    )

    sell_order_value_usd = (
        asset_budget / sell_levels
    )

    return {
        "levels": [
            float(x) for x in levels
        ],
        "grids": grids,
        "spacing_pct": spacing * 100,
        "net_grid_pct_est": net_cycle,
        "cash_budget_usd": cash_budget,
        "asset_budget_usd": asset_budget,
        "asset_units_est": asset_budget / price,
        "buy_order_usd": buy_order_usd,
        "sell_order_value_usd": sell_order_value_usd,
        "buy_levels": buy_levels,
        "sell_levels": sell_levels,
        "adaptive": adaptive
    }


# =========================================================
# COMPLETE COIN ANALYSIS
# =========================================================

def analyze(
    product_id: str,
    market_row: dict,
    days: int,
    granularity: int,
    capital: float,
    fee: float,
    slippage: float,
    cash_pct: float,
    min_volume: float,
    max_spread: float,
    min_depth: float
) -> dict:

    raw, candle_meta = fetch_candles(
        product_id,
        granularity,
        days
    )

    df = add_indicators(raw)

    r = df.iloc[-1]

    candle_price = float(r.close)

    if candle_price <= 0:
        raise MarketDataError("سعر الشمعة غير صالح")

    liquidity = liquidity_snapshot(
        product_id
    )

    price = (
        liquidity["last"]
        if liquidity["last"] > 0
        else candle_price
    )

    support, resistance = swing_levels(df)

    trend, technical_score = classify_trend(df)

    atr_pct = (
        float(r.atr / candle_price * 100)
        if pd.notna(r.atr) and candle_price > 0
        else np.nan
    )

    candles_24h = max(
        1,
        int(86400 / granularity)
    )

    estimated_volume = float(
        (
            df["volume"] * df["close"]
        ).tail(candles_24h).sum()
    )

    if not np.isfinite(atr_pct) or atr_pct <= 0:

        raise MarketDataError(
            "ATR غير صالح لحساب الشبكة التكيفية"
        )

    volatility_buffer = max(
        0.04,
        2.5 * atr_pct / 100
    )

    lower = min(
        support,
        candle_price * (1 - volatility_buffer)
    )

    upper = max(
        resistance,
        candle_price * (1 + volatility_buffer)
    )

    grid = calculate_grid(
        price=candle_price,
        lower=lower,
        upper=upper,
        atr_pct=atr_pct,
        capital=capital,
        fee=fee,
        slippage=slippage,
        cash_pct=cash_pct
    )

    score = technical_score

    warnings = []

    if estimated_volume < min_volume:

        warnings.append(
            "حجم التداول التقديري أقل من الحد المطلوب"
        )

        score -= 20

    spread = liquidity["spread_pct"]

    if pd.isna(spread):

        warnings.append(
            "تعذر قياس السبريد"
        )

        score -= 10

    elif spread > max_spread:

        warnings.append(
            "السبريد أعلى من الحد المسموح"
        )

        score -= 20

    depth = liquidity["total_depth_usd"]

    if depth < min_depth:

        warnings.append(
            "عمق دفتر الأوامر منخفض"
        )

        score -= 15

    if atr_pct > 8:

        warnings.append(
            "تذبذب مرتفع"
        )

        score -= 15

    if pd.notna(r.rsi) and r.rsi > 75:

        warnings.append(
            "تشبع شرائي"
        )

        score -= 10

    if trend == "هابط":

        warnings.append(
            "الاتجاه العام هابط"
        )

        score -= 20

    if grid["net_grid_pct_est"] <= 0:

        warnings.append(
            "المسافة لا تغطي الرسوم والانزلاق"
        )

        score -= 30

    if not grid["adaptive"]["economic"]:

        warnings.append(
            "المسافة الفعلية للشبكة لا تحقق هامش التكلفة"
        )

        score -= 30

    score = max(
        0,
        min(100, score)
    )

    if score >= 80:
        mode = "HIGH"

    elif score >= 65:
        mode = "MEDIUM"

    elif score >= 50:
        mode = "LOW"

    else:
        mode = "WEAK"

    if (
        score < 50
        or estimated_volume < min_volume * 0.25
        or grid["net_grid_pct_est"] <= 0
        or not grid["adaptive"]["economic"]
        or (
            pd.notna(spread)
            and spread > max_spread * 2
        )
    ):

        mode = "NO_TRADE"

    return {
        "symbol": product_id,
        "market": market_row,
        "price": price,
        "candle_close": candle_price,
        "trend": trend,
        "technical_score": technical_score,
        "score": score,
        "mode": mode,
        "support": support,
        "resistance": resistance,
        "atr_pct": atr_pct,
        "rsi": float(r.rsi) if pd.notna(r.rsi) else np.nan,
        "adx": float(r.adx) if pd.notna(r.adx) else np.nan,
        "ema20": float(r.ema20) if pd.notna(r.ema20) else np.nan,
        "ema50": float(r.ema50) if pd.notna(r.ema50) else np.nan,
        "ema200": float(r.ema200) if pd.notna(r.ema200) else np.nan,
        "macd": float(r.macd) if pd.notna(r.macd) else np.nan,
        "volume_24h_est": estimated_volume,
        "spread_pct": spread,
        "bid_depth_usd": liquidity["bid_depth_usd"],
        "ask_depth_usd": liquidity["ask_depth_usd"],
        "total_depth_usd": depth,
        "bid": liquidity["bid"],
        "ask": liquidity["ask"],
        "lower": lower,
        "upper": upper,
        "grid": grid,
        "warnings": warnings,
        "candles": len(df),
        "candle_meta": candle_meta,
        "dataframe": df,
        "last_candle_utc": df.time.iloc[-1].isoformat()
    }


# =========================================================
# RESULTS TABLE
# =========================================================

def make_scan_table(
    results: list[dict]
) -> pd.DataFrame:

    rows = []

    for r in results:

        market = r.get("market", {})

        grid = r.get("grid", {})

        adaptive = grid.get("adaptive", {})

        rows.append({

            "Pair": r.get("symbol"),

            "Mode": r.get("mode"),

            "Score": r.get("score"),

            "Trend": r.get("trend"),

            "Global Rank": market.get("market_cap_rank"),

            "Market Cap USD": market.get("market_cap"),

            "CoinGecko Volume USD": market.get("total_volume"),

            "Price USD": r.get("price"),

            "Estimated 24h Candle Volume USD": r.get("volume_24h_est"),

            "Spread %": r.get("spread_pct"),

            "Depth USD": r.get("total_depth_usd"),

            "RSI": r.get("rsi"),

            "ADX": r.get("adx"),

            "ATR %": r.get("atr_pct"),

            "Grid Count Auto": grid.get("grids"),

            "Grid Spacing %": grid.get("spacing_pct"),

            "Target Spacing %": adaptive.get("target_spacing_pct"),

            "Grid Lower": r.get("lower"),

            "Grid Upper": r.get("upper"),

            "Net Cycle % Est.": grid.get("net_grid_pct_est"),

            "Warnings": " | ".join(r.get("warnings", []))
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    return (
        df.sort_values(
            ["Score", "Global Rank"],
            ascending=[False, True],
            na_position="last"
        )
        .reset_index(drop=True)
    )


# =========================================================
# DISPLAY RESULT
# =========================================================

def show_result(r: dict) -> None:

    cols = st.columns(4)

    cols[0].metric(
        "MODE",
        r["mode"]
    )

    cols[1].metric(
        "Score",
        f'{r["score"]}/100'
    )

    cols[2].metric(
        "الاتجاه",
        r["trend"]
    )

    cols[3].metric(
        "السعر الحالي",
        f'{r["price"]:.8g} USD'
    )

    st.write(
        f'الدعم: **{r["support"]:.8g}** '
        f'| المقاومة: **{r["resistance"]:.8g}**'
    )

    st.write(
        f'Grid Lower: **{r["lower"]:.8g}** '
        f'| Grid Upper: **{r["upper"]:.8g}**'
    )

    st.write(
        f'RSI: {r["rsi"]:.2f} '
        f'| ADX: {r["adx"]:.2f} '
        f'| ATR: {r["atr_pct"]:.2f}% '
        f'| Spread: {r["spread_pct"]:.4f}%'
    )

    g = r["grid"]

    adaptive = g["adaptive"]

    st.subheader(
        "إعدادات الشبكة التكيفية"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "عدد الشبكات التلقائي",
        g["grids"]
    )

    b.metric(
        "المسافة الفعلية",
        f'{g["spacing_pct"]:.3f}%'
    )

    c.metric(
        "المسافة المستهدفة",
        f'{adaptive["target_spacing_pct"]:.3f}%'
    )

    d.metric(
        "تكلفة دورة التداول",
        f'{adaptive["cost_pct"]:.3f}%'
    )

    st.write(
        f'صافي دورة الشبكة التقديري: '
        f'**{g["net_grid_pct_est"]:.3f}%**'
    )

    st.write(
        f'النقد: {g["cash_budget_usd"]:.2f} USD '
        f'| قيمة مخزون الأصل: '
        f'{g["asset_budget_usd"]:.2f} USD'
    )

    st.write(
        f'كمية الأصل التقديرية: '
        f'{g["asset_units_est"]:.8g}'
    )

    st.dataframe(
        pd.DataFrame({
            "Grid level USD": g["levels"]
        }),
        use_container_width=True,
        hide_index=True
    )

    if r["warnings"]:

        st.warning(
            " | ".join(r["warnings"])
        )


# =========================================================
# COIN INTELLIGENCE
# =========================================================

def coin_intelligence(r: dict) -> None:

    st.subheader(
        "Coin Intelligence"
    )

    market = r["market"]

    df = r["dataframe"]

    meta = r["candle_meta"]

    grid = r["grid"]

    a, b, c, d = st.columns(4)

    rank = market.get("market_cap_rank")

    market_cap = market.get("market_cap")

    market_volume = market.get("total_volume")

    change = market.get("price_change_percentage_24h")

    a.metric(
        "الترتيب العالمي",
        f"#{int(rank)}" if pd.notna(rank) else "غير متاح"
    )

    b.metric(
        "Market Cap",
        f"${market_cap:,.0f}" if pd.notna(market_cap) else "غير متاح"
    )

    c.metric(
        "حجم التداول العالمي",
        f"${market_volume:,.0f}" if pd.notna(market_volume) else "غير متاح"
    )

    d.metric(
        "تغير 24 ساعة",
        f"{change:.2f}%" if pd.notna(change) else "غير متاح"
    )

    st.divider()

    st.markdown("### بيانات العملة")

    st.json({

        "CoinGecko ID": market.get("coingecko_id"),

        "CoinGecko Name": market.get("name"),

        "CoinGecko Symbol": market.get("symbol"),

        "Coinbase Pair": r["symbol"],

        "Current Price USD": r["price"],

        "Last Candle Close": r["candle_close"],

        "Support": r["support"],

        "Resistance": r["resistance"],

        "Grid Lower": r["lower"],

        "Grid Upper": r["upper"]

    })

    st.markdown("### المؤشرات")

    st.json({

        "EMA20": r["ema20"],

        "EMA50": r["ema50"],

        "EMA200": r["ema200"],

        "RSI14": r["rsi"],

        "MACD": r["macd"],

        "ADX14": r["adx"],

        "ATR Percent": r["atr_pct"]

    })

    st.markdown("### السيولة")

    st.json({

        "Estimated 24h Volume USD": r["volume_24h_est"],

        "Bid": r["bid"],

        "Ask": r["ask"],

        "Spread Percent": r["spread_pct"],

        "Bid Depth USD": r["bid_depth_usd"],

        "Ask Depth USD": r["ask_depth_usd"],

        "Total Depth USD": r["total_depth_usd"]

    })

    st.markdown("### إعدادات الشبكة التكيفية")

    st.json({

        "Automatic Grid Count": grid["grids"],

        "Actual Spacing Percent": grid["spacing_pct"],

        "Target Spacing Percent": grid["adaptive"]["target_spacing_pct"],

        "Trading Cost Percent": grid["adaptive"]["cost_pct"],

        "Net Cycle Estimate Percent": grid["net_grid_pct_est"],

        "Cash Budget USD": grid["cash_budget_usd"],

        "Asset Budget USD": grid["asset_budget_usd"],

        "Estimated Asset Units": grid["asset_units_est"]

    })

    st.divider()

    st.markdown("### بيانات الشموع")

    st.write(
        f'الفريم: {meta["granularity_seconds"]} ثانية'
    )

    st.write(
        f'المطلوب: {meta["requested_candles"]}'
    )

    st.write(
        f'صفوف المصدر: {meta["source_rows"]}'
    )

    st.write(
        f'الشموع المكتملة المستخدمة: {meta["completed_candles"]}'
    )

    st.write(
        f'الفجوات الزمنية التقديرية: {meta["missing_intervals"]}'
    )

    st.write(
        f'أقدم شمعة: {meta["first_candle"]}'
    )

    st.write(
        f'أحدث شمعة: {meta["last_candle"]}'
    )

    view = st.selectbox(
        "عرض سجل الشموع",
        ["آخر 100 شمعة", "كل الشموع"],
        key="intel_candles"
    )

    shown = (
        df.tail(100)
        if view == "آخر 100 شمعة"
        else df
    )

    st.dataframe(
        shown,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "تحميل الشموع CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        f'{r["symbol"]}_candles.csv',
        "text/csv"
    )


# =========================================================
# MAIN APP
# =========================================================

def main():

    st.set_page_config(
        page_title="Spot Grid Research PRO",
        page_icon="📊",
        layout="wide"
    )

    st.title(
        "Spot Grid Research PRO"
    )

    st.caption(
        f"Version {APP_VERSION} | Adaptive Spot Grid "
        "— تحليل فقط، دون تنفيذ صفقات."
    )

    with st.sidebar:

        st.header("إعدادات المحرك")

        days = st.selectbox(
            "الفترة التاريخية بالأيام",
            [30, 60, 90, 180, 365],
            index=3
        )

        timeframe = st.selectbox(
            "الفريم الزمني",
            ["1 ساعة", "4 ساعات", "1 يوم"],
            index=0
        )

        granularity = {
            "1 ساعة": 3600,
            "4 ساعات": 21600,
            "1 يوم": 86400
        }[timeframe]

        capital = st.number_input(
            "رأس المال الإجمالي USD",
            min_value=50.0,
            value=1000.0,
            step=50.0
        )

        cash_pct = st.slider(
            "النقد % — والباقي مخزون أصل",
            10,
            90,
            50
        )

        fee = st.number_input(
            "رسوم كل جانب",
            0.0,
            0.03,
            0.006,
            0.0005,
            format="%.4f"
        )

        slippage = st.number_input(
            "الانزلاق لكل جانب",
            0.0,
            0.03,
            0.001,
            0.0005,
            format="%.4f"
        )

        top_n = st.slider(
            "عدد العملات العالمية",
            20,
            100,
            100,
            10
        )

        scan_limit = st.slider(
            "عدد أزواج Coinbase للفحص",
            5,
            100,
            30,
            5
        )

        min_volume = st.number_input(
            "أقل حجم تداول تقديري USD",
            10000.0,
            10000000.0,
            250000.0,
            25000.0
        )

        max_spread = st.number_input(
            "أقصى سبريد %",
            0.01,
            5.0,
            0.50,
            0.05
        )

        min_depth = st.number_input(
            "أقل عمق دفتر أوامر USD",
            1000.0,
            1000000.0,
            10000.0,
            1000.0
        )

    st.info(
        "عدد الشبكات والمسافة بيتحسبوا تلقائيًا حسب ATR ونطاق السعر "
        "والرسوم والانزلاق. الحدود الداخلية 3 إلى 30 شبكة."
    )

    tabs = st.tabs([
        "المسح العالمي",
        "تحليل زوج يدوي",
        "Coin Intelligence"
    ])

    # =====================================================
    # GLOBAL SCAN
    # =====================================================

    with tabs[0]:

        if st.button(
            "ابدأ فحص العملات",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "تحميل العملات العالمية وأزواج Coinbase..."
                ):

                    global_coins = get_global_top_coins(
                        top_n
                    )

                    products = get_coinbase_products()

                    matched = match_global_coins(
                        global_coins,
                        products
                    )

                if matched.empty:

                    st.error(
                        "لا توجد أزواج مطابقة بين CoinGecko وCoinbase USD."
                    )

                else:

                    total_available = len(matched)

                    scan_count = min(
                        scan_limit,
                        total_available
                    )

                    matched = matched.head(
                        scan_count
                    ).copy()

                    st.info(
                        f"الأزواج المطابقة: {total_available} "
                        f"| الأزواج المختارة للفحص: {scan_count}"
                    )

                    results = []

                    progress = st.progress(0)

                    status = st.empty()

                    for i, (_, row) in enumerate(
                        matched.iterrows(),
                        start=1
                    ):

                        # معرف Coinbase الصحيح
                        pair = str(
                            row["product_id"]
                        ).strip().upper()

                        status.write(
                            f"تحليل {pair} — {i}/{scan_count}"
                        )

                        try:

                            result = analyze(

                                product_id=pair,

                                market_row=row.to_dict(),

                                days=days,

                                granularity=granularity,

                                capital=capital,

                                fee=fee,

                                slippage=slippage,

                                cash_pct=cash_pct,

                                min_volume=min_volume,

                                max_spread=max_spread,

                                min_depth=min_depth

                            )

                            results.append(result)

                        except Exception as exc:

                            results.append({

                                "symbol": pair,

                                "mode": "ERROR",

                                "score": 0,

                                "trend": "غير متاح",

                                "warnings": [str(exc)],

                                "market": row.to_dict()

                            })

                        progress.progress(
                            int(i / scan_count * 100)
                        )

                    status.empty()

                    progress.empty()

                    st.session_state["scan_results"] = results

                    st.session_state["scan_table"] = (
                        make_scan_table(results)
                    )

                    successful = sum(
                        1 for r in results
                        if r.get("mode") != "ERROR"
                    )

                    failed = len(results) - successful

                    st.success(
                        f"انتهى الفحص: {successful} ناجح "
                        f"| {failed} فشل"
                    )

            except Exception as exc:

                st.error(
                    f"فشل المسح: {exc}"
                )

        if "scan_table" in st.session_state:

            st.subheader(
                "ترتيب العملات"
            )

            st.dataframe(
                st.session_state["scan_table"],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "تحميل نتائج الفحص CSV",

                st.session_state["scan_table"]
                .to_csv(index=False)
                .encode("utf-8-sig"),

                "spot_grid_scan.csv",

                "text/csv"
            )

            candidates = [

                r for r in st.session_state["scan_results"]

                if r.get("mode") not in ("ERROR", "NO_TRADE")

            ]

            if candidates:

                best = max(
                    candidates,
                    key=lambda x: x.get("score", 0)
                )

                st.success(
                    f'أفضل مرشح: {best["symbol"]} '
                    f'| {best["mode"]} '
                    f'| Score {best["score"]}/100 '
                    f'| Grids {best["grid"]["grids"]}'
                )

                if st.button(
                    "اختيار العملة لعرض بياناتها"
                ):

                    st.session_state[
                        "selected_coin"
                    ] = best

            else:

                st.error(
                    "NO TRADE — لا توجد عملة اجتازت الشروط."
                )

    # =====================================================
    # MANUAL ANALYSIS
    # =====================================================

    with tabs[1]:

        pair = st.text_input(
            "زوج Coinbase USD",
            "BTC-USD"
        ).strip().upper()

        if st.button(
            "حلّل الزوج",
            use_container_width=True
        ):

            try:

                products = get_coinbase_products()

                available = set(
                    products["id"].tolist()
                )

                if pair not in available:

                    st.error(
                        "الزوج غير متاح على Coinbase USD."
                    )

                else:

                    base = pair.split("-")[0]

                    manual_market = {

                        "coingecko_id": None,

                        "name": base,

                        "symbol": base.lower(),

                        "market_cap_rank": np.nan,

                        "market_cap": np.nan,

                        "total_volume": np.nan,

                        "price_change_percentage_24h": np.nan

                    }

                    with st.spinner(
                        "جاري التحليل..."
                    ):

                        result = analyze(

                            product_id=pair,

                            market_row=manual_market,

                            days=days,

                            granularity=granularity,

                            capital=capital,

                            fee=fee,

                            slippage=slippage,

                            cash_pct=cash_pct,

                            min_volume=min_volume,

                            max_spread=max_spread,

                            min_depth=min_depth

                        )

                    st.session_state[
                        "manual_result"
                    ] = result

                    st.session_state[
                        "selected_coin"
                    ] = result

            except Exception as exc:

                st.error(str(exc))

        if "manual_result" in st.session_state:

            show_result(
                st.session_state["manual_result"]
            )

    # =====================================================
    # COIN INTELLIGENCE
    # =====================================================

    with tabs[2]:

        selected = st.session_state.get(
            "selected_coin"
        )

        if selected:

            show_result(selected)

            st.divider()

            coin_intelligence(selected)

        else:

            st.info(
                "اعمل فحص للعملات أو حلّل زوج يدويًا "
                "لعرض بيانات العملة هنا."
            )


if __name__ == "__main__":

    main()
