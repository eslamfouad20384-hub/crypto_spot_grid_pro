
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

APP_VERSION = "3.3"

COINBASE_API = "https://api.exchange.coinbase.com"
COINGECKO_API = "https://api.coingecko.com/api/v3"

TIMEOUT = 18
STABLES = {"USDC", "USDT", "DAI", "USDP", "PYUSD", "EURC", "GUSD"}

MIN_GRIDS, MAX_GRIDS = 3, 30

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": f"SpotGridResearchPRO/{APP_VERSION}",
    "Accept": "application/json"
})

TIMEFRAMES = {
    "15m": {"granularity": 900, "days": 14, "weight": 0.15, "minimum": 80},
    "1h": {"granularity": 3600, "days": 60, "weight": 0.25, "minimum": 80},
    "4h": {"granularity": 21600, "days": 180, "weight": 0.30, "minimum": 80},
    "1d": {"granularity": 86400, "days": 365, "weight": 0.30, "minimum": 80},
}


class MarketDataError(RuntimeError):
    pass


# =========================================================
# HTTP ENGINE
# =========================================================

def request_json(url: str, params: dict | None = None) -> Any:
    last_error = None

    for attempt in range(4):
        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=TIMEOUT
            )

            if response.status_code in (429, 500, 502, 503, 504):
                last_error = MarketDataError(
                    f"HTTP {response.status_code}: {response.text[:150]}"
                )
                if attempt < 3:
                    time.sleep(min(2 ** attempt, 8))
                    continue

            response.raise_for_status()
            return response.json()

        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt, 8))

        except ValueError as exc:
            raise MarketDataError(
                "المصدر رجّع JSON غير صالح"
            ) from exc

    raise MarketDataError(
        f"فشل الاتصال بالمصدر: {last_error}"
    ) from last_error


def cb_get(path: str, params: dict | None = None) -> Any:
    return request_json(COINBASE_API + path, params)


# =========================================================
# COINGECKO INTELLIGENCE ENGINE — NEW 3.3
# =========================================================

def valid_number(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def empty_coin_market(symbol: str, reason: str = "") -> dict:
    return {
        "coingecko_id": None,
        "name": symbol,
        "symbol": symbol.lower(),
        "market_cap_rank": np.nan,
        "market_cap": np.nan,
        "total_volume": np.nan,
        "price_change_percentage_24h": np.nan,
        "coin_data_status": "UNAVAILABLE",
        "coin_data_message": reason
    }


@st.cache_data(ttl=900, show_spinner=False)
def search_coingecko_coin(symbol: str) -> dict:
    """
    البحث عن العملة باستخدام الرمز.
    لا يتم اعتبار أول نتيجة صحيحة إلا بعد
    مطابقة الرمز بشكل كامل.
    """

    symbol = str(symbol).strip().lower()

    if not symbol:
        return empty_coin_market(symbol, "رمز العملة فارغ")

    data = request_json(
        f"{COINGECKO_API}/search",
        {"query": symbol}
    )

    coins = data.get("coins", [])

    exact = [
        x for x in coins
        if str(x.get("symbol", "")).lower() == symbol
    ]

    if not exact:
        return empty_coin_market(
            symbol,
            "لم يتم العثور على عملة مطابقة في CoinGecko"
        )

    # ترتيب نتائج العملات حسب ترتيبها العالمي.
    exact.sort(
        key=lambda x: (
            x.get("market_cap_rank")
            if isinstance(x.get("market_cap_rank"), (int, float))
            else 10**12
        )
    )

    selected = exact[0]

    return {
        "coingecko_id": selected.get("id"),
        "name": selected.get("name"),
        "symbol": symbol,
        "market_cap_rank": selected.get("market_cap_rank", np.nan),
        "ambiguous": len(exact) > 1,
        "matches": len(exact)
    }


@st.cache_data(ttl=900, show_spinner=False)
def fetch_coin_market_by_id(coin_id: str) -> dict:
    """
    جلب البيانات باستخدام CoinGecko ID.
    """

    if not coin_id:
        raise MarketDataError("CoinGecko ID غير موجود")

    data = request_json(
        f"{COINGECKO_API}/coins/markets",
        {
            "vs_currency": "usd",
            "ids": coin_id,
            "sparkline": "false",
            "price_change_percentage": "24h"
        }
    )

    if not isinstance(data, list) or not data:
        raise MarketDataError(
            "CoinGecko لم يرجع بيانات العملة المطلوبة"
        )

    row = data[0]

    return {
        "coingecko_id": row.get("id"),
        "name": row.get("name"),
        "symbol": str(row.get("symbol", "")).upper(),
        "market_cap_rank": row.get("market_cap_rank", np.nan),
        "market_cap": row.get("market_cap", np.nan),
        "total_volume": row.get("total_volume", np.nan),
        "price_change_percentage_24h":
            row.get("price_change_percentage_24h", np.nan),
        "coin_data_status": "OK",
        "coin_data_message": ""
    }


def normalize_market_data(market: dict, symbol: str) -> dict:
    """
    توحيد بيانات العملة القادمة من المسح العالمي
    أو التحليل اليدوي.
    """

    result = empty_coin_market(symbol)

    if not isinstance(market, dict):
        return result

    result.update(market)

    result["symbol"] = str(
        result.get("symbol") or symbol
    ).upper()

    return result


def get_coin_intelligence(
    symbol: str,
    market: dict | None = None
) -> dict:
    """
    محرك مستقل لجلب بيانات CoinGecko.

    الأولوية:
    1- CoinGecko ID الموجود بالفعل.
    2- البحث بالرمز.
    3- جلب تفاصيل العملة بالمعرف.
    """

    market = normalize_market_data(market or {}, symbol)

    coin_id = market.get("coingecko_id")

    if coin_id and str(coin_id).lower() != "none":
        try:
            fresh = fetch_coin_market_by_id(str(coin_id))
            return fresh

        except Exception as exc:
            # نحتفظ بالبيانات القديمة لو موجودة.
            if any(
                valid_number(market.get(k))
                for k in (
                    "market_cap",
                    "total_volume",
                    "market_cap_rank"
                )
            ):
                market["coin_data_status"] = "STALE"
                market["coin_data_message"] = (
                    f"تعذر تحديث البيانات؛ آخر بيانات محفوظة مستخدمة: {exc}"
                )
                return market

    try:
        found = search_coingecko_coin(symbol)

        found_id = found.get("coingecko_id")

        if not found_id:
            market["coin_data_status"] = "UNAVAILABLE"
            market["coin_data_message"] = found.get(
                "coin_data_message",
                "العملة غير مدرجة"
            )
            return market

        fresh = fetch_coin_market_by_id(found_id)

        if found.get("ambiguous"):
            fresh["coin_data_message"] = (
                f"تم العثور على {found['matches']} عملات بنفس الرمز. "
                "تم اختيار العملة الأعلى ترتيبًا عالميًا؛ "
                "يرجى مراجعة الاسم والمعرف."
            )
            fresh["coin_data_status"] = "AMBIGUOUS"

        return fresh

    except Exception as exc:
        market["coin_data_status"] = "ERROR"
        market["coin_data_message"] = str(exc)
        return market


# =========================================================
# GLOBAL MARKET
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

    cols = [
        "id", "symbol", "name",
        "current_price", "market_cap",
        "market_cap_rank", "total_volume",
        "price_change_percentage_24h"
    ]

    for c in cols:
        if c not in df:
            df[c] = np.nan

    df = df[cols].copy()

    df["symbol"] = (
        df["symbol"].astype(str).str.upper().str.strip()
    )

    df["id"] = df["id"].astype(str)

    return df


@st.cache_data(ttl=900, show_spinner=False)
def get_coinbase_products() -> pd.DataFrame:

    df = pd.DataFrame(cb_get("/products"))

    required = {
        "id", "base_currency",
        "quote_currency", "status"
    }

    if df.empty or not required.issubset(df.columns):
        raise MarketDataError(
            "تعذر قراءة قائمة أزواج Coinbase"
        )

    for c in (
        "base_currency",
        "quote_currency",
        "status"
    ):
        df[c] = (
            df[c].astype(str).str.upper().str.strip()
        )

    df = df[
        (df.quote_currency == "USD")
        & (df.status == "ONLINE")
        & (~df.base_currency.isin(STABLES))
    ].copy()

    return (
        df.drop_duplicates("id")
        .sort_values("id")
        .reset_index(drop=True)
    )


def match_global_coins(
    global_coins: pd.DataFrame,
    products: pd.DataFrame
) -> pd.DataFrame:

    if global_coins.empty or products.empty:
        return pd.DataFrame()

    coins = global_coins.rename(
        columns={"id": "coingecko_id"}
    ).copy()

    pairs = products.rename(
        columns={"id": "product_id"}
    ).copy()

    coins["symbol"] = (
        coins.symbol.astype(str).str.upper().str.strip()
    )

    pairs["base_currency"] = (
        pairs.base_currency.astype(str).str.upper().str.strip()
    )

    pairs["product_id"] = (
        pairs.product_id.astype(str).str.upper().str.strip()
    )

    merged = coins.merge(
        pairs[["product_id", "base_currency"]],
        left_on="symbol",
        right_on="base_currency",
        how="inner"
    )

    if merged.empty:
        return merged

    # منع تكرار الزوج.
    merged = merged.drop_duplicates("product_id")

    if "market_cap_rank" in merged:
        merged = merged.sort_values(
            "market_cap_rank",
            na_position="last"
        )

    return merged.reset_index(drop=True)


# =========================================================
# CANDLE ENGINE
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
        raise ValueError("الفريم الزمني غير مدعوم")

    if days <= 0:
        raise ValueError("الفترة التاريخية غير صالحة")

    now = int(time.time())

    requested = min(
        max(int(days * 86400 / granularity), 80),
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
                    cursor, timezone.utc
                ).isoformat(),
                "end": datetime.fromtimestamp(
                    end, timezone.utc
                ).isoformat()
            }
        )

        api_requests += 1

        if payload:
            part = pd.DataFrame(
                payload,
                columns=[
                    "epoch", "low", "high",
                    "open", "close", "volume"
                ]
            )
            frames.append(part)

        cursor = end

        if cursor < now:
            time.sleep(0.12)

    if not frames:
        raise MarketDataError(
            f"لا توجد شموع للزوج {product_id}"
        )

    df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("epoch")
        .sort_values("epoch")
        .reset_index(drop=True)
    )

    for c in [
        "epoch", "low", "high",
        "open", "close", "volume"
    ]:
        df[c] = pd.to_numeric(
            df[c], errors="coerce"
        )

    df["time"] = pd.to_datetime(
        df.pop("epoch"),
        unit="s",
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "time", "low", "high",
            "open", "close", "volume"
        ]
    )

    df = df[
        (df.low > 0)
        & (df.high >= df.low)
        & (df.open > 0)
        & (df.close > 0)
        & (df.volume >= 0)
    ]

    df = (
        df.drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
    )

    source_rows = len(df)

    if (
        not df.empty
        and df.time.iloc[-1]
        + pd.Timedelta(seconds=granularity)
        > pd.Timestamp.now(tz="UTC")
    ):
        df = df.iloc[:-1].copy()

    df = df.reset_index(drop=True)

    if len(df) < 80:
        raise MarketDataError(
            f"الشموع المكتملة المتاحة {len(df)} فقط؛ الحد الأدنى 80"
        )

    gaps = (
        df.time.diff()
        .dt.total_seconds()
        .dropna()
    )

    missing = (
        int(
            np.maximum(
                0,
                np.round(gaps / granularity) - 1
            ).sum()
        )
        if len(gaps) else 0
    )

    meta = {
        "requested_candles": requested,
        "source_rows": source_rows,
        "completed_candles": len(df),
        "missing_intervals": missing,
        "api_requests": api_requests,
        "granularity_seconds": granularity,
        "first_candle": df.time.iloc[0].isoformat(),
        "last_candle": df.time.iloc[-1].isoformat(),
        "coverage_ratio": round(
            len(df) / max(1, requested), 4
        )
    }

    return df, meta


# =========================================================
# TECHNICAL INDICATORS
# =========================================================

def wilder(
    series: pd.Series,
    period: int
) -> pd.Series:

    values = pd.to_numeric(
        series, errors="coerce"
    ).astype(float)

    out = pd.Series(
        np.nan,
        index=values.index,
        dtype=float
    )

    valid = values.dropna()

    if len(valid) < period:
        return out

    first_pos = values.index.get_loc(
        valid.index[period - 1]
    )

    previous = float(
        valid.iloc[:period].mean()
    )

    out.iloc[first_pos] = previous

    for pos in range(first_pos + 1, len(values)):

        cur = values.iloc[pos]

        if pd.notna(cur):
            previous = (
                previous * (period - 1)
                + float(cur)
            ) / period

            out.iloc[pos] = previous

    return out


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:

    x = df.copy()
    close = x.close

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    ag = wilder(gain, 14)
    al = wilder(loss, 14)

    rs = ag / al.replace(0, np.nan)

    x["rsi"] = (
        100 - 100 / (1 + rs)
    ).mask(
        (al == 0) & (ag > 0), 100
    ).mask(
        (ag == 0) & (al > 0), 0
    ).mask(
        (ag == 0) & (al == 0), 50
    )

    for p in (20, 50, 200):
        x[f"ema{p}"] = close.ewm(
            span=p,
            adjust=False,
            min_periods=p
        ).mean()

    fast = close.ewm(
        span=12, adjust=False, min_periods=12
    ).mean()

    slow = close.ewm(
        span=26, adjust=False, min_periods=26
    ).mean()

    x["macd"] = fast - slow

    x["macd_signal"] = x.macd.ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    x["macd_hist"] = (
        x.macd - x.macd_signal
    )

    pc = close.shift(1)

    tr = pd.concat(
        [
            x.high - x.low,
            (x.high - pc).abs(),
            (x.low - pc).abs()
        ],
        axis=1
    ).max(axis=1)

    x["atr"] = wilder(tr, 14)

    up = x.high.diff()
    down = -x.low.diff()

    plus_dm = up.where(
        (up > down) & (up > 0), 0.0
    )

    minus_dm = down.where(
        (down > up) & (down > 0), 0.0
    )

    plus_di = (
        100 * wilder(plus_dm, 14)
        / x.atr.replace(0, np.nan)
    )

    minus_di = (
        100 * wilder(minus_dm, 14)
        / x.atr.replace(0, np.nan)
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    x["plus_di"] = plus_di
    x["minus_di"] = minus_di
    x["adx"] = wilder(dx, 14)

    x["vol_ma20"] = x.volume.rolling(
        20, min_periods=20
    ).mean()

    x["daily_return"] = close.pct_change()

    return x


def swing_levels(
    df: pd.DataFrame,
    window: int = 5
) -> tuple[float, float]:

    x = df.tail(300).reset_index(drop=True)

    if len(x) < 2 * window + 1:
        raise MarketDataError(
            "بيانات غير كافية لحساب الدعم والمقاومة"
        )

    highs = x.high.to_numpy()
    lows = x.low.to_numpy()

    peaks, troughs = [], []

    for i in range(window, len(x) - window):

        if highs[i] >= np.max(
            highs[i-window:i+window+1]
        ):
            peaks.append(float(highs[i]))

        if lows[i] <= np.min(
            lows[i-window:i+window+1]
        ):
            troughs.append(float(lows[i]))

    p = float(x.close.iloc[-1])

    supports = [v for v in troughs if v < p]
    resistances = [v for v in peaks if v > p]

    support = (
        max(supports)
        if supports
        else float(x.low.tail(30).min())
    )

    resistance = (
        min(resistances)
        if resistances
        else float(x.high.tail(30).max())
    )

    if not 0 < support < p:
        support = min(
            float(x.low.tail(30).min()),
            p * .97
        )

    if resistance <= p:
        resistance = max(
            float(x.high.tail(30).max()),
            p * 1.03
        )

    return support, resistance


def classify_trend(
    df: pd.DataFrame
) -> tuple[str, int]:

    r = df.iloc[-1]
    bull = bear = 0

    if pd.notna(r.ema200):
        bull += 25 if r.close > r.ema200 else 0
        bear += 25 if r.close < r.ema200 else 0

    if pd.notna(r.ema50) and pd.notna(r.ema200):
        bull += 15 if r.ema50 > r.ema200 else 0
        bear += 15 if r.ema50 < r.ema200 else 0

    if pd.notna(r.ema20) and pd.notna(r.ema50):
        bull += 15 if r.ema20 > r.ema50 else 0
        bear += 15 if r.ema20 < r.ema50 else 0

    if pd.notna(r.macd) and pd.notna(r.macd_signal):
        bull += 15 if r.macd > r.macd_signal else 0
        bear += 15 if r.macd < r.macd_signal else 0

    if pd.notna(r.rsi):
        bull += 15 if 50 <= r.rsi <= 68 else (5 if r.rsi > 68 else 0)
        bear += 15 if r.rsi < 45 else 0

    if pd.notna(r.adx) and r.adx >= 20:
        if pd.notna(r.plus_di) and pd.notna(r.minus_di):
            bull += 15 if r.plus_di > r.minus_di else 0
            bear += 15 if r.minus_di > r.plus_di else 0

    net = int(
        np.clip(50 + (bull - bear) / 2, 0, 100)
    )

    trend = (
        "صاعد" if net >= 65
        else "هابط" if net <= 35
        else "عرضي/مختلط"
    )

    return trend, net


# =========================================================
# LIQUIDITY
# =========================================================

@st.cache_data(ttl=60, show_spinner=False)
def get_ticker(product_id: str) -> dict:
    d = cb_get(f"/products/{product_id}/ticker")
    return d if isinstance(d, dict) else {}


@st.cache_data(ttl=60, show_spinner=False)
def get_order_book(product_id: str) -> dict:
    d = cb_get(
        f"/products/{product_id}/book",
        {"level": 2}
    )
    return d if isinstance(d, dict) else {}


def liquidity_snapshot(product_id: str) -> dict:

    ticker = get_ticker(product_id)
    book = get_order_book(product_id)

    def num(v):
        try:
            return float(v or 0)
        except (TypeError, ValueError):
            return 0.0

    bid = num(ticker.get("bid"))
    ask = num(ticker.get("ask"))
    last = num(ticker.get("price"))

    spread = np.nan

    if bid > 0 and ask >= bid and (bid + ask) > 0:
        spread = (
            (ask - bid) / ((ask + bid) / 2) * 100
        )

    def depth(levels):

        total = 0.0

        for level in levels[:20]:
            try:
                p = num(level[0])
                q = num(level[1])

                if p > 0 and q > 0:
                    total += p * q

            except (
                TypeError, ValueError,
                IndexError
            ):
                pass

        return total

    bd = depth(book.get("bids", []))
    ad = depth(book.get("asks", []))

    return {
        "last": last,
        "bid": bid,
        "ask": ask,
        "spread_pct": spread,
        "bid_depth_usd": bd,
        "ask_depth_usd": ad,
        "total_depth_usd": bd + ad
    }


# =========================================================
# ADAPTIVE GRID ENGINE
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
        0 <= fee < .1
        and 0 <= slippage < .1
    ):
        raise ValueError(
            "الرسوم أو الانزلاق غير صالح"
        )

    if not np.isfinite(atr_pct) or atr_pct <= 0:
        raise ValueError(
            "بيانات ATR غير كافية"
        )

    cost = (
        (
            (1 + fee) * (1 + slippage)
            / ((1 - fee) * (1 - slippage))
        ) - 1
    ) * 100

    target = min(
        5.0,
        max(cost * 1.35, atr_pct * .80, .50)
    )

    raw = (
        math.log(upper / lower)
        / math.log(1 + target / 100)
    )

    grids = int(
        np.clip(
            math.floor(raw),
            min_grids,
            max_grids
        )
    )

    levels = np.geomspace(
        lower, upper, grids + 1
    )

    spacing = (
        (levels[1] / levels[0] - 1) * 100
    )

    net = (
        (
            (1 + spacing / 100)
            * (1 - fee)
            * (1 - slippage)
            / ((1 + fee) * (1 + slippage))
        ) - 1
    ) * 100

    return {
        "grids": grids,
        "target_spacing_pct": target,
        "actual_spacing_pct": spacing,
        "cost_pct": cost,
        "range_pct": (upper / lower - 1) * 100,
        "net_grid_pct_est": net,
        "economic": net > 0.10,
        "min_grids": min_grids,
        "max_grids": max_grids
    }


def calculate_grid(
    price: float,
    lower: float,
    upper: float,
    atr_pct: float,
    capital: float,
    fee: float,
    slippage: float,
    cash_pct: float,
    buy_allowed: bool = True
) -> dict:

    if capital <= 0:
        raise ValueError("رأس المال غير صالح")

    if not 0 < cash_pct < 100:
        raise ValueError("نسبة النقد غير صالحة")

    a = adaptive_grid_count(
        lower, upper, price,
        atr_pct, fee, slippage
    )

    levels = np.geomspace(
        lower, upper, a["grids"] + 1
    )

    buys = [
        float(v) for v in levels
        if v < price
    ]

    sells = [
        float(v) for v in levels
        if v > price
    ]

    cash = capital * cash_pct / 100
    asset = capital - cash

    if not buy_allowed:
        buys = []

    buy_cash = cash if buys else 0.0
    sell_asset = asset if sells else 0.0

    return {
        "levels": [float(v) for v in levels],
        "buy_levels_prices": buys,
        "sell_levels_prices": sells,
        "grids": a["grids"],
        "spacing_pct": a["actual_spacing_pct"],
        "net_grid_pct_est": a["net_grid_pct_est"],
        "cash_budget_usd": cash,
        "asset_budget_usd": asset,
        "asset_units_est": asset / price,
        "buy_order_usd": buy_cash / len(buys) if buys else 0.0,
        "sell_order_value_usd": sell_asset / len(sells) if sells else 0.0,
        "buy_levels": len(buys),
        "sell_levels": len(sells),
        "buy_allowed": buy_allowed,
        "adaptive": a
    }


# =========================================================
# MULTI TIMEFRAME
# =========================================================

def _tf_snapshot(df: pd.DataFrame) -> dict:

    x = add_indicators(df)
    trend, score = classify_trend(x)
    r = x.iloc[-1]

    atr_pct = (
        float(r.atr / r.close * 100)
        if pd.notna(r.atr) and r.close > 0
        else np.nan
    )

    return {
        "dataframe": x,
        "trend": trend,
        "score": score,
        "close": float(r.close),
        "rsi": float(r.rsi) if pd.notna(r.rsi) else np.nan,
        "adx": float(r.adx) if pd.notna(r.adx) else np.nan,
        "atr_pct": atr_pct,
        "ema20": float(r.ema20) if pd.notna(r.ema20) else np.nan,
        "ema50": float(r.ema50) if pd.notna(r.ema50) else np.nan,
        "ema200": float(r.ema200) if pd.notna(r.ema200) else np.nan,
        "macd_hist": float(r.macd_hist) if pd.notna(r.macd_hist) else np.nan
    }


def fetch_multi_timeframes(
    product_id: str
) -> tuple[dict, dict]:

    snapshots, metas, errors = {}, {}, {}

    for name, cfg in TIMEFRAMES.items():

        try:
            raw, meta = fetch_candles(
                product_id,
                cfg["granularity"],
                cfg["days"]
            )

            if len(raw) < cfg["minimum"]:
                raise MarketDataError(
                    f"بيانات {name} أقل من الحد الأدنى"
                )

            snapshots[name] = _tf_snapshot(raw)
            metas[name] = meta

        except Exception as exc:
            errors[name] = str(exc)

    missing_required = [
        x for x in ("1h", "4h", "1d")
        if x not in snapshots
    ]

    if missing_required:
        raise MarketDataError(
            "فشل تحميل فريمات أساسية: "
            + ", ".join(missing_required)
            + " | "
            + " ; ".join(errors.values())
        )

    return snapshots, {
        "timeframes": metas,
        "errors": errors
    }


def classify_market_regime(tfs: dict) -> dict:

    names = [
        n for n in TIMEFRAMES
        if n in tfs
    ]

    weighted = sum(
        (
            1 if tfs[n]["trend"] == "صاعد"
            else -1 if tfs[n]["trend"] == "هابط"
            else 0
        ) * TIMEFRAMES[n]["weight"]
        for n in names
    )

    alignment = sum(
        TIMEFRAMES[n]["weight"]
        for n in names
        if tfs[n]["trend"] == "صاعد"
    )

    bearish = sum(
        TIMEFRAMES[n]["weight"]
        for n in names
        if tfs[n]["trend"] == "هابط"
    )

    four = tfs["4h"]
    daily = tfs["1d"]

    danger = (
        (
            daily["trend"] == "هابط"
            and four["trend"] == "هابط"
        )
        or daily["score"] <= 25
        or four["atr_pct"] > 10
    )

    if danger:
        regime = "DANGER"

    elif weighted >= .50 and alignment >= .60:
        regime = "STRONG"

    elif weighted >= .10 and bearish < .35:
        regime = "NORMAL"

    else:
        regime = "WEAK"

    buy_allowed = (
        regime in ("STRONG", "NORMAL")
        and four["trend"] != "هابط"
        and daily["trend"] != "هابط"
    )

    timing = tfs.get(
        "15m", {}
    ).get("trend", "غير متاح")

    if timing == "هابط":
        buy_allowed = False

    return {
        "regime": regime,
        "weighted_direction": weighted,
        "bullish_weight": alignment,
        "bearish_weight": bearish,
        "buy_allowed": buy_allowed,
        "timing": timing,
        "alignment": (
            "متوافق صعوديًا"
            if alignment >= .65 and bearish <= .15
            else "متوافق هبوطيًا"
            if bearish >= .65 and alignment <= .15
            else "مختلط"
        )
    }


# =========================================================
# MAIN ANALYSIS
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

    tfs, tf_meta = fetch_multi_timeframes(product_id)

    hourly = tfs["1h"]
    df = hourly["dataframe"]
    r = df.iloc[-1]

    liquidity = liquidity_snapshot(product_id)

    candle_price = float(r.close)

    price = (
        liquidity["last"]
        if liquidity["last"] > 0
        else candle_price
    )

    if price <= 0:
        raise MarketDataError(
            "السعر الحالي غير صالح"
        )

    support, resistance = swing_levels(
        tfs["4h"]["dataframe"]
    )

    atr_pct = hourly["atr_pct"]

    if not np.isfinite(atr_pct) or atr_pct <= 0:
        raise MarketDataError("ATR غير صالح")

    buffer = max(
        .04,
        2.5 * atr_pct / 100
    )

    lower = min(
        support,
        price * (1 - buffer)
    )

    upper = max(
        resistance,
        price * (1 + buffer)
    )

    if not lower < price < upper:
        lower, upper = (
            price * .95,
            price * 1.05
        )

    regime = classify_market_regime(tfs)

    recent = df.tail(24)

    coverage = 0.0

    if len(recent) >= 2:
        span = (
            recent.time.iloc[-1]
            - recent.time.iloc[0]
        ).total_seconds()

        coverage = min(
            1.0,
            span / (23 * 3600)
        )

    volume24 = (
        float((recent.volume * recent.close).sum())
        if len(recent) >= 20 and coverage >= .85
        else 0.0
    )

    grid = calculate_grid(
        price,
        lower,
        upper,
        atr_pct,
        capital,
        fee,
        slippage,
        cash_pct,
        regime["buy_allowed"]
    )

    score = int(round(
        sum(
            tfs[n]["score"] * TIMEFRAMES[n]["weight"]
            for n in tfs
        )
    ))

    warnings = []

    if not regime["buy_allowed"]:
        warnings.append(
            f"محظور فتح شراء جديد — Regime {regime['regime']}"
        )

    if regime["timing"] == "هابط":
        warnings.append(
            "فريم 15 دقيقة لا يؤكد توقيت الشراء"
        )

    if volume24 < min_volume:
        warnings.append(
            "حجم التداول التقديري أو تغطية 24 ساعة أقل من الحد المطلوب"
        )
        score -= 15

    spread = liquidity["spread_pct"]

    if pd.isna(spread):
        warnings.append("تعذر قياس السبريد")
        score -= 10

    elif spread > max_spread:
        warnings.append("السبريد أعلى من الحد المسموح")
        score -= 20

    depth = liquidity["total_depth_usd"]

    if depth < min_depth:
        warnings.append("عمق دفتر الأوامر منخفض")
        score -= 15

    if atr_pct > 8:
        warnings.append("تذبذب مرتفع")
        score -= 15

    if grid["net_grid_pct_est"] <= .10:
        warnings.append(
            "صافي المسافة لا يوفر هامشًا كافيًا بعد الرسوم والانزلاق"
        )
        score -= 25

    score = int(
        np.clip(score, 0, 100)
    )

    mode = (
        "NO_TRADE"
        if (
            not regime["buy_allowed"]
            or score < 50
            or volume24 < min_volume * .25
            or grid["net_grid_pct_est"] <= .10
            or (
                pd.notna(spread)
                and spread > max_spread * 2
            )
        )
        else "HIGH" if score >= 80
        else "MEDIUM" if score >= 65
        else "LOW" if score >= 50
        else "WEAK"
    )

    return {
        "symbol": product_id,
        "market": market_row,
        "price": price,
        "candle_close": candle_price,
        "trend": hourly["trend"],
        "technical_score": hourly["score"],
        "score": score,
        "mode": mode,
        "support": support,
        "resistance": resistance,
        "atr_pct": atr_pct,
        "rsi": hourly["rsi"],
        "adx": hourly["adx"],
        "ema20": hourly["ema20"],
        "ema50": hourly["ema50"],
        "ema200": hourly["ema200"],
        "macd": (
            float(r.macd)
            if pd.notna(r.macd)
            else np.nan
        ),
        "volume_24h_est": volume24,
        "volume_24h_coverage": coverage,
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
        "candle_meta": tf_meta,
        "dataframe": df,
        "timeframes": tfs,
        "regime": regime,
        "last_candle_utc": df.time.iloc[-1].isoformat()
    }


# =========================================================
# SCAN TABLE
# =========================================================

def make_scan_table(results: list[dict]) -> pd.DataFrame:

    rows = []

    for r in results:

        if r.get("mode") == "ERROR":

            rows.append({
                "Pair": r.get("symbol"),
                "Mode": "ERROR",
                "Score": 0,
                "Warnings": " | ".join(
                    r.get("warnings", [])
                )
            })

            continue

        g = r.get("grid", {})
        a = g.get("adaptive", {})
        rg = r.get("regime", {})
        market = r.get("market", {})

        rows.append({
            "Pair": r.get("symbol"),
            "Mode": r.get("mode"),
            "Regime": rg.get("regime"),
            "Buy Allowed": rg.get("buy_allowed"),
            "TF Alignment": rg.get("alignment"),
            "15m Timing": rg.get("timing"),
            "Score": r.get("score"),
            "Trend 1h": r.get("trend"),
            "Global Rank": market.get("market_cap_rank"),
            "Market Cap USD": market.get("market_cap"),
            "CoinGecko Volume USD": market.get("total_volume"),
            "Price USD": r.get("price"),
            "Estimated 24h Candle Volume USD": r.get("volume_24h_est"),
            "24h Coverage": r.get("volume_24h_coverage"),
            "Spread %": r.get("spread_pct"),
            "Depth USD": r.get("total_depth_usd"),
            "RSI 1h": r.get("rsi"),
            "ADX 1h": r.get("adx"),
            "ATR 1h %": r.get("atr_pct"),
            "Grid Count Auto": g.get("grids"),
            "Grid Spacing %": g.get("spacing_pct"),
            "Target Spacing %": a.get("target_spacing_pct"),
            "Grid Lower": r.get("lower"),
            "Grid Upper": r.get("upper"),
            "Net Cycle % Est.": g.get("net_grid_pct_est"),
            "Warnings": " | ".join(r.get("warnings", []))
        })

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["Score", "Global Rank"],
            ascending=[False, True],
            na_position="last"
        )
        .reset_index(drop=True)
    )


# =========================================================
# RESULT DISPLAY
# =========================================================

def show_result(r: dict) -> None:

    cols = st.columns(4)

    cols[0].metric("MODE", r["mode"])
    cols[1].metric("Score", f'{r["score"]}/100')
    cols[2].metric(
        "Regime",
        r.get("regime", {}).get("regime", "N/A")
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
        f'RSI: {r["rsi"]:.2f} '
        f'| ADX: {r["adx"]:.2f} '
        f'| ATR: {r["atr_pct"]:.2f}% '
        f'| Spread: {r["spread_pct"]:.4f}%'
    )

    rg = r["regime"]

    st.write(
        f'توافق الفريمات: **{rg["alignment"]}** '
        f'| توقيت 15m: **{rg["timing"]}** '
        f'| السماح بالشراء: '
        f'**{"نعم" if rg["buy_allowed"] else "لا"}**'
    )

    tf_rows = [
        {
            "الفريم": n,
            "الاتجاه": v["trend"],
            "Score": v["score"],
            "RSI": v["rsi"],
            "ADX": v["adx"],
            "ATR %": v["atr_pct"]
        }
        for n, v in r["timeframes"].items()
    ]

    st.dataframe(
        pd.DataFrame(tf_rows),
        use_container_width=True,
        hide_index=True
    )

    g = r["grid"]
    a = g["adaptive"]

    st.subheader("إعدادات الشبكة التكيفية")

    c = st.columns(4)

    c[0].metric("عدد الشبكات", g["grids"])
    c[1].metric(
        "المسافة الفعلية",
        f'{g["spacing_pct"]:.3f}%'
    )
    c[2].metric(
        "المسافة المستهدفة",
        f'{a["target_spacing_pct"]:.3f}%'
    )
    c[3].metric(
        "صافي الدورة",
        f'{g["net_grid_pct_est"]:.3f}%'
    )

    st.write(
        f'النقد: {g["cash_budget_usd"]:.2f} USD '
        f'| قيمة مخزون الأصل: {g["asset_budget_usd"]:.2f} USD '
        f'| كمية الأصل التقديرية: {g["asset_units_est"]:.8g}'
    )

    st.write(
        f'مستويات شراء: {g["buy_levels"]} '
        f'| مستويات بيع: {g["sell_levels"]} '
        f'| أمر الشراء التقديري: {g["buy_order_usd"]:.2f} USD '
        f'| قيمة البيع: {g["sell_order_value_usd"]:.2f} USD'
    )

    st.dataframe(
        pd.DataFrame({
            "Grid level USD": g["levels"],
            "Side": [
                "BUY" if x < r["price"]
                else "SELL" if x > r["price"]
                else "MARKET"
                for x in g["levels"]
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    if r["warnings"]:
        st.warning(" | ".join(r["warnings"]))


# =========================================================
# COIN INTELLIGENCE — UPDATED
# =========================================================

def coin_intelligence(r: dict) -> None:

    st.subheader("Coin Intelligence")

    market = normalize_market_data(
        r.get("market", {}),
        r["symbol"].split("-")[0]
    )

    df = r["dataframe"]
    meta = r["candle_meta"]

    # تحديث البيانات عند الحاجة.
    missing_data = not any(
        valid_number(market.get(k))
        for k in (
            "market_cap_rank",
            "market_cap",
            "total_volume",
            "price_change_percentage_24h"
        )
    )

    if missing_data:
        with st.spinner(
            "جاري جلب بيانات العملة من CoinGecko..."
        ):
            market = get_coin_intelligence(
                r["symbol"].split("-")[0],
                market
            )

    else:
        # تحديث البيانات القديمة باستخدام المعرف.
        market = get_coin_intelligence(
            r["symbol"].split("-")[0],
            market
        )

    a, b, c, d = st.columns(4)

    rank = market.get("market_cap_rank")
    cap = market.get("market_cap")
    vol = market.get("total_volume")
    change = market.get("price_change_percentage_24h")

    a.metric(
        "الترتيب العالمي",
        f"#{int(rank)}"
        if valid_number(rank)
        else "غير متاح"
    )

    b.metric(
        "Market Cap",
        f"${cap:,.0f}"
        if valid_number(cap)
        else "غير متاح"
    )

    c.metric(
        "حجم التداول العالمي",
        f"${vol:,.0f}"
        if valid_number(vol)
        else "غير متاح"
    )

    d.metric(
        "تغير 24 ساعة",
        f"{change:.2f}%"
        if valid_number(change)
        else "غير متاح"
    )

    status = market.get(
        "coin_data_status",
        "UNAVAILABLE"
    )

    if status == "OK":
        st.success(
            f'تم جلب البيانات بنجاح: {market.get("name")} '
            f'| CoinGecko ID: {market.get("coingecko_id")}'
        )

    elif status == "STALE":
        st.warning(
            market.get(
                "coin_data_message",
                "يتم عرض بيانات محفوظة"
            )
        )

    elif status == "AMBIGUOUS":
        st.warning(
            market.get(
                "coin_data_message",
                "يوجد أكثر من تطابق للرمز"
            )
        )

    elif status in ("ERROR", "UNAVAILABLE"):
        st.warning(
            "بيانات CoinGecko غير مكتملة: "
            + str(
                market.get(
                    "coin_data_message",
                    "لا توجد بيانات"
                )
            )
        )

    st.json({
        "CoinGecko ID": market.get("coingecko_id"),
        "CoinGecko Name": market.get("name"),
        "CoinGecko Status": status,
        "Coinbase Pair": r["symbol"],
        "Current Price USD": r["price"],
        "Support": r["support"],
        "Resistance": r["resistance"],
        "Regime": r["regime"]
    })

    st.markdown("### بيانات الشموع حسب الفريم")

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
        "تحميل شموع 1H CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        f'{r["symbol"]}_1h_candles.csv',
        "text/csv"
    )

    for tf, snap in r["timeframes"].items():

        with st.expander(f"شموع {tf}"):

            st.dataframe(
                snap["dataframe"].tail(100),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                f"تحميل {tf} CSV",
                snap["dataframe"].to_csv(
                    index=False
                ).encode("utf-8-sig"),
                f'{r["symbol"]}_{tf}_candles.csv',
                "text/csv",
                key=f"dl_{tf}_{r['symbol']}"
            )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main() -> None:

    st.set_page_config(
        page_title="Spot Grid Research PRO",
        page_icon="📊",
        layout="wide"
    )

    st.title("Spot Grid Research PRO")

    st.caption(
        f"Version {APP_VERSION} | "
        "Multi-Timeframe Adaptive Spot Grid "
        "— تحليل فقط، دون تنفيذ صفقات."
    )

    with st.sidebar:

        st.header("إعدادات المحرك")

        capital = st.number_input(
            "رأس المال الإجمالي USD",
            min_value=50.0,
            value=1000.0,
            step=50.0
        )

        cash_pct = st.slider(
            "النقد % — والباقي مخزون أصل",
            10, 90, 50
        )

        fee = st.number_input(
            "رسوم كل جانب",
            0.0, 0.03, 0.006,
            0.0005,
            format="%.4f"
        )

        slippage = st.number_input(
            "الانزلاق لكل جانب",
            0.0, 0.03, 0.001,
            0.0005,
            format="%.4f"
        )

        top_n = st.slider(
            "عدد العملات العالمية",
            20, 100, 100, 10
        )

        scan_limit = st.slider(
            "عدد أزواج Coinbase للفحص",
            5, 100, 20, 5
        )

        min_volume = st.number_input(
            "أقل حجم تداول تقديري USD",
            10000.0, 10000000.0,
            250000.0, 25000.0
        )

        max_spread = st.number_input(
            "أقصى سبريد %",
            0.01, 5.0, 0.50, 0.05
        )

        min_depth = st.number_input(
            "أقل عمق دفتر أوامر USD",
            1000.0, 1000000.0,
            10000.0, 1000.0
        )

    st.info(
        "15m لتوقيت الدخول، 1h للزخم والشبكة، "
        "4h للاتجاه الرئيسي، 1d للاتجاه العام والمخاطر. "
        "الشبكات تلقائية من 3 إلى 30."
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

                    coins = get_global_top_coins(top_n)
                    products = get_coinbase_products()

                    matched = match_global_coins(
                        coins, products
                    )

                if matched.empty:

                    st.error(
                        "لا توجد أزواج مطابقة بين CoinGecko وCoinbase USD."
                    )

                else:

                    total = len(matched)

                    matched = matched.head(
                        min(scan_limit, total)
                    ).copy()

                    st.info(
                        f"الأزواج المطابقة: {total} "
                        f"| المختارة: {len(matched)}"
                    )

                    results = []

                    progress = st.progress(0)
                    status = st.empty()

                    for i, (_, row) in enumerate(
                        matched.iterrows(),
                        start=1
                    ):

                        pair = str(
                            row.product_id
                        ).strip().upper()

                        status.write(
                            f"تحليل {pair} — {i}/{len(matched)}"
                        )

                        try:

                            market = row.to_dict()

                            result = analyze(
                                pair,
                                market,
                                180,
                                3600,
                                capital,
                                fee,
                                slippage,
                                cash_pct,
                                min_volume,
                                max_spread,
                                min_depth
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
                            int(i / len(matched) * 100)
                        )

                    status.empty()
                    progress.empty()

                    st.session_state["scan_results"] = results

                    st.session_state["scan_table"] = (
                        make_scan_table(results)
                    )

                    ok = sum(
                        x.get("mode") != "ERROR"
                        for x in results
                    )

                    st.success(
                        f"انتهى الفحص: {ok} ناجح "
                        f"| {len(results)-ok} فشل"
                    )

            except Exception as exc:

                st.error(
                    f"فشل المسح: {exc}"
                )

        if "scan_table" in st.session_state:

            st.subheader("ترتيب العملات")

            st.dataframe(
                st.session_state["scan_table"],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "تحميل نتائج الفحص CSV",
                st.session_state[
                    "scan_table"
                ].to_csv(index=False).encode("utf-8-sig"),
                "spot_grid_scan.csv",
                "text/csv"
            )

            candidates = [
                x for x in st.session_state["scan_results"]
                if x.get("mode") not in (
                    "ERROR", "NO_TRADE"
                )
            ]

            if candidates:

                best = max(
                    candidates,
                    key=lambda x: x.get("score", 0)
                )

                st.success(
                    f'أفضل مرشح بحثي: {best["symbol"]} '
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

                available = set(
                    get_coinbase_products().id.tolist()
                )

                if pair not in available:

                    st.error(
                        "الزوج غير متاح على Coinbase USD."
                    )

                else:

                    base = pair.split("-")[0]

                    # بيانات أولية فقط.
                    # Coin Intelligence سيجلب البيانات الفعلية
                    # من CoinGecko باستخدام الرمز.
                    market = empty_coin_market(base)

                    market["name"] = base
                    market["symbol"] = base.lower()

                    with st.spinner(
                        "جاري تحميل الفريمات الأربعة والتحليل..."
                    ):

                        result = analyze(
                            pair,
                            market,
                            180,
                            3600,
                            capital,
                            fee,
                            slippage,
                            cash_pct,
                            min_volume,
                            max_spread,
                            min_depth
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
