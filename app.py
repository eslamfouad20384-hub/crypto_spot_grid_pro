from __future__ import annotations

import math
import time
import threading
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

APP_VERSION = "5.2"
COINBASE_API = "https://api.exchange.coinbase.com"
COINGECKO_API = "https://api.coingecko.com/api/v3"
TIMEOUT = 18
STABLES = {"USDC", "USDT", "DAI", "USDP", "PYUSD", "EURC", "GUSD", "USDE", "FDUSD", "TUSD"}
MIN_GRIDS, MAX_GRIDS = 3, 30
SESSION = requests.Session()
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
MIN_REQUEST_INTERVAL = 0.15  # shared pacing across Coinbase and CoinGecko requests
SESSION.headers.update({"User-Agent": f"SpotGridResearchPRO/{APP_VERSION}", "Accept": "application/json"})

TIMEFRAME_ORDER = ("15m", "1h", "4h", "1d", "1w", "1M")
CORE_TIMEFRAMES = ("15m", "1h", "4h", "1d")
TIMEFRAMES = {
    "15m": {"granularity": 900, "days": 14, "weight": 0.15, "minimum": 80},
    "1h": {"granularity": 3600, "days": 60, "weight": 0.25, "minimum": 80},
    "4h": {"granularity": 14400, "days": 180, "weight": 0.30, "minimum": 80},
    # 5 years of daily candles are the source for daily, weekly and monthly analysis.
    "1d": {"granularity": 86400, "days": 1825, "weight": 0.30, "minimum": 80},
    # Long-term frames are confirmations only; they do not change the entry gate weights.
    "1w": {"granularity": None, "days": 1825, "weight": 0.0, "minimum": 40},
    "1M": {"granularity": None, "days": 1825, "weight": 0.0, "minimum": 24},
}


class MarketDataError(RuntimeError):
    pass


class TimeframeLoadError(MarketDataError):
    def __init__(self, errors: dict, available: list[str]):
        self.timeframe_errors = dict(errors)
        self.available_timeframes = list(available)
        detail = " | ".join(f"{name}: {message}" for name, message in errors.items())
        super().__init__("تعذر استكمال التحليل بسبب فشل فريم أساسي: " + detail)


# ------------------------------ COMMON / HTTP ------------------------------

def valid_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        x = float(value)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def request_json(url: str, params: dict | None = None) -> Any:
    """Retry only transient errors; honor Retry-After for rate limits."""
    last_error = None
    for attempt in range(4):
        try:
            global _LAST_REQUEST_AT
            with _REQUEST_LOCK:
                wait = MIN_REQUEST_INTERVAL - (time.monotonic() - _LAST_REQUEST_AT)
                if wait > 0:
                    time.sleep(wait)
                _LAST_REQUEST_AT = time.monotonic()
            response = SESSION.get(url, params=params, timeout=TIMEOUT)
            if response.status_code == 429 or response.status_code in (500, 502, 503, 504):
                last_error = MarketDataError(f"HTTP {response.status_code}: {response.text[:160]}")
                if attempt < 3:
                    retry_after = safe_float(response.headers.get("Retry-After"), np.nan)
                    delay = min(retry_after if valid_number(retry_after) else 2 ** attempt, 20)
                    time.sleep(max(0.5, delay))
                    continue
            response.raise_for_status()
            try:
                return response.json()
            except ValueError as exc:
                raise MarketDataError("المصدر رجّع JSON غير صالح") from exc
        except requests.HTTPError as exc:
            # Non-transient HTTP errors (400/401/403/404...) should not be retried.
            response = exc.response
            status = response.status_code if response is not None else "unknown"
            raise MarketDataError(f"HTTP {status}: {str(exc)[:160]}") from exc
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt, 8))
        except requests.RequestException as exc:
            raise MarketDataError(f"خطأ اتصال غير قابل لإعادة المحاولة: {exc}") from exc
    raise MarketDataError(f"فشل الاتصال بالمصدر: {last_error}") from last_error


def cb_get(path: str, params: dict | None = None) -> Any:
    return request_json(COINBASE_API + path, params)


def empty_coin_market(symbol: str, reason: str = "") -> dict:
    return {
        "coingecko_id": None, "name": symbol, "symbol": str(symbol).upper(),
        "market_cap_rank": np.nan, "market_cap": np.nan, "total_volume": np.nan,
        "price_change_percentage_24h": np.nan, "coin_data_status": "UNAVAILABLE",
        "coin_data_message": reason,
    }


@st.cache_data(ttl=900, show_spinner=False)
def search_coingecko_coin(symbol: str) -> dict:
    symbol = str(symbol).strip().lower()
    if not symbol:
        return empty_coin_market(symbol, "رمز العملة فارغ")
    data = request_json(f"{COINGECKO_API}/search", {"query": symbol})
    exact = [x for x in data.get("coins", []) if str(x.get("symbol", "")).lower() == symbol]
    if not exact:
        return empty_coin_market(symbol, "لم يتم العثور على عملة مطابقة")
    exact.sort(key=lambda x: x.get("market_cap_rank") if isinstance(x.get("market_cap_rank"), (int, float)) else 10**12)
    x = exact[0]
    return {"coingecko_id": x.get("id"), "name": x.get("name"), "symbol": symbol.upper(),
            "market_cap_rank": x.get("market_cap_rank", np.nan), "ambiguous": len(exact) > 1, "matches": len(exact)}


@st.cache_data(ttl=900, show_spinner=False)
def fetch_coin_market_by_id(coin_id: str) -> dict:
    if not coin_id:
        raise MarketDataError("CoinGecko ID غير موجود")
    data = request_json(f"{COINGECKO_API}/coins/markets", {
        "vs_currency": "usd", "ids": coin_id, "sparkline": "false",
        "price_change_percentage": "24h",
    })
    if not isinstance(data, list) or not data:
        raise MarketDataError("CoinGecko لم يرجع بيانات العملة المطلوبة")
    row = data[0]
    return {"coingecko_id": row.get("id"), "name": row.get("name"),
            "symbol": str(row.get("symbol", "")).upper(), "market_cap_rank": row.get("market_cap_rank", np.nan),
            "market_cap": row.get("market_cap", np.nan), "total_volume": row.get("total_volume", np.nan),
            "price_change_percentage_24h": row.get("price_change_percentage_24h", np.nan),
            "coin_data_status": "OK", "coin_data_message": ""}


def normalize_market_data(market: dict | None, symbol: str) -> dict:
    result = empty_coin_market(symbol)
    if isinstance(market, dict):
        result.update(market)
    result["symbol"] = str(result.get("symbol") or symbol).upper()
    return result


def get_coin_intelligence(symbol: str, market: dict | None = None) -> dict:
    market = normalize_market_data(market, symbol)
    coin_id = market.get("coingecko_id")
    if coin_id and str(coin_id).lower() != "none":
        try:
            return fetch_coin_market_by_id(str(coin_id))
        except Exception as exc:
            market["coin_data_status"] = "STALE" if any(valid_number(market.get(k)) for k in ("market_cap", "total_volume", "market_cap_rank")) else "ERROR"
            market["coin_data_message"] = f"تعذر تحديث البيانات: {exc}"
            if market["coin_data_status"] == "STALE":
                return market
    try:
        found = search_coingecko_coin(symbol)
        if not found.get("coingecko_id"):
            market["coin_data_status"] = "UNAVAILABLE"
            market["coin_data_message"] = found.get("coin_data_message", "العملة غير مدرجة")
            return market
        fresh = fetch_coin_market_by_id(found["coingecko_id"])
        if found.get("ambiguous"):
            fresh["coin_data_status"] = "AMBIGUOUS"
            fresh["coin_data_message"] = f"يوجد {found['matches']} عملات بنفس الرمز؛ يلزم مراجعة الاسم والمعرف."
        return fresh
    except Exception as exc:
        market["coin_data_status"] = "ERROR"
        market["coin_data_message"] = str(exc)
        return market


@st.cache_data(ttl=900, show_spinner=False)
def get_global_top_coins(limit: int = 100) -> pd.DataFrame:
    limit = min(max(int(limit), 1), 100)
    data = request_json(f"{COINGECKO_API}/coins/markets", {
        "vs_currency": "usd", "order": "market_cap_desc", "per_page": limit,
        "page": 1, "sparkline": "false", "price_change_percentage": "24h",
    })
    df = pd.DataFrame(data)
    if df.empty:
        raise MarketDataError("قائمة العملات العالمية فارغة")
    cols = ["id", "symbol", "name", "current_price", "market_cap", "market_cap_rank", "total_volume", "price_change_percentage_24h"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df = df[cols].copy()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    df["id"] = df["id"].astype(str)
    return df


@st.cache_data(ttl=900, show_spinner=False)
def get_coinbase_products() -> pd.DataFrame:
    df = pd.DataFrame(cb_get("/products"))
    required = {"id", "base_currency", "quote_currency", "status"}
    if df.empty or not required.issubset(df.columns):
        raise MarketDataError("تعذر قراءة قائمة أزواج Coinbase")
    for c in ("base_currency", "quote_currency", "status"):
        df[c] = df[c].astype(str).str.upper().str.strip()
    df = df[(df.quote_currency == "USD") & (df.status == "ONLINE") & (~df.base_currency.isin(STABLES))]
    return df.drop_duplicates("id").sort_values("id").reset_index(drop=True)


def match_global_coins(global_coins: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    if global_coins.empty or products.empty:
        return pd.DataFrame()
    coins = global_coins.rename(columns={"id": "coingecko_id"}).copy()
    pairs = products.rename(columns={"id": "product_id"}).copy()
    coins["symbol"] = coins.symbol.astype(str).str.upper().str.strip()
    pairs["base_currency"] = pairs.base_currency.astype(str).str.upper().str.strip()
    ambiguous = set(coins.loc[coins.symbol.duplicated(keep=False), "symbol"])
    coins = coins[~coins.symbol.isin(ambiguous)].copy()
    merged = coins.merge(pairs[["product_id", "base_currency"]], left_on="symbol", right_on="base_currency", how="inner")
    if merged.empty:
        return merged
    return merged.sort_values(["market_cap_rank", "coingecko_id"], na_position="last").drop_duplicates("product_id").reset_index(drop=True)


# ------------------------------ CANDLES ------------------------------

def _clean_candles(payload: list) -> pd.DataFrame:
    cols = ["time", "low", "high", "open", "close", "volume"]
    if not payload:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(payload, columns=["epoch", "low", "high", "open", "close", "volume"])
    for c in ["epoch", "low", "high", "open", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df.pop("epoch"), unit="s", utc=True, errors="coerce")
    df = df.dropna(subset=cols)
    df = df[(df.low > 0) & (df.high >= df.low) & (df.open > 0) & (df.close > 0) &
            (df.volume >= 0) & (df.open >= df.low) & (df.open <= df.high) &
            (df.close >= df.low) & (df.close <= df.high)]
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_candles(product_id: str, granularity: int = 3600, days: int = 180) -> tuple[pd.DataFrame, dict]:
    """Fetch candles in <=300-slot windows, then retry interior gaps explicitly.

    Coinbase may omit intervals with no candle/trade data. We never synthesize OHLCV.
    All timestamps are UTC bucket opens; duplicate boundary rows are deduplicated.
    """
    allowed = {60, 300, 900, 3600, 21600, 86400}
    if granularity not in allowed or days <= 0:
        raise ValueError("الفريم أو الفترة التاريخية غير صالحين")
    now = int(time.time())
    current_open = now - (now % granularity)
    requested = min(max(int(days * 86400 / granularity), 80), 5000)
    start = current_open - requested * granularity
    cols = ["time", "low", "high", "open", "close", "volume"]
    frames, chunk_ranges = [], []

    def pull_window(window_start: int, window_end: int, phase: str) -> pd.DataFrame:
        # At most 300 expected bucket timestamps per Coinbase request.
        end = min(window_end, window_start + 299 * granularity)
        payload = cb_get(f"/products/{product_id}/candles", {
            "granularity": granularity,
            "start": datetime.fromtimestamp(window_start, timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        })
        clean = _clean_candles(payload) if payload else pd.DataFrame(columns=cols)
        chunk_ranges.append({
            "phase": phase,
            "requested_start": datetime.fromtimestamp(window_start, timezone.utc).isoformat(),
            "requested_end": datetime.fromtimestamp(end, timezone.utc).isoformat(),
            "raw_rows": int(len(payload)) if isinstance(payload, list) else 0,
            "valid_rows": int(len(clean)),
            "returned_first": clean.time.iloc[0].isoformat() if not clean.empty else None,
            "returned_last": clean.time.iloc[-1].isoformat() if not clean.empty else None,
        })
        return clean

    # Initial collection. Adjacent windows are contiguous; duplicate boundary rows are removed after merging.
    cursor, calls = start, 0
    while cursor < current_open:
        end = min(cursor + 299 * granularity, current_open - granularity)
        chunk = pull_window(cursor, end, "initial")
        calls += 1
        if not chunk.empty:
            frames.append(chunk)
        next_cursor = end + granularity
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if cursor < current_open:
            time.sleep(0.15)

    if not frames:
        raise MarketDataError(f"لا توجد شموع للزوج {product_id}")

    def combine() -> pd.DataFrame:
        return (pd.concat(frames, ignore_index=True).drop_duplicates("time")
                .sort_values("time").reset_index(drop=True))

    df = combine()
    df = df[df.time < pd.Timestamp(current_open, unit="s", tz="UTC")].reset_index(drop=True)

    # Targeted recovery: ask Coinbase again for each missing interior range, with one
    # real candle of padding on both sides. Retry twice; no interpolated rows are added.
    recovered_attempts = 0
    for attempt in (1, 2):
        if len(df) < 2:
            break
        diffs = df.time.diff().dt.total_seconds().dropna().to_numpy()
        missing_by_gap = np.maximum(0, np.rint(diffs / granularity).astype(int) - 1)
        gap_positions = np.flatnonzero(missing_by_gap > 0)
        if not len(gap_positions):
            break
        requests_this_pass = []
        for pos in gap_positions:
            left = int(pd.Timestamp(df.time.iloc[pos]).timestamp())
            right = int(pd.Timestamp(df.time.iloc[pos + 1]).timestamp())
            missing_slots = max(0, int(round((right - left) / granularity)) - 1)
            if missing_slots <= 0:
                continue
            # Split unusually long gaps into API-sized windows.
            gap_start, gap_end = left + granularity, right - granularity
            padded_start = max(start, gap_start - granularity)
            padded_end = min(current_open - granularity, gap_end + granularity)
            cursor2 = padded_start
            while cursor2 <= padded_end:
                end2 = min(cursor2 + 299 * granularity, padded_end)
                requests_this_pass.append((cursor2, end2))
                cursor2 = end2 + granularity
        if not requests_this_pass:
            break
        recovered_any = False
        for a, b in requests_this_pass:
            try:
                chunk = pull_window(a, b, f"recovery_{attempt}")
                calls += 1
                recovered_attempts += 1
                if not chunk.empty:
                    before = len(df)
                    frames.append(chunk)
                    df = combine()
                    df = df[df.time < pd.Timestamp(current_open, unit="s", tz="UTC")].reset_index(drop=True)
                    recovered_any = recovered_any or len(df) > before
            except Exception as exc:
                chunk_ranges.append({"phase": f"recovery_{attempt}", "requested_start": datetime.fromtimestamp(a, timezone.utc).isoformat(),
                                     "requested_end": datetime.fromtimestamp(b, timezone.utc).isoformat(), "error": str(exc)[:240]})
            time.sleep(0.15)
        if not recovered_any:
            break

    if len(df) < 80:
        raise MarketDataError(f"الشموع المكتملة {len(df)} فقط؛ الحد الأدنى 80")

    gaps = df.time.diff().dt.total_seconds().dropna()
    missing = int(np.maximum(0, np.rint(gaps.to_numpy(dtype=float) / granularity).astype(int) - 1).sum()) if len(gaps) else 0
    expected_span = int((df.time.iloc[-1] - df.time.iloc[0]).total_seconds() / granularity) + 1
    expected_requested = max(1, int((current_open - start) / granularity))
    meta = {
        "requested_candles": requested, "completed_candles": len(df),
        "missing_intervals": missing, "api_requests": calls,
        "recovery_requests": recovered_attempts, "granularity_seconds": granularity,
        "first_candle": df.time.iloc[0].isoformat(), "last_candle": df.time.iloc[-1].isoformat(),
        "coverage_ratio": round(len(df) / max(expected_span, 1), 4),
        "requested_window_coverage_ratio": round(min(len(df), expected_requested) / expected_requested, 4),
        "chunk_ranges": chunk_ranges,
    }
    return df, meta


def validate_contiguous(df: pd.DataFrame, granularity: int, max_gap_ratio: float = 0.002,
                        max_consecutive_missing: int = 2) -> dict:
    """Validate timestamps without synthesizing candles; return explicit missing-slot diagnostics."""
    base = {"valid": False, "missing": 0, "coverage": 0.0, "aligned": False,
            "ordered_unique": False, "max_consecutive_missing": 0, "gap_details": []}
    if granularity <= 0 or df.empty or len(df) < 2 or "time" not in df:
        return base
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if times.isna().any():
        return base
    epoch = times.astype("int64") // 1_000_000_000
    aligned = bool((epoch % int(granularity) == 0).all())
    ordered_unique = bool(times.is_monotonic_increasing and not times.duplicated().any())
    diffs = times.diff().dt.total_seconds().dropna()
    slots = np.maximum(1, np.rint(diffs.to_numpy(dtype=float) / granularity).astype(int))
    missing_by_gap = np.maximum(0, slots - 1)
    missing = int(missing_by_gap.sum())
    max_run = int(missing_by_gap.max()) if len(missing_by_gap) else 0
    gap_details = []
    for i, count in enumerate(missing_by_gap):
        if count:
            gap_details.append({
                "after": times.iloc[i].isoformat(),
                "before": times.iloc[i + 1].isoformat(),
                "missing_candles": int(count),
                "missing_from": (times.iloc[i] + pd.Timedelta(seconds=granularity)).isoformat(),
                "missing_to": (times.iloc[i + 1] - pd.Timedelta(seconds=granularity)).isoformat(),
            })
    expected = int((times.iloc[-1] - times.iloc[0]).total_seconds() / granularity) + 1
    coverage = len(times) / max(expected, 1)
    within_budget = missing <= max(1, int(np.ceil(expected * max_gap_ratio)))
    valid = (aligned and ordered_unique and bool((diffs > 0).all()) and within_budget and
             max_run <= int(max_consecutive_missing) and coverage >= 1 - max_gap_ratio)
    return {"valid": bool(valid), "missing": missing, "coverage": float(coverage),
            "aligned": aligned, "ordered_unique": ordered_unique,
            "max_consecutive_missing": max_run, "gap_details": gap_details}


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate complete UTC hourly buckets only; output always has a `time` column."""
    required = {"time", "open", "high", "low", "close", "volume"}
    if df.empty or not required.issubset(df.columns):
        raise MarketDataError("بيانات الساعة غير مكتملة لبناء الفريم المجمع")
    duration = pd.Timedelta(rule)
    seconds = int(duration.total_seconds())
    if seconds <= 3600 or seconds % 3600:
        raise ValueError("قاعدة التجميع يجب أن تكون مضاعفًا صحيحًا للساعة")
    parts = seconds // 3600
    x = df[list(required)].copy()
    x["time"] = pd.to_datetime(x["time"], utc=True, errors="coerce")
    x = x.dropna(subset=["time"]).sort_values("time").drop_duplicates("time")
    if x.empty:
        raise MarketDataError("لا توجد طوابع زمنية صالحة")
    epoch = x.time.astype("int64") // 1_000_000_000
    if not (epoch % 3600 == 0).all():
        raise MarketDataError("طوابع شموع الساعة غير متوافقة مع حدود UTC")
    x = x.set_index("time")
    grouped = x.resample(rule, label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    complete = []
    for stamp, group in grouped:
        expected = pd.date_range(stamp, periods=parts, freq="1h", tz="UTC")
        if len(group) == parts and group.index.equals(expected):
            complete.append(stamp)
    out = out.loc[out.index.intersection(pd.DatetimeIndex(complete))]
    now = pd.Timestamp.now(tz="UTC")
    if len(out) and out.index[-1] + duration > now:
        out = out.iloc[:-1]
    out = out.dropna(subset=["open", "high", "low", "close"]).rename_axis("time").reset_index()
    if len(out) < 80:
        raise MarketDataError(f"شموع {rule} المكتملة غير كافية: {len(out)}")
    return out[["time", "open", "high", "low", "close", "volume"]]



def resample_daily_calendar(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Build only fully completed UTC weekly/monthly candles from real daily candles."""
    required = {"time", "open", "high", "low", "close", "volume"}
    if df.empty or not required.issubset(df.columns):
        raise MarketDataError("البيانات اليومية غير كافية لبناء الفريم الطويل")
    x = df[["time", "open", "high", "low", "close", "volume"]].copy()
    x["time"] = pd.to_datetime(x["time"], utc=True, errors="coerce")
    x = x.dropna(subset=["time"]).sort_values("time").drop_duplicates("time")
    if x.empty or not (x.time.dt.hour.eq(0) & x.time.dt.minute.eq(0)).all():
        raise MarketDataError("شموع اليوم غير محاذية لبداية اليوم UTC")
    x = x.set_index("time")
    rule = "W-MON" if period == "1w" else "MS"
    grouped = x.resample(rule, label="left", closed="left")
    agg = grouped.agg({"open":"first", "high":"max", "low":"min", "close":"last", "volume":"sum"})
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for start, group in grouped:
        if group.empty:
            continue
        end = start + (pd.Timedelta(days=7) if period == "1w" else pd.offsets.MonthBegin(1))
        # Do not publish a partial current week/month as a completed candle.
        if end > now:
            continue
        expected = pd.date_range(start, end - pd.Timedelta(days=1), freq="1D", tz="UTC")
        if len(group) != len(expected) or not group.index.equals(expected):
            continue
        row = agg.loc[start]
        rows.append({"time": start, "open": row.open, "high": row.high, "low": row.low,
                     "close": row.close, "volume": row.volume})
    out = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    minimum = TIMEFRAMES[period]["minimum"]
    if len(out) < minimum:
        raise MarketDataError(f"عدد شموع {period} المكتملة غير كافٍ: {len(out)}؛ المطلوب {minimum}")
    return out


def _calendar_tf_snapshot(df: pd.DataFrame, name: str) -> dict:
    """Snapshot for calendar periods; monthly bars have variable duration."""
    if len(df) < TIMEFRAMES[name]["minimum"]:
        raise MarketDataError(f"بيانات {name} أقل من الحد الأدنى")
    x = add_indicators(df)
    trend, score = classify_trend(x)
    r = x.iloc[-1]
    missing = 0
    if len(x) > 1:
        diffs = pd.to_datetime(x.time, utc=True).diff().dropna()
        if name == "1w":
            missing = int(sum(max(0, round(v.total_seconds()/604800)-1) for v in diffs))
        else:
            stamps = pd.to_datetime(x.time, utc=True)
            expected = pd.date_range(stamps.iloc[0], stamps.iloc[-1], freq="MS", tz="UTC")
            missing = max(0, len(expected) - len(stamps))
    quality = {"valid": True, "missing": missing, "coverage": (len(x)/(len(x)+missing)) if len(x)+missing else 0.0,
               "aligned": True, "ordered_unique": True, "max_consecutive_missing": missing,
               "status": "CLEAN" if missing == 0 else "DEGRADED",
               "warning": "" if missing == 0 else f"توجد {missing} فترات مفقودة؛ لم يتم تعويضها"}
    trend_strength = float(np.clip((safe_float(r.adx, 0.0)/50.0)*100, 0, 100)) if valid_number(r.adx) else 0.0
    return {"dataframe":x, "trend":trend, "score":score, "trend_strength":trend_strength,
            "close":float(r.close), "rsi":safe_float(r.rsi), "adx":safe_float(r.adx),
            "atr_pct":safe_float(r.atr_pct), "cmf":safe_float(r.get("cmf20")),
            "obv_change20_pct":safe_float(r.get("obv_change20_pct")), "mfi":safe_float(r.get("mfi")),
            "ema20":safe_float(r.ema20), "ema50":safe_float(r.ema50), "ema200":safe_float(r.ema200),
            "macd_hist":safe_float(r.macd_hist), "quality":quality,
            "last_time":x.time.iloc[-1].isoformat(), "period_note":"فريم مشتق من شموع يومية مكتملة"}


def fetch_timeframe(product_id: str, name: str) -> tuple[pd.DataFrame, dict]:
    cfg = TIMEFRAMES[name]
    if name == "4h":
        raw, meta = fetch_candles(product_id, 3600, cfg["days"])
        out = resample_ohlcv(raw, "4h")
        return out, dict(meta, derived_from="1h", granularity_seconds=14400, completed_candles=len(out))
    return fetch_candles(product_id, cfg["granularity"], cfg["days"])


# ------------------------------ INDICATORS ------------------------------

def wilder(series: pd.Series, period: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=values.index, dtype=float)
    valid_positions = np.flatnonzero(values.notna().to_numpy())
    if len(valid_positions) < period:
        return out
    first_pos = int(valid_positions[period - 1])
    previous = float(values.iloc[valid_positions[:period]].mean())
    out.iloc[first_pos] = previous
    for pos in range(first_pos + 1, len(values)):
        cur = values.iloc[pos]
        if pd.notna(cur):
            previous = (previous * (period - 1) + float(cur)) / period
            out.iloc[pos] = previous
    return out


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    close = x.close.astype(float)
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    ag, al = wilder(gain, 14), wilder(loss, 14)
    rs = ag / al.replace(0, np.nan)
    x["rsi"] = (100 - 100 / (1 + rs)).mask((al == 0) & (ag > 0), 100).mask((ag == 0) & (al > 0), 0).mask((ag == 0) & (al == 0), 50)
    for p in (20, 50, 200):
        x[f"ema{p}"] = close.ewm(span=p, adjust=False, min_periods=p).mean()
    fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    x["macd_hist"] = x.macd - x.macd_signal
    prev = close.shift(1)
    tr = pd.concat([x.high - x.low, (x.high - prev).abs(), (x.low - prev).abs()], axis=1).max(axis=1)
    x["atr"] = wilder(tr, 14)
    up, down = x.high.diff(), -x.low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100 * wilder(plus_dm, 14) / x.atr.replace(0, np.nan)
    minus_di = 100 * wilder(minus_dm, 14) / x.atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["plus_di"], x["minus_di"], x["adx"] = plus_di, minus_di, wilder(dx, 14)
    x["vol_ma20"] = x.volume.rolling(20, min_periods=20).mean()
    x["relative_volume"] = x.volume / x.vol_ma20.replace(0, np.nan)
    # Chaikin Money Flow: signed money-flow volume normalized by rolling volume.
    spread = (x.high - x.low).replace(0, np.nan)
    mfm = ((2 * close - x.high - x.low) / spread).clip(-1, 1).fillna(0.0)
    mfv = mfm * x.volume.clip(lower=0)
    x["cmf20"] = mfv.rolling(20, min_periods=20).sum() / x.volume.rolling(20, min_periods=20).sum().replace(0, np.nan)
    # OBV and its smoothed direction/slope.
    direction = np.sign(close.diff()).fillna(0.0)
    x["obv"] = (direction * x.volume.clip(lower=0)).cumsum()
    x["obv_ema20"] = x.obv.ewm(span=20, adjust=False, min_periods=20).mean()
    x["obv_change20_pct"] = x.obv.pct_change(20).replace([np.inf, -np.inf], np.nan) * 100
    # Money Flow Index (volume-weighted typical-price pressure).
    typical = (x.high + x.low + close) / 3
    raw_money = typical * x.volume.clip(lower=0)
    tp_delta = typical.diff()
    positive_flow = raw_money.where(tp_delta > 0, 0.0)
    negative_flow = raw_money.where(tp_delta < 0, 0.0)
    pos_sum = positive_flow.rolling(14, min_periods=14).sum()
    neg_sum = negative_flow.rolling(14, min_periods=14).sum()
    money_ratio = pos_sum / neg_sum.replace(0, np.nan)
    x["mfi"] = (100 - 100 / (1 + money_ratio)).mask((neg_sum == 0) & (pos_sum > 0), 100).mask((pos_sum == 0) & (neg_sum > 0), 0).mask((pos_sum == 0) & (neg_sum == 0), 50)
    x["daily_return"] = close.pct_change()
    x["vwap_proxy"] = (((x.high + x.low + close) / 3) * x.volume).rolling(20, min_periods=1).sum() / x.volume.rolling(20, min_periods=1).sum().replace(0, np.nan)
    x["atr_pct"] = x.atr / close * 100
    x["range_pct"] = (x.high.rolling(20).max() / x.low.rolling(20).min() - 1) * 100
    return x


def classify_trend(df: pd.DataFrame) -> tuple[str, int]:
    r = df.iloc[-1]
    bull = bear = 0
    checks = [(r.get("close"), r.get("ema200"), 25), (r.get("ema50"), r.get("ema200"), 15),
              (r.get("ema20"), r.get("ema50"), 15), (r.get("macd"), r.get("macd_signal"), 15)]
    for a, b, points in checks:
        if pd.notna(a) and pd.notna(b):
            if a > b: bull += points
            elif a < b: bear += points
    if pd.notna(r.get("rsi")):
        if 50 <= r.rsi <= 68: bull += 15
        elif r.rsi > 68: bull += 5
        elif r.rsi < 45: bear += 15
    if pd.notna(r.get("adx")) and r.adx >= 20 and pd.notna(r.get("plus_di")) and pd.notna(r.get("minus_di")):
        if r.plus_di > r.minus_di: bull += 15
        elif r.minus_di > r.plus_di: bear += 15
    net = int(np.clip(50 + (bull - bear) / 2, 0, 100))
    return ("صاعد" if net >= 65 else "هابط" if net <= 35 else "عرضي/مختلط"), net


def _tf_snapshot(df: pd.DataFrame, granularity: int, *, max_gap_ratio: float = 0.002,
                 max_consecutive_missing: int = 2) -> dict:
    quality = validate_contiguous(df, granularity, max_gap_ratio, max_consecutive_missing)
    if not quality["valid"]:
        raise MarketDataError(
            f"جودة الشموع خارج حدود السماح: {quality['missing']} فجوة، "
            f"التغطية {quality['coverage']:.1%}، أكبر فجوة متتالية "
            f"{quality.get('max_consecutive_missing', 0)}، "
            f"محاذاة الوقت: {quality.get('aligned')}"
        )
    latest_age = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(df.time.iloc[-1], utc=True)).total_seconds()
    if not valid_number(latest_age) or latest_age < -30 or latest_age > 2 * granularity:
        raise MarketDataError(f"آخر شمعة قديمة أو مستقبلية؛ عمرها {latest_age:.0f} ثانية")
    quality["latest_age_seconds"] = float(latest_age)
    quality["status"] = "CLEAN" if quality["missing"] == 0 else "DEGRADED"
    quality["warning"] = "" if quality["missing"] == 0 else f"يوجد {quality['missing']} فجوة؛ التغطية {quality['coverage']:.2%}"
    x = add_indicators(df)
    trend, score = classify_trend(x)
    r = x.iloc[-1]
    trend_strength = float(np.clip((safe_float(r.adx, 0.0) / 50.0) * 100, 0, 100)) if valid_number(r.adx) else 0.0
    return {"dataframe": x, "trend": trend, "score": score, "trend_strength": trend_strength, "close": float(r.close),
            "rsi": safe_float(r.rsi), "adx": safe_float(r.adx), "atr_pct": safe_float(r.atr_pct),
            "cmf": safe_float(r.get("cmf20")), "obv_change20_pct": safe_float(r.get("obv_change20_pct")), "mfi": safe_float(r.get("mfi")),
            "ema20": safe_float(r.ema20), "ema50": safe_float(r.ema50), "ema200": safe_float(r.ema200),
            "macd_hist": safe_float(r.macd_hist), "quality": quality,
            "last_time": x.time.iloc[-1].isoformat()}


# ------------------------------ PRICE STRUCTURE ------------------------------

def _pivot_points(df: pd.DataFrame, window: int = 3) -> tuple[list[dict], list[dict]]:
    x = df.tail(500).reset_index(drop=True)
    highs, lows = x.high.to_numpy(), x.low.to_numpy()
    peaks, troughs = [], []
    for i in range(window, len(x) - window):
        if highs[i] == np.max(highs[i-window:i+window+1]):
            peaks.append({"price": float(highs[i]), "time": x.time.iloc[i], "volume": float(x.volume.iloc[i])})
        if lows[i] == np.min(lows[i-window:i+window+1]):
            troughs.append({"price": float(lows[i]), "time": x.time.iloc[i], "volume": float(x.volume.iloc[i])})
    return peaks, troughs


def cluster_zones(points: list[dict], tolerance_pct: float = 0.65, max_zones: int = 12) -> list[dict]:
    if not points:
        return []
    pts = sorted(points, key=lambda p: p["price"])
    clusters: list[list[dict]] = []
    for p in pts:
        if not clusters:
            clusters.append([p])
            continue
        center = float(np.mean([z["price"] for z in clusters[-1]]))
        if abs(p["price"] / center - 1) * 100 <= tolerance_pct:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    zones = []
    for group in clusters:
        prices = np.array([p["price"] for p in group], dtype=float)
        weights = np.maximum(np.array([p["volume"] for p in group], dtype=float), 1e-12)
        center = float(np.average(prices, weights=weights))
        spread = max((prices.max() - prices.min()) / 2, center * tolerance_pct / 200)
        zones.append({"low": center - spread, "high": center + spread, "price": center,
                      "touches": len(group), "volume": float(sum(p["volume"] for p in group)),
                      "last_test": max(p["time"] for p in group).isoformat()})
    zones.sort(key=lambda z: (z["touches"], z["volume"]), reverse=True)
    return zones[:max_zones]


def volume_profile(df: pd.DataFrame, bins: int = 40) -> dict:
    """Approximate volume-at-price by distributing each candle's volume uniformly across its low-high range."""
    x = df.tail(500).copy()
    empty = {"poc": np.nan, "vah": np.nan, "val": np.nan, "nodes": [], "method": "OHLC_RANGE_DISTRIBUTION_ESTIMATE"}
    if x.empty or bins < 5:
        return empty
    x = x.replace([np.inf, -np.inf], np.nan).dropna(subset=["high", "low", "close", "volume"])
    x = x[(x.volume >= 0) & (x.high >= x.low)]
    if x.empty:
        return empty
    lo, hi = float(x.low.min()), float(x.high.max())
    if not np.isfinite(lo + hi) or hi <= lo:
        return empty
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins, dtype=float)
    for row in x[["low", "high", "volume"]].itertuples(index=False):
        low, high, amount = float(row.low), float(row.high), max(float(row.volume), 0.0)
        if amount <= 0:
            continue
        if high <= low:
            i = int(np.clip(np.searchsorted(edges, low, side="right") - 1, 0, bins - 1))
            vol[i] += amount
            continue
        overlap = np.maximum(0.0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
        total_overlap = float(overlap.sum())
        if total_overlap > 0:
            vol += amount * overlap / total_overlap
    total = float(vol.sum())
    if total <= 0:
        return empty
    centers = (edges[:-1] + edges[1:]) / 2
    poc_i = int(np.argmax(vol))
    left = right = poc_i
    accumulated = float(vol[poc_i])
    target = total * 0.70
    while accumulated < target and (left > 0 or right < bins - 1):
        lv = float(vol[left - 1]) if left > 0 else -1.0
        rv = float(vol[right + 1]) if right < bins - 1 else -1.0
        if rv >= lv:
            right += 1; accumulated += float(vol[right])
        else:
            left -= 1; accumulated += float(vol[left])
    top = np.argsort(vol)[-5:][::-1]
    return {"poc": float(centers[poc_i]), "vah": float(edges[right + 1]), "val": float(edges[left]),
            "value_area_volume_pct": accumulated / total * 100,
            "nodes": [{"price": float(centers[i]), "volume": float(vol[i])} for i in top],
            "method": "OHLC_RANGE_DISTRIBUTION_ESTIMATE"}


def price_structure(df: pd.DataFrame, price: float) -> dict:
    peaks, troughs = _pivot_points(df, 3)
    supports = [p for p in troughs if p["price"] < price]
    resistances = [p for p in peaks if p["price"] > price]
    sz, rz = cluster_zones(supports), cluster_zones(resistances)
    sz.sort(key=lambda z: z["price"], reverse=True)
    rz.sort(key=lambda z: z["price"])
    profile = volume_profile(df)
    all_vol = np.array([z["volume"] for z in sz + rz], dtype=float)
    vmax = float(all_vol.max()) if len(all_vol) else 0.0
    for z in sz + rz:
        touch_score = min(40, z["touches"] * 10)
        volume_score = 30 * z["volume"] / vmax if vmax > 0 else 0
        age_days = max(0, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(z["last_test"])).total_seconds() / 86400)
        z["strength"] = int(np.clip(round(touch_score + volume_score + 30 * math.exp(-age_days / 90)), 0, 100))
    if not sz:
        low = float(df.low.tail(30).min())
        sz = [{"low": low * .998, "high": low * 1.002, "price": low, "touches": 0, "volume": 0.0,
               "last_test": None, "strength": 10, "provisional": True}]
    if not rz:
        high = float(df.high.tail(30).max())
        rz = [{"low": high * .998, "high": high * 1.002, "price": high, "touches": 0, "volume": 0.0,
               "last_test": None, "strength": 10, "provisional": True}]
    # Do not expose a provisional level on the wrong side of the current price.
    if sz[0]["price"] >= price:
        center = price * .98
        sz[0].update({"low": center * .9975, "high": center * 1.0025,
                      "price": center, "provisional": True})
    if rz[0]["price"] <= price:
        center = price * 1.02
        rz[0].update({"low": center * .9975, "high": center * 1.0025,
                      "price": center, "provisional": True})
    return {"supports": sz[:3], "resistances": rz[:3], "profile": profile,
            "support": sz[0]["price"], "resistance": rz[0]["price"]}


def hesitation_analysis(df: pd.DataFrame) -> dict:
    x = add_indicators(df).tail(50)
    if len(x) < 30:
        return {"status": "INSUFFICIENT", "score": 0, "range_pct": np.nan, "atr_compression": np.nan,
                "relative_volume": np.nan, "interpretation": "بيانات غير كافية"}
    recent = x.tail(12)
    previous = x.iloc[-24:-12]
    range_pct = (recent.high.max() / recent.low.min() - 1) * 100
    atr_now = float(recent.atr_pct.tail(5).mean())
    atr_prev = float(previous.atr_pct.tail(5).mean())
    compression = atr_now / atr_prev if atr_prev > 0 else np.nan
    rv = float(recent.relative_volume.replace([np.inf, -np.inf], np.nan).median())
    tight = range_pct < max(3.0, atr_now * 5)
    compressed = valid_number(compression) and compression < 0.80
    quiet_volume = valid_number(rv) and rv < 0.90
    score = int(30 * tight + 35 * compressed + 20 * quiet_volume + 15 * (range_pct < 2.0))
    status = "تردد/انكماش" if score >= 55 else "نطاق عرضي" if score >= 35 else "لا يوجد تردد واضح"
    return {"status": status, "score": score, "range_pct": range_pct, "atr_compression": compression,
            "relative_volume": rv, "interpretation": "انكماش سعري مع هدوء نسبي؛ لا يثبت التجميع بمفرده." if score >= 55 else "لا توجد أدلة كافية على انكماش قوي."}


def accumulation_analysis(df: pd.DataFrame) -> dict:
    x = add_indicators(df).tail(90)
    if len(x) < 45:
        return {"score": 0, "label": "بيانات غير كافية", "warning": "عدد الشموع غير كافٍ"}
    recent, prior = x.tail(20), x.iloc[-40:-20]
    range_pct = (recent.high.max() / recent.low.min() - 1) * 100
    rv = safe_float(recent.relative_volume.replace([np.inf, -np.inf], np.nan).median())
    close_location = safe_float(((recent.close - recent.low) / (recent.high - recent.low).replace(0, np.nan)).mean())
    cmf_now, cmf_prior = safe_float(recent.cmf20.mean()), safe_float(prior.cmf20.mean())
    mfi_now = safe_float(recent.mfi.iloc[-1])
    obv_now = safe_float(recent.obv_change20_pct.iloc[-1])
    obv_rising = bool(recent.obv.iloc[-1] > recent.obv.iloc[max(0, len(recent)-10)])
    range_high = float(prior.high.max())
    breakout = bool(recent.close.iloc[-1] > range_high and valid_number(rv) and rv >= 1.25)
    score = 0
    score += 15 if range_pct < 5 else 8 if range_pct < 9 else 0
    score += 15 if valid_number(close_location) and close_location > .60 else 7 if valid_number(close_location) and close_location > .52 else 0
    score += 20 if valid_number(cmf_now) and cmf_now > .05 else 10 if valid_number(cmf_now) and cmf_now > 0 else 0
    score += 15 if valid_number(cmf_now) and valid_number(cmf_prior) and cmf_now > cmf_prior else 0
    score += 15 if obv_rising and (not valid_number(obv_now) or obv_now > 0) else 0
    score += 10 if valid_number(mfi_now) and 50 <= mfi_now <= 80 else 0
    score += 10 if valid_number(rv) and .70 <= rv <= 1.50 else 0
    if breakout:
        score = min(100, score + 10)
    label = "تجميع محتمل مع اختراق" if breakout and score >= 60 else "اشتباه تجميع" if score >= 60 else "محايد/عرضي" if score >= 40 else "لا توجد إشارة تجميع"
    return {"score": int(min(score, 100)), "label": label, "range_pct": range_pct,
            "relative_volume": rv, "close_location": close_location, "cmf": cmf_now,
            "cmf_prior": cmf_prior, "mfi": mfi_now, "obv_change20_pct": obv_now,
            "obv_rising": obv_rising, "breakout_confirmed": breakout, "prior_range_high": range_high,
            "warning": "تقدير متعدد المؤشرات من OHLCV؛ لا يثبت نوايا المؤسسات أو تدفق أوامر حقيقيًا."}


# ------------------------------ LIQUIDITY ------------------------------

@st.cache_data(ttl=45, show_spinner=False)
def get_ticker(product_id: str) -> dict:
    d = cb_get(f"/products/{product_id}/ticker")
    return d if isinstance(d, dict) else {}


@st.cache_data(ttl=45, show_spinner=False)
def get_order_book(product_id: str) -> dict:
    d = cb_get(f"/products/{product_id}/book", {"level": 2})
    return d if isinstance(d, dict) else {}


def liquidity_snapshot(product_id: str) -> dict:
    ticker, book = get_ticker(product_id), get_order_book(product_id)

    def num(v):
        z = safe_float(v, 0.0)
        return max(z, 0.0)

    bid, ask, last = num(ticker.get("bid")), num(ticker.get("ask")), num(ticker.get("price"))
    mid = (bid + ask) / 2 if bid > 0 and ask >= bid else last
    spread = ((ask - bid) / mid * 100) if bid > 0 and ask >= bid and mid > 0 else np.nan

    def depth(levels, band):
        total = 0.0
        for level in levels or []:
            try:
                p, q = num(level[0]), num(level[1])
                if p > 0 and q > 0 and mid > 0 and abs(p / mid - 1) * 100 <= band:
                    total += p * q
            except (TypeError, ValueError, IndexError):
                continue
        return total

    bids, asks = book.get("bids", []), book.get("asks", [])
    b05, a05 = depth(bids, .5), depth(asks, .5)
    b1, a1 = depth(bids, 1), depth(asks, 1)
    total = b05 + a05
    retrieved_at = pd.Timestamp.now(tz="UTC")
    ticker_time = pd.to_datetime(ticker.get("time"), utc=True, errors="coerce")
    ticker_age_seconds = ((retrieved_at - ticker_time).total_seconds()
                          if pd.notna(ticker_time) else np.nan)
    ticker_fresh = bool(valid_number(ticker_age_seconds) and -30 <= ticker_age_seconds <= 300)
    return {"last": last, "bid": bid, "ask": ask, "mid": mid, "spread_pct": spread,
            "bid_depth_0_5": b05, "ask_depth_0_5": a05, "depth_0_5": total,
            "bid_depth_1": b1, "ask_depth_1": a1, "depth_1": b1 + a1,
            "book_imbalance": (b05 - a05) / total if total > 0 else np.nan,
            "book_levels": len(bids) + len(asks), "retrieved_at": retrieved_at.isoformat(),
            "ticker_time": ticker.get("time"), "ticker_age_seconds": ticker_age_seconds,
            "ticker_fresh": ticker_fresh}


# ------------------------------ REGIME / GRID ------------------------------

def classify_market_regime(tfs: dict) -> dict:
    required = ("1h", "4h", "1d")
    missing = [n for n in required if n not in tfs]
    if missing:
        raise MarketDataError("فريمات أساسية مفقودة: " + ", ".join(missing))
    names = [n for n in ("15m", "1h", "4h", "1d") if n in tfs]
    weight_sum = sum(TIMEFRAMES[n]["weight"] for n in names)
    weighted = sum((1 if tfs[n]["trend"] == "صاعد" else -1 if tfs[n]["trend"] == "هابط" else 0)
                   * TIMEFRAMES[n]["weight"] for n in names) / weight_sum
    bullish = sum(TIMEFRAMES[n]["weight"] for n in names if tfs[n]["trend"] == "صاعد") / weight_sum
    bearish = sum(TIMEFRAMES[n]["weight"] for n in names if tfs[n]["trend"] == "هابط") / weight_sum
    four, daily = tfs["4h"], tfs["1d"]
    danger = ((daily["trend"] == "هابط" and four["trend"] == "هابط") or daily["score"] <= 25 or
              (valid_number(four["atr_pct"]) and four["atr_pct"] > 10))
    if danger: regime = "DANGER"
    elif weighted >= .45 and bullish >= .55: regime = "STRONG"
    elif weighted >= .08 and bearish < .35: regime = "NORMAL"
    else: regime = "WEAK"
    timing_available = "15m" in tfs
    timing_quality = tfs.get("15m", {}).get("quality", {}) if timing_available else {}
    timing_clean = bool(timing_available and timing_quality.get("missing", 0) == 0 and timing_quality.get("aligned", False))
    timing = tfs["15m"]["trend"] if timing_available else "غير متاح"
    # Measure actual trend strength and cross-timeframe agreement separately.
    strength_values = [safe_float(tfs[n].get("trend_strength"), 0.0) for n in names]
    trend_strength = float(np.average(strength_values, weights=[TIMEFRAMES[n]["weight"] for n in names])) if strength_values else 0.0
    aligned_bull = sum(TIMEFRAMES[n]["weight"] for n in names if tfs[n]["trend"] == "صاعد")
    aligned_bear = sum(TIMEFRAMES[n]["weight"] for n in names if tfs[n]["trend"] == "هابط")
    alignment_ratio = max(aligned_bull, aligned_bear) / weight_sum if weight_sum else 0.0
    stamps = [pd.to_datetime(tfs[n].get("last_time"), utc=True, errors="coerce") for n in names]
    stamps = [v for v in stamps if pd.notna(v)]
    sync_seconds = float((max(stamps) - min(stamps)).total_seconds()) if stamps else np.inf
    sync_ok = bool(sync_seconds <= 86400)
    alignment = "متوافق صعوديًا" if aligned_bull / weight_sum >= .65 else "متوافق هبوطيًا" if aligned_bear / weight_sum >= .65 else "مختلط"
    buy_allowed = (timing_clean and sync_ok and regime in ("STRONG", "NORMAL") and
                   four["trend"] == "صاعد" and daily["trend"] != "هابط" and timing == "صاعد" and
                   alignment_ratio >= .50 and trend_strength >= 20)
    return {"regime": regime, "weighted_direction": weighted, "bullish_weight": bullish,
            "bearish_weight": bearish, "buy_allowed": bool(buy_allowed), "timing": timing,
            "timing_available": timing_available, "timing_clean": timing_clean, "trend_strength": trend_strength,
            "alignment_ratio": alignment_ratio, "timeframes_sync_seconds": sync_seconds,
            "timeframes_sync_ok": sync_ok, "alignment": alignment}


def adaptive_grid_count(lower: float, upper: float, price: float, atr_pct: float,
                        fee: float, slippage: float, min_grids: int = MIN_GRIDS,
                        max_grids: int = MAX_GRIDS) -> dict:
    vals = [lower, upper, price, atr_pct, fee, slippage]
    if not all(valid_number(v) for v in vals):
        raise ValueError("مدخلات الشبكة تحتوي على قيمة غير رقمية")
    if not (0 < lower < price < upper):
        raise ValueError("نطاق الشبكة غير صالح")
    if not (0 <= fee < .1 and 0 <= slippage < .1):
        raise ValueError("الرسوم أو الانزلاق غير صالح")
    if not (1 <= min_grids <= max_grids <= 100):
        raise ValueError("حدود عدد الشبكات غير صالحة")
    if atr_pct <= 0:
        raise ValueError("بيانات ATR غير كافية")
    cost = (((1 + fee) * (1 + slippage) / ((1 - fee) * (1 - slippage))) - 1) * 100
    target = min(5.0, max(cost * 1.5, atr_pct * .80, .50))
    raw = math.log(upper / lower) / math.log(1 + target / 100)
    grids = int(np.clip(math.floor(raw), min_grids, max_grids))
    levels = np.geomspace(lower, upper, grids + 1)
    spacing = (levels[1] / levels[0] - 1) * 100
    net = (((1 + spacing / 100) * (1 - fee) * (1 - slippage) /
            ((1 + fee) * (1 + slippage))) - 1) * 100
    return {"grids": grids, "target_spacing_pct": target, "actual_spacing_pct": spacing,
            "cost_pct": cost, "range_pct": (upper / lower - 1) * 100,
            "net_grid_pct_est": net, "economic": net > .10,
            "min_grids": min_grids, "max_grids": max_grids}


def calculate_grid(price: float, lower: float, upper: float, atr_pct: float, capital: float,
                   fee: float, slippage: float, cash_pct: float, buy_allowed: bool = True) -> dict:
    if not valid_number(capital) or capital <= 0:
        raise ValueError("رأس المال غير صالح")
    if not valid_number(cash_pct) or not 0 < cash_pct < 100:
        raise ValueError("نسبة النقد غير صالحة")
    a = adaptive_grid_count(lower, upper, price, atr_pct, fee, slippage)
    levels = np.geomspace(lower, upper, a["grids"] + 1)
    buys = [float(v) for v in levels if v < price]
    sells = [float(v) for v in levels if v > price]
    cash, asset_value = capital * cash_pct / 100, capital * (1 - cash_pct / 100)
    asset_units = asset_value / price
    active_buys = buys if buy_allowed and a["economic"] else []
    active_sells = sells if a["economic"] else []
    # Per-order budgets are capped by the corresponding wallet; no negative balances assumed.
    buy_order = cash / len(active_buys) if active_buys else 0.0
    sell_units = asset_units / len(active_sells) if active_sells else 0.0
    return {"levels": [float(v) for v in levels], "buy_levels_prices": active_buys,
            "sell_levels_prices": active_sells, "grids": a["grids"], "spacing_pct": a["actual_spacing_pct"],
            "net_grid_pct_est": a["net_grid_pct_est"], "cash_budget_usd": cash,
            "asset_budget_usd": asset_value, "asset_units_est": asset_units,
            "buy_order_usd": buy_order, "sell_order_value_usd": sell_units * price,
            "sell_order_units": sell_units, "buy_levels": len(active_buys), "sell_levels": len(active_sells),
            "buy_allowed": bool(buy_allowed and a["economic"]), "adaptive": a,
            "inventory_assumption": "محفظة افتراضية مستقلة: النقد والمخزون لا يتجاوزان رأس المال المحدد؛ التنفيذ التاريخي يحسب الرصيد بعد كل تعبئة."}


# ------------------------------ ANALYSIS ------------------------------

def fetch_multi_timeframes(product_id: str) -> tuple[dict, dict]:
    snapshots, metas, errors = {}, {}, {}
    hourly_all = None
    try:
        hourly_all, hourly_meta = fetch_candles(product_id, 3600, 180)
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)
        hourly_60d = hourly_all[hourly_all.time >= cutoff].reset_index(drop=True)
        snapshots["1h"] = _tf_snapshot(hourly_60d, 3600)
        metas["1h"] = dict(hourly_meta, completed_candles=len(hourly_60d), analysis_window_days=60)
    except Exception as exc:
        errors["1h"] = str(exc)
    try:
        if hourly_all is None:
            raise MarketDataError("تعذر بناء 4h بسبب فشل مصدر 1h")
        four = resample_ohlcv(hourly_all, "4h")
        snapshots["4h"] = _tf_snapshot(four, 14400)
        metas["4h"] = {"derived_from":"1h", "granularity_seconds":14400, "completed_candles":len(four)}
    except Exception as exc:
        errors["4h"] = str(exc)
    # Intraday timing frame remains native Coinbase data; no synthetic candles.
    try:
        raw15, meta15 = fetch_candles(product_id, 900, TIMEFRAMES["15m"]["days"])
        snapshots["15m"] = _tf_snapshot(raw15, 900, max_gap_ratio=0.01, max_consecutive_missing=8)
        metas["15m"] = meta15
    except Exception as exc:
        errors["15m"] = str(exc)
    # One daily history powers 1d, 1w and 1M to keep aggregation consistent.
    daily = None
    try:
        daily, daily_meta = fetch_candles(product_id, 86400, TIMEFRAMES["1d"]["days"])
        snapshots["1d"] = _tf_snapshot(daily, 86400)
        metas["1d"] = dict(daily_meta, analysis_window_days=TIMEFRAMES["1d"]["days"])
    except Exception as exc:
        errors["1d"] = str(exc)
    if daily is not None:
        for name in ("1w", "1M"):
            try:
                aggregated = resample_daily_calendar(daily, name)
                snapshots[name] = _calendar_tf_snapshot(aggregated, name)
                metas[name] = {"derived_from":"1d", "completed_candles":len(aggregated),
                               "first_candle":aggregated.time.iloc[0].isoformat(),
                               "last_candle":aggregated.time.iloc[-1].isoformat(),
                               "method":"COMPLETE_UTC_CALENDAR_BUCKETS_ONLY"}
            except Exception as exc:
                errors[name] = str(exc)
    required = [n for n in ("1h", "4h", "1d") if n not in snapshots]
    if required:
        raise TimeframeLoadError(errors, [n for n in TIMEFRAME_ORDER if n in snapshots])
    snapshots = {name:snapshots[name] for name in TIMEFRAME_ORDER if name in snapshots}
    metas = {name:metas[name] for name in TIMEFRAME_ORDER if name in metas}
    errors = {name:errors[name] for name in TIMEFRAME_ORDER if name in errors}
    return snapshots, {"timeframes":metas, "errors":errors}


def analyze(product_id: str, market_row: dict, capital: float, fee: float, slippage: float,
            cash_pct: float, min_volume: float, max_spread: float, min_depth: float) -> dict:
    tfs, tf_meta = fetch_multi_timeframes(product_id)
    hourly, df = tfs["1h"], tfs["1h"]["dataframe"]
    liquidity = liquidity_snapshot(product_id)
    if not liquidity.get("ticker_fresh", False):
        raise MarketDataError("بيانات Ticker قديمة أو بلا توقيت صالح؛ تم إيقاف التحليل بدل الاعتماد على سعر غير موثوق")
    candle_price = float(df.close.iloc[-1])
    ticker_price = liquidity["last"]
    price = ticker_price if ticker_price > 0 else candle_price
    if not valid_number(price) or price <= 0:
        raise MarketDataError("السعر الحالي غير صالح")
    price_diff_pct = abs(price / candle_price - 1) * 100 if candle_price > 0 else np.nan
    if valid_number(price_diff_pct) and price_diff_pct > 3:
        raise MarketDataError(f"فرق السعر بين Ticker وآخر شمعة {price_diff_pct:.2f}%؛ يلزم التحقق من حداثة البيانات")
    structure = price_structure(tfs["4h"]["dataframe"], price)
    support, resistance = structure["support"], structure["resistance"]
    atr_pct = hourly["atr_pct"]
    if not valid_number(atr_pct) or atr_pct <= 0:
        raise MarketDataError("ATR غير صالح")
    hesitation = hesitation_analysis(df)
    accumulation = accumulation_analysis(df)
    buffer = max(.04, 2.5 * atr_pct / 100)
    lower = min(support, price * (1 - buffer))
    upper = max(resistance, price * (1 + buffer))
    if not lower < price < upper:
        lower, upper = price * .95, price * 1.05
    regime = classify_market_regime(tfs)
    recent = df.tail(24)
    expected_24 = 24
    if len(recent) == expected_24:
        diffs = recent.time.diff().dt.total_seconds().dropna()
        coverage = float((len(recent) / expected_24) * (1 if (diffs == 3600).all() else 0))
    else:
        coverage = 0.0
    candle_volume24 = float((recent.volume * recent.close).sum()) if coverage == 1 else 0.0
    market_volume = market_row.get("total_volume", np.nan) if isinstance(market_row, dict) else np.nan
    volume24 = candle_volume24
    grid = calculate_grid(price, lower, upper, atr_pct, capital, fee, slippage, cash_pct, regime["buy_allowed"])
    weights = {n: TIMEFRAMES[n]["weight"] for n in CORE_TIMEFRAMES if n in tfs}
    base_score = sum(tfs[n]["score"] * weights[n] for n in weights) / sum(weights.values())
    score = int(round(base_score))
    warnings = []
    if not regime["buy_allowed"]:
        warnings.append("شراء جديد محظور: فريم 15m أو توافق الفريمات/قوة الاتجاه غير مؤهل")
    if not regime.get("timeframes_sync_ok", False):
        warnings.append("طوابع آخر الشموع بين الفريمات غير متزامنة")
    if volume24 < min_volume:
        warnings.append("حجم Coinbase التقديري أقل من الحد المطلوب أو بيانات 24 ساعة غير مكتملة")
        score -= 15
    spread = liquidity["spread_pct"]
    if not valid_number(spread):
        warnings.append("تعذر قياس السبريد")
        score -= 10
    elif spread > max_spread:
        warnings.append("السبريد أعلى من حد الإعدادات")
        score -= 20
    depth = liquidity["depth_0_5"]
    if not valid_number(depth) or depth < min_depth:
        warnings.append("عمق دفتر الأوامر داخل 0.5% أقل من حد الإعدادات")
        score -= 15
    if atr_pct > 8:
        warnings.append("تذبذب مرتفع")
        score -= 15
    if grid["net_grid_pct_est"] <= .10:
        warnings.append("صافي المسافة لا يوفر هامشًا كافيًا بعد الرسوم والانزلاق")
        score -= 25
    if hesitation["score"] >= 55:
        warnings.append("السعر في حالة تردد/انكماش؛ اتجاه الاختراق غير مؤكد")
    if accumulation["score"] >= 65:
        warnings.append("اشتباه تجميع وفق OHLCV؛ يحتاج تأكيدًا بالحجم والاختراق")
    score = int(np.clip(score, 0, 100))
    # These are explicit hard gates, not merely score penalties.
    hard_blocks = []
    if not regime["buy_allowed"]: hard_blocks.append("REGIME_15M_ALIGNMENT")
    if not regime.get("timeframes_sync_ok", False): hard_blocks.append("TIMEFRAME_TIMESTAMP_MISMATCH")
    if coverage < 1: hard_blocks.append("INCOMPLETE_24H_CANDLES")
    if volume24 < min_volume: hard_blocks.append("LOW_24H_VOLUME")
    if not valid_number(spread) or spread > max_spread: hard_blocks.append("SPREAD")
    if not valid_number(depth) or depth < min_depth: hard_blocks.append("ORDER_BOOK_DEPTH")
    if grid["net_grid_pct_est"] <= .10: hard_blocks.append("GRID_NET_EDGE")
    if score < 50: hard_blocks.append("LOW_SCORE")
    mode = "NO_TRADE" if hard_blocks else ("HIGH" if score >= 80 else "MEDIUM" if score >= 65 else "LOW")
    return {"symbol": product_id, "market": market_row, "price": price, "candle_close": candle_price,
            "ticker_candle_diff_pct": price_diff_pct, "trend": hourly["trend"], "technical_score": hourly["score"],
            "trend_strength": regime.get("trend_strength"), "alignment_ratio": regime.get("alignment_ratio"),
            "score": score, "mode": mode, "hard_blocks": hard_blocks,
            "support": support, "resistance": resistance, "structure": structure,
            "atr_pct": atr_pct, "rsi": hourly["rsi"], "adx": hourly["adx"],
            "ema20": hourly["ema20"], "ema50": hourly["ema50"], "ema200": hourly["ema200"],
            "cmf": hourly["cmf"], "obv_change20_pct": hourly["obv_change20_pct"], "mfi": hourly["mfi"],
            "macd": safe_float(df.macd.iloc[-1]), "volume_24h_est": volume24,
            "coingecko_volume_24h": market_volume, "volume_24h_coverage": coverage,
            "spread_pct": spread, "ticker_age_seconds": liquidity["ticker_age_seconds"],
            "ticker_fresh": liquidity["ticker_fresh"], "bid_depth_usd": liquidity["bid_depth_0_5"],
            "ask_depth_usd": liquidity["ask_depth_0_5"], "total_depth_usd": depth,
            "book_imbalance": liquidity["book_imbalance"], "bid": liquidity["bid"], "ask": liquidity["ask"],
            "lower": lower, "upper": upper, "grid": grid, "warnings": warnings, "candles": len(df),
            "candle_meta": tf_meta, "dataframe": df, "timeframes": tfs, "regime": regime,
            "hesitation": hesitation, "accumulation": accumulation,
            "last_candle_utc": df.time.iloc[-1].isoformat()}


# ------------------------------ BACKTEST ------------------------------

def backtest_grid_engine(df: pd.DataFrame, fee: float, slippage: float, capital: float = 1000.0,
                         cash_pct: float = 50.0, lookback: int = 500) -> dict:
    """Conservative OHLC grid simulation with wallet accounting, fees and stop/rebalance rules.

    If both sides are touched in one candle, only the adverse/first conservative fill is taken;
    no same-candle round trip is assumed because intrabar path is unknown.
    """
    x = add_indicators(df.tail(lookback).copy()).reset_index(drop=True)
    if len(x) < 100:
        return {"status": "INSUFFICIENT", "bars": len(x)}
    if not (capital > 0 and 0 < cash_pct < 100 and 0 <= fee < .1 and 0 <= slippage < .1):
        return {"status": "INVALID_PARAMETERS"}
    start = max(60, min(120, len(x)//4))
    cash = capital * cash_pct / 100.0
    units = (capital - cash) / float(x.close.iloc[start])
    initial_equity = cash + units * float(x.close.iloc[start])
    fills = buys = sells = 0
    fees_paid = 0.0
    stopped = False
    stop_reason = ""
    rebalances = 0
    ambiguous_bars = 0
    peak_equity = initial_equity
    max_dd = 0.0
    grid = None
    pending_buy, pending_sell = {}, {}
    last_regime_check = start
    for i in range(start + 1, len(x)):
        row, prev = x.iloc[i], x.iloc[i-1]
        price = float(row.close)
        decision_price = float(prev.close)  # only information available before this candle opens
        atr_pct = safe_float(prev.atr_pct)
        if not valid_number(atr_pct) or atr_pct <= 0:
            continue
        # Re-evaluate grid on close only, so today's orders never use future information.
        if grid is None or i - last_regime_check >= 12:
            last_regime_check = i
            ema50, ema200, adx = safe_float(prev.ema50), safe_float(prev.ema200), safe_float(prev.adx)
            bearish = (valid_number(ema50) and valid_number(ema200) and ema50 < ema200 and
                       valid_number(adx) and adx >= 22)
            volatility_shock = valid_number(atr_pct) and atr_pct >= 8.0
            if bearish or volatility_shock:
                stopped = True
                stop_reason = "اتجاه هابط قوي (EMA50<EMA200 وADX مرتفع)" if bearish else "صدمة تذبذب: ATR% وصل إلى 8% أو أكثر"
                break
            lower = decision_price * max(.75, 1 - max(.06, atr_pct / 100 * 8))
            upper = decision_price * min(1.25, 1 + max(.06, atr_pct / 100 * 8))
            if grid is not None:
                old_lo, old_hi = grid[0], grid[1]
                if decision_price < old_lo * .985 or decision_price > old_hi * 1.015:
                    rebalances += 1
            grid = (lower, upper)
            levels = np.geomspace(lower, upper, 9)
            pending_buy = {float(v): True for v in levels if v < decision_price}
            pending_sell = {float(v): True for v in levels if v > decision_price}
        if stopped or grid is None:
            break
        # Fill no more than one side per candle; ambiguous intrabar order is skipped.
        hit_buys = [v for v in pending_buy if float(row.low) <= v]
        hit_sells = [v for v in pending_sell if float(row.high) >= v]
        candidates = []
        if hit_buys: candidates.append((max(hit_buys), "BUY"))
        if hit_sells: candidates.append((min(hit_sells), "SELL"))
        if not candidates:
            equity = cash + units * price
            peak_equity = max(peak_equity, equity)
            max_dd = min(max_dd, (equity / peak_equity - 1) * 100 if peak_equity else 0)
            if max_dd <= -12.0:
                stopped, stop_reason = True, "إيقاف حماية: تراجع رأس المال تجاوز 12%"
                break
            continue
        # OHLC cannot reveal which side traded first; skip ambiguous two-sided candles.
        if len(candidates) == 2:
            ambiguous_bars += 1
            equity = cash + units * price
            peak_equity = max(peak_equity, equity)
            max_dd = min(max_dd, (equity / peak_equity - 1) * 100 if peak_equity else 0)
            if max_dd <= -12.0:
                stopped, stop_reason = True, "إيقاف حماية: تراجع رأس المال تجاوز 12%"
                break
            continue
        fill_price, side = candidates[0]
        execution = fill_price * (1 + slippage if side == "BUY" else 1 - slippage)
        if side == "BUY" and cash > 0:
            budget = min(cash, max(initial_equity * .04, capital * .01))
            qty = budget / (execution * (1 + fee)) if execution > 0 else 0
            cost = qty * execution
            fee_paid = cost * fee
            if qty > 0 and cost + fee_paid <= cash:
                cash -= cost + fee_paid; units += qty; fees_paid += fee_paid
                pending_buy.pop(fill_price, None); buys += 1; fills += 1
        elif side == "SELL" and units > 0:
            qty = min(units, max((initial_equity * .04) / execution, units * .01))
            gross = qty * execution; fee_paid = gross * fee
            cash += gross - fee_paid; units -= qty; fees_paid += fee_paid
            pending_sell.pop(fill_price, None); sells += 1; fills += 1
        equity = cash + units * price
        peak_equity = max(peak_equity, equity)
        max_dd = min(max_dd, (equity / peak_equity - 1) * 100 if peak_equity else 0)
        if max_dd <= -12.0:
            stopped, stop_reason = True, "إيقاف حماية: تراجع رأس المال تجاوز 12%"
            break
    final_price = float(x.close.iloc[-1])
    final_equity = cash + units * final_price
    ret = (final_equity / initial_equity - 1) * 100 if initial_equity else 0.0
    return {"status": "STOPPED" if stopped else "COMPLETED", "bars": len(x)-start,
            "initial_equity_usd": initial_equity, "final_equity_usd": final_equity,
            "net_return_pct": ret, "max_drawdown_pct": max_dd, "fills": fills,
            "buy_fills": buys, "sell_fills": sells, "ambiguous_bars_skipped": ambiguous_bars,
            "fees_paid_usd": fees_paid, "cash_end_usd": cash, "inventory_units_end": units,
            "inventory_value_end_usd": units * final_price, "rebalances": rebalances,
            "stop_reason": stop_reason,
            "execution_model": "OHLC conservative; one side max per candle; fee+slippage; cash/inventory ledger",
            "limitations": "تقريب OHLC وليس سجل صفقات Level-2؛ الأوامر تُحدد من إغلاق الشمعة السابقة، وتُهمل الشمعة إذا لم يمكن تحديد ترتيب لمس جانبي الشبكة."}


def backtest_grid_proxy(df: pd.DataFrame, fee: float, slippage: float, lookback: int = 300) -> dict:
    """Buy-and-hold reference proxy only; this is not a grid strategy backtest."""
    x = df.tail(lookback).copy()
    if len(x) < 80:
        return {"status": "INSUFFICIENT", "bars": len(x)}
    ind = add_indicators(x)
    ret = ind.close.pct_change().dropna()
    gross = float((1 + ret).prod() - 1)
    turnover_proxy = float(ret.abs().sum())
    round_trip_cost = ((1 + fee) * (1 + slippage) / ((1 - fee) * (1 - slippage))) - 1
    cost_est = turnover_proxy * round_trip_cost
    net = gross - cost_est
    dd = (ind.close / ind.close.cummax() - 1).min() * 100
    win = float((ret > 0).mean() * 100)
    return {"status": "BUY_HOLD_PROXY_NOT_GRID", "bars": len(x), "buy_hold_return_pct": gross * 100,
            "estimated_turnover_cost_pct": cost_est * 100, "net_proxy_return_pct": net * 100,
            "max_drawdown_close_only_pct": float(dd), "positive_bar_pct": win,
            "warning": "مرجع Buy & Hold تقريبي فقط؛ لا يحاكي تعبئة أوامر Grid أو High/Low أو المخزون والسيولة."}


# ------------------------------ TABLES / UI ------------------------------

def make_scan_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if r.get("mode") == "ERROR":
            tf_errors = r.get("timeframe_errors", {})
            tf_available = set(r.get("available_timeframes", []))
            row = {"Pair": r.get("symbol"), "Mode": "ERROR", "Score": 0, "Global Rank": np.nan,
                   "Warnings": " | ".join(r.get("warnings", []))}
            for tf in TIMEFRAME_ORDER:
                row[f"{tf} Status"] = "غير متاح" if tf in tf_errors else "متاح" if tf in tf_available else "لم يكتمل التحقق"
                row[f"{tf} Error"] = tf_errors.get(tf, "")
            rows.append(row)
            continue
        g, rg, m = r.get("grid", {}), r.get("regime", {}), r.get("market", {})
        rows.append({"Pair": r.get("symbol"), "Mode": r.get("mode"), "Regime": rg.get("regime"),
                     "Buy Allowed": rg.get("buy_allowed"), "Hard Blocks": ", ".join(r.get("hard_blocks", [])),
                     "TF Alignment": rg.get("alignment"), "Alignment %": rg.get("alignment_ratio", np.nan) * 100,
                     "Trend Strength": rg.get("trend_strength"), "Time Sync": rg.get("timeframes_sync_ok"), "Score": r.get("score"),
                     "Trend 1h": r.get("trend"), "Global Rank": m.get("market_cap_rank"),
                     "Market Cap USD": m.get("market_cap"), "CoinGecko Volume USD": m.get("total_volume"),
                     "Price USD": r.get("price"), "Coinbase 24h Estimate USD": r.get("volume_24h_est"),
                     "24h Coverage": r.get("volume_24h_coverage"), "Spread %": r.get("spread_pct"),
                     "Depth 0.5% USD": r.get("total_depth_usd"), "Book Imbalance": r.get("book_imbalance"),
                     "RSI 1h": r.get("rsi"), "ADX 1h": r.get("adx"), "Trend Strength": r.get("trend_strength"),
                     "CMF20": r.get("cmf"), "OBV Change20 %": r.get("obv_change20_pct"), "MFI": r.get("mfi"), "ATR 1h %": r.get("atr_pct"),
                     "15m Status": ("متاح" if "15m" in r.get("timeframes", {}) and r["timeframes"]["15m"]["quality"].get("missing", 0) == 0 else "متاح بتحفظ" if "15m" in r.get("timeframes", {}) else "غير متاح"),
                     "15m Error": r.get("candle_meta", {}).get("errors", {}).get("15m", ""),
                     "Hesitation": r.get("hesitation", {}).get("score"),
                     "Accumulation": r.get("accumulation", {}).get("score"),
                     "Grid Count": g.get("grids"), "Grid Spacing %": g.get("spacing_pct"),
                     "Grid Lower": r.get("lower"), "Grid Upper": r.get("upper"),
                     "Net Cycle % Est.": g.get("net_grid_pct_est"), "Warnings": " | ".join(r.get("warnings", []))})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    for col, default in (("Score", 0), ("Global Rank", np.nan), ("Pair", ""), ("Mode", "ERROR")):
        if col not in out:
            out[col] = default
    return out.sort_values(["Score", "Global Rank"], ascending=[False, True], na_position="last").reset_index(drop=True)


def fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    return f"{float(value):,.{digits}f}{suffix}" if valid_number(value) else "N/A"



def explain_timeframe_ar(name: str, snap: dict) -> str:
    labels = {"15m":"توقيت الدخول قصير جدًا", "1h":"الزخم قصير الأجل", "4h":"اتجاه متوسط الأجل", "1d":"الاتجاه اليومي العام", "1w":"تأكيد الاتجاه الأسبوعي", "1M":"الاتجاه الشهري طويل الأجل"}
    parts = [labels.get(name, name) + f": الاتجاه {snap.get('trend','غير متاح')}، درجة الاتجاه {snap.get('score','—')}/100."]
    rsi, adx = snap.get("rsi"), snap.get("adx")
    if valid_number(rsi):
        parts.append("RSI يشير لتشبع بيعي" if rsi < 30 else "RSI يشير لتشبع شرائي" if rsi > 70 else "RSI في نطاق غير متطرف")
    else:
        parts.append("RSI غير متاح لعدم كفاية التاريخ")
    if valid_number(adx):
        parts.append("ADX اتجاه قوي نسبيًا" if adx >= 25 else "ADX اتجاه في طور التكوّن" if adx >= 20 else "ADX اتجاه ضعيف/غير واضح")
    else:
        parts.append("ADX غير متاح لعدم كفاية التاريخ")
    if valid_number(snap.get("ema20")) and valid_number(snap.get("ema50")):
        parts.append("EMA20 أعلى EMA50" if snap["ema20"] > snap["ema50"] else "EMA20 أسفل EMA50" if snap["ema20"] < snap["ema50"] else "EMA20 يساوي EMA50 تقريبًا")
    else:
        parts.append("مقارنة EMA20/50 غير مكتملة")
    if not valid_number(snap.get("ema200")):
        parts.append("EMA200 غير متاح؛ التاريخ المتوفر لا يكفي لـ200 شمعة")
    else:
        parts.append("السعر أعلى EMA200" if snap["close"] > snap["ema200"] else "السعر أسفل EMA200")
    if valid_number(snap.get("macd_hist")):
        parts.append("زخم MACD موجب" if snap["macd_hist"] > 0 else "زخم MACD سالب" if snap["macd_hist"] < 0 else "زخم MACD محايد")
    if valid_number(snap.get("atr_pct")):
        parts.append(f"التذبذب ATR يساوي {snap['atr_pct']:.2f}% من السعر")
    q = snap.get("quality", {})
    if q.get("missing", 0):
        parts.append(f"تنبيه جودة: {q['missing']} فترات مفقودة، التغطية {q.get('coverage',0):.1%}")
    if name in ("1w", "1M"):
        parts.append("الفريم مشتق من أيام UTC مكتملة فقط، ولا يؤثر منفردًا على السماح بالشراء")
    return "؛ ".join(parts) + "."


def explain_overall_ar(r: dict) -> str:
    rg = r.get("regime", {})
    pieces = [f"النظام العام {rg.get('regime','غير محدد')}",
              f"توافق الفريمات {rg.get('alignment','غير محدد')} بنسبة {safe_float(rg.get('alignment_ratio'),0)*100:.1f}%",
              f"قوة الاتجاه {safe_float(rg.get('trend_strength'),0):.1f}/100"]
    if rg.get("buy_allowed"):
        pieces.append("شروط السماح بالشراء متحققة وفق قواعد المحرك الحالية")
    else:
        pieces.append("الشراء الجديد غير مسموح حاليًا بسبب بوابة التوقيت أو توافق الاتجاه أو جودة البيانات")
    long_terms = []
    for n in ("1w", "1M"):
        snap = r.get("timeframes", {}).get(n)
        if snap:
            long_terms.append(f"{n} {snap['trend']}")
    if long_terms:
        pieces.append("التأكيد طويل الأجل: " + "، ".join(long_terms))
    else:
        pieces.append("التأكيد الأسبوعي/الشهري غير متاح بسبب نقص التاريخ أو عدم اكتمال الفترات")
    pieces.append("النتيجة تقدير احتمالي وليست ضمانًا لاتجاه السعر أو الربح")
    return "؛ ".join(pieces) + "."


def show_result(r: dict, fee: float, slippage: float) -> None:
    cols = st.columns(4)
    cols[0].metric("MODE", r["mode"])
    cols[1].metric("Score", f'{r["score"]}/100')
    cols[2].metric("Regime", r["regime"]["regime"])
    cols[3].metric("السعر الحالي", f'{r["price"]:.8g} USD')
    st.caption(f'آخر شمعة UTC: {r["last_candle_utc"]} | فرق السعر عن إغلاق الشمعة: {fmt(r.get("ticker_candle_diff_pct"), 2, "%")} | عمر Ticker: {fmt(r.get("ticker_age_seconds"), 0, " ثانية")}')
    st.write(f'الدعم الأقرب: **{r["support"]:.8g}** | المقاومة الأقرب: **{r["resistance"]:.8g}**')
    st.write(f'RSI: {fmt(r["rsi"])} | ADX: {fmt(r["adx"])} | قوة الاتجاه: {fmt(r.get("trend_strength"))}/100 | ATR: {fmt(r["atr_pct"], 2, "%")} | Spread: {fmt(r["spread_pct"], 4, "%")}')
    st.write(f'CMF20: {fmt(r.get("cmf"), 3)} | OBV تغير 20 شمعة: {fmt(r.get("obv_change20_pct"), 2, "%")} | MFI: {fmt(r.get("mfi"), 1)}')
    st.write(f'توافق الفريمات: **{r["regime"]["alignment"]}** ({fmt(r["regime"].get("alignment_ratio", 0)*100, 1, "%")}) | توقيت 15m: **{r["regime"]["timing"]}** | تزامن الطوابع: **{"سليم" if r["regime"].get("timeframes_sync_ok") else "غير سليم"}** | السماح بالشراء: **{"نعم" if r["regime"]["buy_allowed"] else "لا"}**')
    st.caption("قراءة القرار: النظام STRONG يعني توافقًا صاعدًا أقوى، NORMAL يعني ميلًا إيجابيًا بشروط أقل، WEAK يعني غياب توافق كافٍ، وDANGER يعني وجود مخاطر اتجاه/تذبذب مرتفعة. السماح بالشراء بوابة منفصلة ولا يساوي توصية استثمارية.")
    st.caption("الدعم منطقة قد يظهر قربها طلب، والمقاومة منطقة قد يظهر قربها عرض؛ هما مناطق احتمالية وليستا مستويات مضمونة للارتداد أو الاختراق.")
    # Always render all configured timeframes in a fixed order. Keep 15m visible
    # even when its download/quality check fails, with the actual failure reason.
    tf_rows = []
    tf_errors = r.get("candle_meta", {}).get("errors", {})
    for n in TIMEFRAME_ORDER:
        v = r.get("timeframes", {}).get(n)
        if v is None:
            tf_rows.append({"الفريم": n, "الحالة": "غير متاح", "الاتجاه": "—",
                            "Score": np.nan, "RSI": np.nan, "ADX": np.nan,
                            "ATR %": np.nan, "تغطية": np.nan, "فجوات": np.nan,
                            "آخر شمعة": "—", "سبب عدم الإتاحة": tf_errors.get(n, "لم تُرجع البيانات")})
            continue
        tf_status = "متاح" if v["quality"].get("missing", 0) == 0 else "متاح بتحفظ"
        tf_rows.append({"الفريم": n, "الحالة": tf_status, "الاتجاه": v["trend"], "Score": v["score"],
                        "RSI": v["rsi"], "ADX": v["adx"], "ATR %": v["atr_pct"],
                        "تغطية": v["quality"]["coverage"], "فجوات": v["quality"]["missing"],
                        "آخر شمعة": v["last_time"], "سبب عدم الإتاحة": v["quality"].get("warning") or "—"})
    st.dataframe(pd.DataFrame(tf_rows), use_container_width=True, hide_index=True)
    st.subheader("التفسير العربي للفريمات")
    st.info(explain_overall_ar(r))
    for name in TIMEFRAME_ORDER:
        snap = r.get("timeframes", {}).get(name)
        if snap:
            with st.expander(f"شرح فريم {name}"):
                st.write(explain_timeframe_ar(name, snap))
    if "15m" not in r.get("timeframes", {}):
        st.warning("فريم 15m غير متاح؛ لذلك الشراء الجديد محظور. السبب: " + str(tf_errors.get("15m", "غير محدد")))
    elif r["timeframes"]["15m"]["quality"].get("missing", 0) > 0:
        q15 = r["timeframes"]["15m"]["quality"]
        st.warning(
            f"فريم 15m متاح بتحفظ: {q15['missing']} شمعة مفقودة، "
            f"التغطية {q15['coverage']:.2%}، وأكبر فجوة {q15['max_consecutive_missing']} شموع. "
            "لم يتم إنشاء شموع أو أسعار بديلة. التحليل ظاهر، لكن إشارة/أوامر الشراء محظورة لأن بيانات التوقيت غير مكتملة."
        )
    st.subheader("معاني المؤشرات والنتائج")
    st.markdown("""
- **RSI:** أقل من 30 تشبع بيعي، وأعلى من 70 تشبع شرائي؛ لا يكفي وحده لاتخاذ قرار شراء أو بيع.
- **ADX:** أقل من 20 اتجاه ضعيف، ومن 20 إلى 25 اتجاه يتكوّن، وفوق 25 اتجاه أقوى. اتجاه الحركة يحدده تقاطع +DI و-DI.
- **MACD Histogram:** موجب يعني زخمًا صاعدًا نسبيًا، وسالب يعني زخمًا هابطًا نسبيًا؛ تغيره أهم من قراءة منفردة.
- **EMA20/50/200:** متوسطات سعرية؛ ترتيبها وموقع السعر منها يساعدان في قراءة الاتجاه. عدم ظهور قيمة يعني أن عدد الشموع غير كافٍ.
- **ATR %:** مقياس التذبذب نسبةً للسعر، وليس توقعًا لاتجاه الحركة.
- **CMF / OBV / MFI:** مؤشرات ضغط سيولة مشتقة من السعر والحجم، وليست سجلًا لتدفقات المؤسسات.
- **Spread:** الفرق النسبي بين أفضل طلب وأفضل عرض؛ ارتفاعه يزيد تكلفة الدخول والخروج.
- **Bid/Ask Depth:** قيمة الأوامر الظاهرة قرب السعر؛ قد تتغير أو تُلغى ولا تضمن تنفيذًا.
- **Book Imbalance:** مقارنة عمق الشراء بعمق البيع؛ قراءة لحظية وليست اتجاهًا مؤكدًا.
- **POC / VAL / VAH:** مستويات حجم تداول تقديرية موزعة على نطاقات الشموع، وليست حجمًا حقيقيًا لكل سعر.
- **التردد والتجميع:** إشارات استدلالية من OHLCV؛ لا تثبت تجميعًا مؤسسيًا.
- **صافي دورة Grid:** تقدير بعد الرسوم والانزلاق وفق المسافة المفترضة؛ ليس عائدًا مضمونًا ولا تنفيذًا فعليًا.
- **المحاكاة التاريخية:** اختبار مرجعي تقريبي؛ لا يحاكي كل تفاصيل أوامر Grid الحقيقية.
""")
    st.subheader("الدعم والمقاومة")
    zones = []
    for typ, arr in (("دعم", r["structure"]["supports"]), ("مقاومة", r["structure"]["resistances"])):
        for z in arr:
            zones.append({"النوع": typ, "من": z["low"], "إلى": z["high"], "المركز": z["price"],
                          "القوة": z["strength"], "عدد الاختبارات": z["touches"],
                          "آخر اختبار": z["last_test"], "مؤقت": z.get("provisional", False)})
    st.dataframe(pd.DataFrame(zones), use_container_width=True, hide_index=True)
    p = r["structure"]["profile"]
    st.write(f'Volume Profile التقديري — POC: {fmt(p["poc"], 8)} | VAL: {fmt(p["val"], 8)} | VAH: {fmt(p["vah"], 8)}')
    st.caption("Volume Profile يوزع حجم كل شمعة بالتناسب على نطاق Low–High؛ يظل تقديرًا لأن بيانات الصفقات الفعلية عند كل سعر غير متاحة.")
    if all(valid_number(p.get(k)) for k in ("poc", "val", "vah")):
        profile_read = ("السعر أعلى منطقة القيمة VAH" if r["price"] > p["vah"] else
                        "السعر أسفل منطقة القيمة VAL" if r["price"] < p["val"] else
                        "السعر داخل نطاق القيمة VAL–VAH")
        st.caption(f"قراءة مستويات الحجم: {profile_read}؛ وPOC هو مستوى أعلى حجم تقديري داخل العينة.")
    else:
        st.caption("مستويات POC/VAL/VAH غير متاحة من العينة الحالية.")
    h, ac = r["hesitation"], r["accumulation"]
    c = st.columns(2)
    c[0].metric("تردد السعر", f'{h["score"]}/100', h["status"])
    c[1].metric("اشتباه التجميع", f'{ac["score"]}/100', ac["label"])
    st.caption(f'CMF: {fmt(ac.get("cmf"), 3)} | MFI: {fmt(ac.get("mfi"), 1)} | OBV rising: {ac.get("obv_rising")} | اختراق مؤكد نسبيًا: {ac.get("breakout_confirmed")}')
    st.caption("درجات التردد والتجميع استدلالية من OHLCV ولا تثبت تدفق أوامر المؤسسات.")
    st.write(("التردد مرتفع نسبيًا؛ السعر يتحرك في نطاق/زخم أقل وضوحًا." if h.get("score",0) >= 55 else "التردد منخفض نسبيًا؛ لا تظهر إشارة انكماش قوية حسب المقياس الحالي.") + " " +
             ("اشتباه التجميع مرتفع نسبيًا ويحتاج تأكيد اختراق وحجم تداول." if ac.get("score",0) >= 65 else "لا توجد حاليًا درجة اشتباه تجميع مرتفعة حسب مقياس OHLCV."))
    liq = st.columns(4)
    liq[0].metric("عمق Bid داخل 0.5%", f'${r["bid_depth_usd"]:,.0f}')
    liq[1].metric("عمق Ask داخل 0.5%", f'${r["ask_depth_usd"]:,.0f}')
    liq[2].metric("اختلال الدفتر", fmt(r["book_imbalance"], 3))
    liq[3].metric("صافي دورة الشبكة", f'{r["grid"]["net_grid_pct_est"]:.3f}%')
    imbalance = safe_float(r.get("book_imbalance"))
    if valid_number(imbalance):
        book_read = "ميل أوامر ظاهر للشراء" if imbalance > 0.10 else "ميل أوامر ظاهر للبيع" if imbalance < -0.10 else "دفتر الأوامر متوازن نسبيًا"
    else:
        book_read = "اختلال دفتر الأوامر غير متاح"
    spread_read = "السبريد منخفض نسبيًا" if valid_number(r.get("spread_pct")) and r["spread_pct"] <= 0.20 else "السبريد مرتفع نسبيًا" if valid_number(r.get("spread_pct")) else "السبريد غير متاح"
    st.caption(f"قراءة السيولة اللحظية: {book_read}؛ {spread_read}. العمق المعروض قد يتغير ولا يضمن تنفيذ الأوامر.")
    g = r["grid"]
    st.subheader("الشبكات التكيفية — تقدير نظري")
    c = st.columns(4)
    c[0].metric("عدد الشبكات", g["grids"])
    c[1].metric("المسافة الفعلية", f'{g["spacing_pct"]:.3f}%')
    c[2].metric("أمر الشراء", f'${g["buy_order_usd"]:.2f}')
    c[3].metric("قيمة البيع", f'${g["sell_order_value_usd"]:.2f}')
    st.write(f'النقد المتاح المفترض: ${g["cash_budget_usd"]:.2f} | مخزون الأصل المفترض: ${g["asset_budget_usd"]:.2f} | كمية مكافئة عند السعر الحالي: {g["asset_units_est"]:.8g}')
    st.caption(g["inventory_assumption"])
    st.caption(("المسافة التقديرية تغطي الرسوم والانزلاق بهامش حسابي مبدئي." if g["net_grid_pct_est"] > 0.10 else "المسافة التقديرية لا تترك هامشًا كافيًا بعد الرسوم والانزلاق؛ لا تعتبر الشبكة مجدية حسابيًا حاليًا.") + " أوامر الشراء والبيع المعروضة افتراضية ولا تُرسل للمنصة.")
    st.dataframe(pd.DataFrame({"Grid level USD": g["levels"],
                               "Side": ["BUY" if x < r["price"] else "SELL" if x > r["price"] else "CURRENT PRICE — NO ORDER" for x in g["levels"]]}),
                 use_container_width=True, hide_index=True)
    if r["hard_blocks"]:
        st.error("موانع التداول الصلبة: " + " | ".join(r["hard_blocks"]))
    if r["warnings"]:
        st.warning(" | ".join(r["warnings"]))
    bt_capital = g["cash_budget_usd"] + g["asset_budget_usd"]
    bt_cash_pct = (g["cash_budget_usd"] / bt_capital * 100) if bt_capital > 0 else 50.0
    bt = backtest_grid_engine(r["dataframe"], fee, slippage, capital=bt_capital, cash_pct=bt_cash_pct)
    st.subheader("محاكاة Grid تاريخية — تنفيذ افتراضي محافظ")
    st.json(bt)
    st.caption("قراءة الاختبار: النتيجة مرجع Buy & Hold تقريبي على الإغلاق، وليست محاكاة تنفيذ Grid. أقصى تراجع محسوب من أسعار الإغلاق فقط، وقد يختلف عن التراجع داخل الشمعة.")


def coin_intelligence(r: dict) -> None:
    st.subheader("Coin Intelligence")
    symbol = r["symbol"].split("-")[0]
    market = get_coin_intelligence(symbol, r.get("market", {}))
    cols = st.columns(4)
    rank, cap, vol, change = (market.get(k) for k in ("market_cap_rank", "market_cap", "total_volume", "price_change_percentage_24h"))
    cols[0].metric("الترتيب العالمي", f"#{int(rank)}" if valid_number(rank) else "غير متاح")
    cols[1].metric("Market Cap", f"${cap:,.0f}" if valid_number(cap) else "غير متاح")
    cols[2].metric("حجم التداول العالمي", f"${vol:,.0f}" if valid_number(vol) else "غير متاح")
    cols[3].metric("تغير 24 ساعة", f"{change:.2f}%" if valid_number(change) else "غير متاح")
    status = market.get("coin_data_status", "UNAVAILABLE")
    if status == "OK":
        st.success(f'{market.get("name")} | CoinGecko ID: {market.get("coingecko_id")}')
    else:
        st.warning(market.get("coin_data_message", f"حالة البيانات: {status}"))
    st.json({"CoinGecko ID": market.get("coingecko_id"), "CoinGecko Status": status,
             "Coinbase Pair": r["symbol"], "Current Price USD": r["price"],
             "Support": r["support"], "Resistance": r["resistance"]})
    for tf in TIMEFRAME_ORDER:
        snap = r["timeframes"].get(tf)
        if snap is None:
            continue
        with st.expander(f"شموع {tf}"):
            st.dataframe(snap["dataframe"].tail(150), use_container_width=True, hide_index=True)
            st.download_button(f"تحميل {tf} CSV", snap["dataframe"].to_csv(index=False).encode("utf-8-sig"),
                               f'{r["symbol"]}_{tf}.csv', "text/csv", key=f"dl_{tf}_{r['symbol']}")


def run_analysis_ui(pair: str, market: dict, params: dict) -> dict:
    with st.spinner(f"تحميل البيانات وتحليل {pair}..."):
        return analyze(pair, market, **params)


def main() -> None:
    st.set_page_config(page_title=f"Spot Grid Research PRO {APP_VERSION}", page_icon="📊", layout="wide")
    st.title(f"Spot Grid Research PRO {APP_VERSION}")
    st.caption("محرك بحثي ومحاكاة تاريخية فقط — لا ينفذ صفقات حقيقية ولا يضمن الأرباح.")
    with st.sidebar:
        st.header("إعدادات المحرك")
        capital = st.number_input("رأس المال الإجمالي USD", min_value=50.0, value=1000.0, step=50.0)
        cash_pct = st.slider("النقد % — والباقي مخزون أصل افتراضي", 10, 90, 50)
        fee = st.number_input("رسوم كل جانب (0.006 = 0.6%)", 0.0, 0.03, 0.006, 0.0005, format="%.4f")
        slippage = st.number_input("الانزلاق لكل جانب", 0.0, 0.03, 0.001, 0.0005, format="%.4f")
        top_n = st.slider("عدد العملات العالمية", 20, 100, 100, 10)
        scan_limit = st.slider("عدد أزواج Coinbase للفحص", 5, 100, 20, 5)
        min_volume = st.number_input("أقل حجم Coinbase التقديري USD", 10000.0, 10000000.0, 250000.0, 25000.0)
        max_spread = st.number_input("أقصى سبريد %", 0.01, 5.0, 0.50, 0.05)
        min_depth = st.number_input("أقل عمق دفتر أوامر داخل 0.5% USD", 1000.0, 1000000.0, 10000.0, 1000.0)
    params = {"capital": capital, "fee": fee, "slippage": slippage, "cash_pct": cash_pct,
              "min_volume": min_volume, "max_spread": max_spread, "min_depth": min_depth}
    st.info("15m للتوقيت، 1h للزخم، 4h مشتق من 1h، 1d للاتجاه اليومي، و1w/1M للتأكيد طويل الأجل من أيام مكتملة. نقص 15m أو عدم نظافة بياناته يمنع الشراء الجديد.")
    tabs = st.tabs(["المسح العالمي", "تحليل زوج يدوي", "Coin Intelligence"])
    with tabs[0]:
        if st.button("ابدأ فحص العملات", type="primary", use_container_width=True):
            try:
                with st.spinner("تحميل العملات العالمية وأزواج Coinbase..."):
                    coins, products = get_global_top_coins(top_n), get_coinbase_products()
                    matched = match_global_coins(coins, products)
                if matched.empty:
                    st.error("لا توجد أزواج مطابقة بين CoinGecko وCoinbase USD.")
                else:
                    matched = matched.head(min(scan_limit, len(matched))).copy()
                    st.info(f"الأزواج المطابقة: {len(match_global_coins(coins, products))} | المختارة: {len(matched)}")
                    results, progress, status = [], st.progress(0), st.empty()
                    for i, (_, row) in enumerate(matched.iterrows(), start=1):
                        pair = str(row.product_id).strip().upper()
                        status.write(f"تحليل {pair} — {i}/{len(matched)}")
                        try:
                            results.append(analyze(pair, row.to_dict(), **params))
                        except Exception as exc:
                            results.append({"symbol": pair, "mode": "ERROR", "score": 0,
                                            "warnings": [str(exc)], "market": row.to_dict(),
                                            "timeframe_errors": getattr(exc, "timeframe_errors", {}),
                                            "available_timeframes": getattr(exc, "available_timeframes", [])})
                        progress.progress(int(i / len(matched) * 100))
                    status.empty()
                    progress.empty()
                    st.session_state["scan_results"] = results
                    st.session_state["scan_table"] = make_scan_table(results)
                    ok = sum(x.get("mode") != "ERROR" for x in results)
                    st.success(f"انتهى الفحص: {ok} ناجح | {len(results)-ok} فشل")
            except Exception as exc:
                st.error(f"فشل المسح: {exc}")
        if "scan_table" in st.session_state:
            st.subheader("ترتيب العملات")
            st.dataframe(st.session_state["scan_table"], use_container_width=True, hide_index=True)
            st.download_button("تحميل نتائج الفحص CSV", st.session_state["scan_table"].to_csv(index=False).encode("utf-8-sig"),
                               "spot_grid_scan.csv", "text/csv")
            candidates = [x for x in st.session_state["scan_results"] if x.get("mode") in ("HIGH", "MEDIUM")]
            if candidates:
                best = max(candidates, key=lambda x: x.get("score", 0))
                st.success(f'أفضل مرشح بحثي فقط: {best["symbol"]} | {best["mode"]} | Score {best["score"]}/100')
                if st.button("اختيار أفضل مرشح"):
                    st.session_state["selected_coin"] = best
            else:
                st.warning("لا توجد نتائج HIGH أو MEDIUM اجتازت بوابات الفحص.")
    with tabs[1]:
        pair = st.text_input("زوج Coinbase USD", "BTC-USD").strip().upper()
        if st.button("حلّل الزوج", use_container_width=True):
            try:
                available = set(get_coinbase_products().id.tolist())
                if pair not in available:
                    st.error("الزوج غير متاح على Coinbase USD.")
                else:
                    market = empty_coin_market(pair.split("-")[0])
                    result = run_analysis_ui(pair, market, params)
                    st.session_state["manual_result"] = result
                    st.session_state["selected_coin"] = result
                    st.session_state["manual_params"] = params.copy()
            except Exception as exc:
                st.error(str(exc))
        if "manual_result" in st.session_state:
            if st.session_state.get("manual_params") != params:
                st.warning("الإعدادات الحالية مختلفة عن إعدادات آخر تحليل. أعد التحليل لتحديث النتائج.")
            saved_params = st.session_state.get("manual_params", params)
            show_result(st.session_state["manual_result"], saved_params["fee"], saved_params["slippage"])
    with tabs[2]:
        selected = st.session_state.get("selected_coin")
        if selected:
            show_result(selected, fee, slippage)
            st.divider()
            coin_intelligence(selected)
        else:
            st.info("اعمل فحص للعملات أو حلّل زوج يدويًا لعرض بيانات العملة هنا.")


if __name__ == "__main__":
    main()
