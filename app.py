from __future__ import annotations
import time
from datetime import datetime, timezone
from typing import Any
import numpy as np
import pandas as pd
import requests
import streamlit as st

API = "https://api.exchange.coinbase.com"
TIMEOUT = 15
STABLES = {"USDC", "USDT", "DAI", "USDP", "PYUSD", "EURC", "GUSD"}
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SpotGridResearch/1.0", "Accept": "application/json"})

class MarketDataError(RuntimeError):
    pass

def api_get(path: str, params: dict | None = None) -> Any:
    try:
        response = SESSION.get(API + path, params=params, timeout=TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise MarketDataError(f"Coinbase request failed: {exc}") from exc
    except ValueError as exc:
        raise MarketDataError("Coinbase returned invalid JSON") from exc

@st.cache_data(ttl=300, show_spinner=False)
def get_products() -> pd.DataFrame:
    data = api_get("/products")
    df = pd.DataFrame(data)
    if df.empty:
        return df
    required = {"id", "base_currency", "quote_currency", "status"}
    if not required.issubset(df.columns):
        raise MarketDataError("Unexpected Coinbase products schema")
    df = df[(df.quote_currency == "USD") & (df.status == "online") & (~df.base_currency.isin(STABLES))]
    return df.sort_values("id").reset_index(drop=True)

def fetch_candles(product_id: str, granularity: int = 3600, days: int = 180) -> pd.DataFrame:
    if granularity not in (60, 300, 900, 3600, 21600, 86400):
        raise ValueError("Unsupported candle granularity")
    now = int(time.time())
    count = min(max(int(days * 86400 / granularity), 100), 5000)
    start, end_limit = now - count * granularity, now
    frames = []
    cursor = start
    while cursor < end_limit:
        end = min(cursor + 299 * granularity, end_limit)
        payload = api_get(f"/products/{product_id}/candles", {
            "granularity": granularity,
            "start": datetime.fromtimestamp(cursor, timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        })
        if payload:
            part = pd.DataFrame(payload, columns=["epoch", "low", "high", "open", "close", "volume"])
            frames.append(part)
        cursor = end
        time.sleep(0.05)
    if not frames:
        raise MarketDataError(f"No candles returned for {product_id}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates("epoch").sort_values("epoch")
    for col in ("low", "high", "open", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["time"] = pd.to_datetime(pd.to_numeric(df.pop("epoch"), errors="coerce"), unit="s", utc=True)
    df = df.dropna(subset=["time", "low", "high", "open", "close", "volume"])
    # Remove the currently forming candle.
    if not df.empty:
        last_open = df.time.iloc[-1]
        if last_open + pd.Timedelta(seconds=granularity) > pd.Timestamp.now(tz="UTC"):
            df = df.iloc[:-1]
    if len(df) < 80:
        raise MarketDataError(f"Only {len(df)} completed candles; at least 80 required")
    return df.reset_index(drop=True)

def wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    c = x.close
    delta = c.diff()
    avg_gain, avg_loss = wilder(delta.clip(lower=0), 14), wilder(-delta.clip(upper=0), 14)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    for span in (20, 50, 200):
        x[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
    x["macd"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([(x.high - x.low), (x.high - prev).abs(), (x.low - prev).abs()], axis=1).max(axis=1)
    x["atr"] = wilder(tr, 14)
    up, down = x.high.diff(), -x.low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100 * wilder(plus_dm, 14) / x.atr.replace(0, np.nan)
    minus_di = 100 * wilder(minus_dm, 14) / x.atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["adx"] = wilder(dx, 14)
    x["vol_ma20"] = x.volume.rolling(20).mean()
    return x

def swing_levels(df: pd.DataFrame, window: int = 5) -> tuple[float, float]:
    x = df.tail(300).reset_index(drop=True)
    hi, lo = x.high.to_numpy(), x.low.to_numpy()
    peaks, troughs = [], []
    for i in range(window, len(x) - window):
        if hi[i] >= np.max(hi[i-window:i+window+1]): peaks.append(float(hi[i]))
        if lo[i] <= np.min(lo[i-window:i+window+1]): troughs.append(float(lo[i]))
    price = float(x.close.iloc[-1])
    supports = [v for v in troughs if v < price]
    resistances = [v for v in peaks if v > price]
    support = max(supports) if supports else float(x.low.tail(30).min())
    resistance = min(resistances) if resistances else float(x.high.tail(30).max())
    if not support < price: support = min(float(x.low.tail(30).min()), price * .97)
    if not resistance > price: resistance = max(float(x.high.tail(30).max()), price * 1.03)
    return support, resistance

def classify_trend(df: pd.DataFrame) -> tuple[str, int]:
    r = df.iloc[-1]
    score = (25 if r.close > r.ema200 else 0) + (15 if r.ema50 > r.ema200 else 0) \
        + (15 if r.ema20 > r.ema50 else 0) + (15 if r.macd > r.macd_signal else 0) \
        + (15 if 45 <= r.rsi <= 68 else 5 if r.rsi > 68 else 0) + (15 if r.adx >= 20 else 5)
    return ("صاعد" if score >= 70 else "عرضي/مختلط" if score >= 45 else "هابط", int(score))

def calculate_grid(price: float, lower: float, upper: float, grids: int, capital: float,
                   fee: float, slippage: float) -> dict:
    if not (0 < lower < price < upper): raise ValueError("لازم Lower < السعر الحالي < Upper")
    if grids < 2: raise ValueError("عدد الفواصل لازم يكون 2 على الأقل")
    if capital <= 0 or not (0 <= fee < .1) or not (0 <= slippage < .1):
        raise ValueError("راجع رأس المال أو الرسوم أو الانزلاق")
    levels = np.geomspace(lower, upper, grids + 1)
    spacing = levels[1] / levels[0] - 1
    net = ((1 + spacing) * (1 - fee) * (1 - slippage) / ((1 + fee) * (1 + slippage)) - 1) * 100
    buy_budget = capital * .5
    return {"levels": [float(v) for v in levels], "spacing_pct": spacing * 100,
            "order_usd": buy_budget / grids, "buy_budget_usd": buy_budget,
            "reserve_usd": capital - buy_budget, "net_grid_pct_est": net}

def analyze(product_id: str, days: int, capital: float, fee: float, slippage: float, grids: int) -> dict:
    df = add_indicators(fetch_candles(product_id, 3600, days))
    r = df.iloc[-1]
    price = float(r.close)
    support, resistance = swing_levels(df)
    trend, score = classify_trend(df)
    atr_pct = float(r.atr / price * 100)
    # The 24h USD volume is an estimate from the latest 24 hourly candles.
    vol_usd = float((df.volume * df.close).tail(24).sum())
    lower = min(support, price * (1 - max(.04, 2.5 * atr_pct / 100)))
    upper = max(resistance, price * (1 + max(.04, 2.5 * atr_pct / 100)))
    grid = calculate_grid(price, lower, upper, grids, capital, fee, slippage)
    warnings = []
    if vol_usd < 250_000: warnings.append("سيولة/حجم 24 ساعة تقديري منخفض"); score -= 20
    if atr_pct > 8: warnings.append("تذبذب مرتفع"); score -= 15
    if r.rsi > 75: warnings.append("تشبع شرائي"); score -= 10
    if trend == "هابط": warnings.append("الاتجاه العام هابط"); score -= 20
    if grid["net_grid_pct_est"] <= 0: warnings.append("المسافة لا تغطي الرسوم والانزلاق"); score -= 30
    score = max(0, min(100, score))
    mode = "HIGH" if score >= 80 else "MEDIUM" if score >= 65 else "LOW" if score >= 50 else "WEAK"
    if score < 40 or vol_usd < 50_000 or grid["net_grid_pct_est"] <= 0: mode = "NO_TRADE"
    return {"symbol": product_id, "price": price, "trend": trend, "score": score, "mode": mode,
            "support": support, "resistance": resistance, "atr_pct": atr_pct, "rsi": float(r.rsi),
            "adx": float(r.adx), "volume_24h_usd_est": vol_usd, "lower": lower, "upper": upper,
            "grid": grid, "warnings": warnings, "candles": len(df),
            "last_candle_utc": df.time.iloc[-1].isoformat()}

def show_result(r: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("MODE", r["mode"]); cols[1].metric("Score", f'{r["score"]}/100')
    cols[2].metric("الاتجاه", r["trend"]); cols[3].metric("السعر", f'{r["price"]:.8g} USD')
    st.write(f'الدعم: **{r["support"]:.8g}** | المقاومة: **{r["resistance"]:.8g}**')
    st.write(f'Grid Lower: **{r["lower"]:.8g}** | Grid Upper: **{r["upper"]:.8g}**')
    st.write(f'RSI: {r["rsi"]:.1f} | ADX: {r["adx"]:.1f} | ATR: {r["atr_pct"]:.2f}%')
    g = r["grid"]
    st.write(f'عدد الفواصل: {len(g["levels"])-1} | المسافة: {g["spacing_pct"]:.3f}%')
    st.write(f'حجم أمر الشراء التقديري: {g["order_usd"]:.2f} USD | احتياطي نقدي: {g["reserve_usd"]:.2f} USD')
    st.write(f'صافي دورة الشبكة التقديري بعد الرسوم والانزلاق: {g["net_grid_pct_est"]:.3f}%')
    st.dataframe(pd.DataFrame({"Grid level USD": g["levels"]}), use_container_width=True, hide_index=True)
    if r["warnings"]: st.warning(" | ".join(r["warnings"]))
    with st.expander("تفاصيل البيانات"): st.json({k:v for k,v in r.items() if k != "grid"})

def main() -> None:
    st.set_page_config(page_title="Spot Grid Research PRO", layout="wide")
    st.title("Spot Grid Research PRO")
    st.caption("تحليل وإعداد شبكات Spot من بيانات عامة؛ لا ينفذ صفقات ولا يحتاج مفاتيح تداول.")
    with st.sidebar:
        days = st.selectbox("الفترة التاريخية بالأيام", [30, 60, 90, 180, 365], index=3)
        capital = st.number_input("رأس المال USD", min_value=50., value=1000., step=50.)
        fee = st.number_input("رسوم كل جانب (مثال 0.006 = 0.6%)", 0., .03, .006, .0005, format="%.4f")
        slip = st.number_input("انزلاق كل جانب", 0., .03, .001, .0005, format="%.4f")
        grids = st.slider("عدد فواصل الشبكة", 2, 30, 10)
        limit = st.slider("عدد الأزواج للفحص", 5, 60, 20)
    st.warning("تقدير حجم التداول مبني على آخر 24 شمعة ساعة، وليس حجم التداول الرسمي المعلن. يلزم اختبار تاريخي وتجريبي قبل أي تشغيل حقيقي.")
    left, right = st.columns(2)
    with left:
        symbol = st.text_input("زوج محدد", "BTC-USD").strip().upper()
        if st.button("حلّل الزوج", use_container_width=True):
            try:
                with st.spinner("جاري التحليل..."): show_result(analyze(symbol, days, capital, fee, slip, grids))
            except Exception as exc: st.error(str(exc))
    with right:
        if st.button("فحص أزواج USD", type="primary", use_container_width=True):
            try:
                products = get_products()
                # Avoid claiming this is a full-market ranking: this is a bounded Coinbase sample.
                symbols = products.id.head(limit).tolist()
                results, bar, status = [], st.progress(0), st.empty()
                for i, pair in enumerate(symbols, 1):
                    status.write(f"فحص {pair} ({i}/{len(symbols)})")
                    try: results.append(analyze(pair, days, capital, fee, slip, grids))
                    except Exception as exc: results.append({"symbol":pair,"score":0,"mode":"ERROR","error":str(exc)})
                    bar.progress(i / max(1, len(symbols)))
                status.empty()
                rows = [{"Pair":x["symbol"],"Score":x.get("score",0),"Mode":x.get("mode"),"Trend":x.get("trend"),
                         "Price USD":x.get("price"),"Est. 24h volume USD":x.get("volume_24h_usd_est"),
                         "RSI":x.get("rsi"),"ATR %":x.get("atr_pct"),"Grid lower":x.get("lower"),
                         "Grid upper":x.get("upper"),"Net grid % est.":x.get("grid",{}).get("net_grid_pct_est"),
                         "Notes":"; ".join(x.get("warnings",[])) or x.get("error","")} for x in results]
                out = pd.DataFrame(rows).sort_values("Score", ascending=False)
                st.session_state["scan"] = out
            except Exception as exc: st.error(str(exc))
    if "scan" in st.session_state:
        st.subheader("نتائج الفحص")
        st.dataframe(st.session_state.scan, use_container_width=True, hide_index=True)
        st.download_button("تحميل CSV", st.session_state.scan.to_csv(index=False).encode("utf-8-sig"), "spot_grid_scan.csv", "text/csv")

if __name__ == "__main__":
    main()
