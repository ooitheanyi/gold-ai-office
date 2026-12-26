"""Cloud Autonomous Multimodal AI Vision Analyst for XAU/USD.

Runs 24/7 on GitHub Actions via Twelve Data + Gemini Vision.
- Quiet Mode Telegram: ONLY notifies when Gatekeeper APPROVES a clear BUY or SELL setup.
- Always updates docs/data/office_state.json & docs/charts/latest.png for the 3D Virtual Office.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cloud_vision")

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
STATE_PATH = DOCS_DIR / "data" / "office_state.json"
CHART_LATEST_PATH = DOCS_DIR / "charts" / "latest.png"

MYT = timezone(timedelta(hours=8))
SYMBOL = os.getenv("SYMBOL", "XAU/USD").strip() or "XAU/USD"
TD_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_MAIN = os.getenv("GEMINI_MODEL_MAIN", "gemini-3-flash-preview").strip() or "gemini-3-flash-preview"
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

MIN_RR = float(os.getenv("MIN_RR", "1.5") or "1.5")
MIN_CONFIDENCE = int(float(os.getenv("MIN_CONFIDENCE", "7") or "7"))
COOLDOWN_HOURS = float(os.getenv("COOLDOWN_HOURS", "4.0") or "4.0")
NEWS_MUTE_MINUTES = int(float(os.getenv("NEWS_MUTE_MINUTES", "30") or "30"))
TTL_HOURS = float(os.getenv("TTL_HOURS", "8.0") or "8.0")
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "0") or "0")
RISK_PERCENT = float(os.getenv("RISK_PERCENT", "1.0") or "1.0")

FORCE_RUN = os.getenv("FORCE_RUN", "false").lower() in ("1", "true", "yes")
FORCE_NOTIFY = os.getenv("FORCE_NOTIFY", "false").lower() in ("1", "true", "yes")

FALLBACK_MODELS = ("gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-flash-lite")


def fmt_myt(ts: float) -> str:
    return datetime.fromtimestamp(ts, MYT).strftime("%Y-%m-%d %H:%M")


def load_existing_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"history": [], "cooldowns": {}, "meeting_count": 0}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_td_bars(interval: str, outputsize: int) -> list[dict]:
    if not TD_API_KEY:
        raise RuntimeError("缺少 TWELVEDATA_API_KEY，请在 GitHub Secrets 中配置")
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "order": "ASC",
    }
    headers = {"Authorization": f"apikey {TD_API_KEY}"}
    for attempt in range(1, 3):
        resp = requests.get(url, params=params, headers=headers, timeout=25)
        data = resp.json()
        if data.get("status") == "ok" and isinstance(data.get("values"), list):
            out = []
            for v in data["values"]:
                dt_str = str(v["datetime"]).strip()
                fmt = "%Y-%m-%d %H:%M:%S" if len(dt_str) > 10 else "%Y-%m-%d"
                dt = datetime.strptime(dt_str, fmt).replace(tzinfo=timezone.utc)
                out.append({
                    "time": int(dt.timestamp()),
                    "open": float(v["open"]),
                    "high": float(v["high"]),
                    "low": float(v["low"]),
                    "close": float(v["close"]),
                })
            return out
        msg = str(data.get("message") or data)[:200]
        log.warning("Twelve Data (%s) 第 %d 次获取异常：%s", interval, attempt, msg)
        time.sleep(8)
    raise RuntimeError(f"Twelve Data 拉取 {SYMBOL} {interval} 失败")


def is_market_open_approx(now_ts: float) -> bool:
    dt = datetime.fromtimestamp(now_ts, MYT)
    wd, hr = dt.weekday(), dt.hour
    if wd == 5 and hr >= 5:
        return False
    if wd == 6:
        return False
    if wd == 0 and hr < 6:
        return False
    return True


def _ema_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period or period <= 0:
        return out
    alpha = 2.0 / (period + 1.0)
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        cur = values[i] * alpha + prev * (1.0 - alpha)
        out[i] = cur
        prev = cur
    return out


def _rsi_wilder(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag, al = sum(gains) / period, sum(losses) / period
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0.0)) / period
        al = (al * (period - 1) + max(-d, 0.0)) / period
    return 100.0 if al == 0 else round(100.0 - 100.0 / (1.0 + ag / al), 2)


def _rsi_series(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < period + 1:
        return out
    gains, losses = [], []
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag, al = sum(gains) / period, sum(losses) / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0.0)) / period
        al = (al * (period - 1) + max(-d, 0.0)) / period
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def _macd(closes: list[float], fast: int = 12, slow: int = 26, sig: int = 9) -> dict | None:
    if len(closes) < slow + sig:
        return None
    ef, es = _ema_series(closes, fast), _ema_series(closes, slow)
    mv = [f - s for f, s in zip(ef, es) if f is not None and s is not None]
    if len(mv) < sig:
        return None
    sl = _ema_series(mv, sig)
    if sl[-1] is None:
        return None
    m, sg = mv[-1], sl[-1]
    return {"macd": round(m, 3), "signal": round(sg, 3), "hist": round(m - sg, 3), "state": "金叉/多头" if m > sg else "死叉/空头"}


def _bollinger(closes: list[float], period: int = 20, mult: float = 2.0) -> dict | None:
    if len(closes) < period:
        return None
    win = closes[-period:]
    mid = sum(win) / period
    sd = math.sqrt(sum((x - mid) ** 2 for x in win) / period)
    up, lo = mid + mult * sd, mid - mult * sd
    pos = ((closes[-1] - lo) / (up - lo) * 100.0) if up > lo else 50.0
    return {"upper": round(up, 2), "mid": round(mid, 2), "lower": round(lo, 2), "pos_pct": round(pos, 1)}


def _atr_wilder(bars: list[dict], period: int = 14) -> float | None:
    if len(bars) < period + 1:
        return None
    trs = [
        max(bars[i]["high"] - bars[i]["low"], abs(bars[i]["high"] - bars[i - 1]["close"]), abs(bars[i]["low"] - bars[i - 1]["close"]))
        for i in range(1, len(bars))
    ]
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return round(atr, 2)


def _detect_patterns(bars: list[dict]) -> list[str]:
    if len(bars) < 3:
        return []
    out: list[str] = []
    c1, c2 = bars[-1], bars[-2]
    b1 = abs(c1["close"] - c1["open"])
    r1 = max(c1["high"] - c1["low"], 1e-6)
    uw = c1["high"] - max(c1["open"], c1["close"])
    lw = min(c1["open"], c1["close"]) - c1["low"]
    if b1 / r1 <= 0.12:
        out.append("十字星 Doji")
    if lw >= max(b1 * 2.0, r1 * 0.55) and uw <= r1 * 0.25:
        out.append("长下影看涨针形K")
    if uw >= max(b1 * 2.0, r1 * 0.55) and lw <= r1 * 0.25:
        out.append("长上影看跌针形K")
    if c2["close"] < c2["open"] and c1["close"] > c1["open"] and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        out.append("看涨吞没")
    elif c2["close"] > c2["open"] and c1["close"] < c1["open"] and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        out.append("看跌吞没")
    if c1["high"] <= c2["high"] and c1["low"] >= c2["low"]:
        out.append("内包孕线蓄势")
    return out


def _find_sr_levels(bars: list[dict], price: float, atr: float | None, lookback: int = 120) -> dict:
    sub = bars[-lookback:] if len(bars) > lookback else bars
    if len(sub) < 10:
        return {"supports": [], "resistances": []}
    highs, lows = [], []
    w = 3
    for i in range(w, len(sub) - w):
        h, l = sub[i]["high"], sub[i]["low"]
        if all(h >= sub[j]["high"] for j in range(i - w, i + w + 1) if j != i):
            highs.append(h)
        if all(l <= sub[j]["low"] for j in range(i - w, i + w + 1) if j != i):
            lows.append(l)
    tol = max((atr or 0.0) * 0.25, price * 0.0012)

    def _cluster(vals: list[float]) -> list[float]:
        res: list[float] = []
        for v in sorted(vals):
            if not res or abs(v - res[-1]) > tol:
                res.append(v)
            else:
                res[-1] = (res[-1] + v) / 2.0
        return [round(x, 2) for x in res]

    lvls = _cluster(_cluster(lows) + _cluster(highs))
    sups = [x for x in lvls if x < price - tol * 0.2][-3:]
    ress = [x for x in lvls if x > price + tol * 0.2][:3]
    sups.reverse()
    return {"supports": sups, "resistances": ress}


def compute_tf_metrics(tf: str, bars: list[dict], ref_price: float) -> dict:
    closes = [b["close"] for b in bars]
    last = closes[-1]
    e50 = _ema_series(closes, 50)[-1]
    e200 = _ema_series(closes, 200)[-1]
    ema50 = round(e50, 2) if e50 is not None else None
    ema200 = round(e200, 2) if e200 is not None else None
    if ema50 is not None and ema200 is not None:
        if last > ema50 > ema200:
            trend, bias = "强多头", 2
        elif last < ema50 < ema200:
            trend, bias = "强空头", -2
        elif ema50 > ema200:
            trend, bias = "偏多震荡/回调", 1
        elif ema50 < ema200:
            trend, bias = "偏空震荡/反弹", -1
        else:
            trend, bias = "中性横盘", 0
    elif ema50 is not None:
        trend, bias = ("EMA50上方偏多", 1) if last >= ema50 else ("EMA50下方偏空", -1)
    else:
        trend, bias = "样本不足", 0

    atr = _atr_wilder(bars, 14)
    return {
        "tf": tf,
        "last_bar_myt": fmt_myt(bars[-1]["time"]),
        "close": round(last, 2),
        "ema50": ema50,
        "ema200": ema200,
        "trend": trend,
        "bias_score": bias,
        "rsi14": _rsi_wilder(closes, 14),
        "macd": _macd(closes),
        "bb": _bollinger(closes, 20, 2.0),
        "atr14": atr,
        "sr": _find_sr_levels(bars, ref_price, atr),
        "patterns": _detect_patterns(bars),
    }


def compute_confluence(tf_metrics: dict[str, dict]) -> dict:
    weights = {"D1": 3, "H4": 2, "H1": 1}
    score, max_score = 0, 0
    for tf, w in weights.items():
        m = tf_metrics.get(tf) or {}
        score += int(m.get("bias_score", 0)) * w
        max_score += 2 * w
    if score >= 6:
        label = "多周期强共振看多"
    elif score >= 2:
        label = "多周期偏多"
    elif score <= -6:
        label = "多周期强共振看空"
    elif score <= -2:
        label = "多周期偏空"
    else:
        label = "多空分歧/震荡观望"
    return {"score": score, "max_score": max_score, "label": label}


def fetch_macro_context(now_ts: float) -> tuple[dict, dict]:
    headlines: list[str] = []
    rss_urls = [
        "https://news.google.com/rss/search?q=gold+price+XAUUSD+OR+Federal+Reserve&hl=en-US&gl=US&ceid=US:en",
        "https://www.fxstreet.com/rss/news",
    ]
    for u in rss_urls:
        try:
            r = requests.get(u, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:6]:
                    title = (item.findtext("title") or "").strip()
                    if title and title not in headlines:
                        headlines.append(title)
            if len(headlines) >= 6:
                break
        except Exception:
            continue

    news_ctx = {"available": bool(headlines), "headlines": headlines[:6]}
    upcoming: list[dict] = []
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            items = r.json()
            if isinstance(items, list):
                for ev in items:
                    if str(ev.get("country", "")).upper() != "USD":
                        continue
                    if str(ev.get("impact", "")).lower() not in ("high", "red"):
                        continue
                    d_str = str(ev.get("date") or "")
                    try:
                        dt = datetime.fromisoformat(d_str.replace("Z", "+00:00"))
                        ev_ts = dt.timestamp()
                        if -3600 <= (ev_ts - now_ts) <= 72 * 3600:
                            upcoming.append({
                                "title": str(ev.get("title") or "USD High Impact"),
                                "ts": ev_ts,
                                "myt": fmt_myt(ev_ts),
                                "forecast": ev.get("forecast") or "",
                                "previous": ev.get("previous") or "",
                            })
                    except Exception:
                        continue
                upcoming.sort(key=lambda x: x["ts"])
    except Exception as e:
        log.warning("财经日历拉取失败：%s", e)

    return news_ctx, {"available": bool(upcoming), "upcoming_high_usd": upcoming[:6]}


def _plot_candles(ax, bars: list[dict], title: str, price: float, sr: dict, setup: dict | None = None):
    closes = [b["close"] for b in bars]
    up_c, dn_c = "#10b981", "#ef4444"
    for i, b in enumerate(bars):
        o, h, l, c = b["open"], b["high"], b["low"], b["close"]
        col = up_c if c >= o else dn_c
        ax.plot([i, i], [l, h], color=col, linewidth=0.9, zorder=2)
        blo, bhi = min(o, c), max(o, c)
        bh = max(bhi - blo, (h - l) * 0.04 if h > l else 0.05)
        ax.bar(i, bh, bottom=blo, width=0.62, color=col, edgecolor=col, linewidth=0.4, zorder=3)

    for period, col, lbl in ((50, "#38bdf8", "EMA50"), (200, "#f59e0b", "EMA200")):
        es = _ema_series(closes, period)
        xs = [i for i, v in enumerate(es) if v is not None]
        ys = [v for v in es if v is not None]
        if xs:
            ax.plot(xs, ys, color=col, linewidth=1.3, label=lbl, zorder=4)

    for lvl in (sr.get("supports") or [])[:2]:
        ax.axhline(lvl, color="#22c55e", linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
        ax.text(len(bars) - 1, lvl, f" S {lvl:.1f}", color="#86efac", fontsize=7.3, va="center", ha="left")
    for lvl in (sr.get("resistances") or [])[:2]:
        ax.axhline(lvl, color="#f87171", linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
        ax.text(len(bars) - 1, lvl, f" R {lvl:.1f}", color="#fca5a5", fontsize=7.3, va="center", ha="left")

    if setup:
        ax.axhspan(setup["entry_low"], setup["entry_high"], color="#38bdf8", alpha=0.18, zorder=1)
        ax.axhline(setup["sl"], color="#ef4444", linestyle="-.", linewidth=1.2, zorder=5)
        ax.text(len(bars) - 1, setup["sl"], f" SL {setup['sl']:.1f}", color="#fecaca", fontsize=7.5, va="center", ha="left",
                bbox=dict(facecolor="#7f1d1d", edgecolor="none", pad=1.0, alpha=0.9))
        ax.axhline(setup["tp1"], color="#10b981", linestyle="-.", linewidth=1.2, zorder=5)
        ax.text(len(bars) - 1, setup["tp1"], f" TP1 {setup['tp1']:.1f}", color="#bbf7d0", fontsize=7.5, va="center", ha="left",
                bbox=dict(facecolor="#14532d", edgecolor="none", pad=1.0, alpha=0.9))
        ax.axhline(setup["tp2"], color="#22c55e", linestyle=":", linewidth=1.1, zorder=5)
        ax.text(len(bars) - 1, setup["tp2"], f" TP2 {setup['tp2']:.1f}", color="#dcfce7", fontsize=7.5, va="center", ha="left",
                bbox=dict(facecolor="#166534", edgecolor="none", pad=1.0, alpha=0.85))

    ax.axhline(price, color="#f8fafc", linestyle=":", linewidth=1.0, alpha=0.9, zorder=6)
    ax.text(len(bars) - 1, price, f" Now {price:.2f}", color="#f8fafc", fontsize=7.6, va="bottom", ha="left",
            bbox=dict(facecolor="#1e293b", edgecolor="#64748b", pad=1.2, alpha=0.9))

    ax.set_facecolor("#0f172a")
    ax.grid(color="#1e293b", linewidth=0.6, alpha=0.8)
    ax.set_title(title, color="#f1f5f9", fontsize=10.5, loc="left", pad=6)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.set_xlim(-1, len(bars) + 14)
    step = max(1, len(bars) // 7)
    ticks = list(range(0, len(bars), step))
    labels = [datetime.fromtimestamp(bars[i]["time"], MYT).strftime("%m-%d %H:%M") for i in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.2, color="#94a3b8")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#334155")
    ax.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")


def render_chart(
    bars_h4: list[dict],
    bars_h1: list[dict],
    h4_m: dict,
    h1_m: dict,
    price: float,
    now_ts: float,
    out_path: Path,
    setup: dict | None = None,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vh4, vh1 = bars_h4[-100:], bars_h1[-120:]

    fig = plt.figure(figsize=(11.5, 7.6), facecolor="#0b1220")
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 2.5, 1.05], hspace=0.28)
    ax_h4, ax_h1, ax_rsi = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    _plot_candles(ax_h4, vh4, f"{SYMBOL} H4 | EMA50={h4_m['ema50']} / EMA200={h4_m['ema200']} | ATR14={h4_m['atr14']}", price, h4_m["sr"])
    _plot_candles(ax_h1, vh1, f"{SYMBOL} H1 | EMA50={h1_m['ema50']} / EMA200={h1_m['ema200']} | RSI14={h1_m['rsi14']}", price, h1_m["sr"], setup=setup)

    rsi_v = _rsi_series([b["close"] for b in bars_h1], 14)[-len(vh1):]
    rx = [i for i, v in enumerate(rsi_v) if v is not None]
    ry = [v for v in rsi_v if v is not None]
    ax_rsi.set_facecolor("#0f172a")
    ax_rsi.grid(color="#1e293b", linewidth=0.6, alpha=0.8)
    if rx:
        ax_rsi.plot(rx, ry, color="#a78bfa", linewidth=1.25)
    ax_rsi.axhline(70, color="#ef4444", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_rsi.axhline(30, color="#10b981", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_rsi.axhline(50, color="#64748b", linestyle=":", linewidth=0.7, alpha=0.6)
    ax_rsi.set_ylim(10, 90)
    ax_rsi.set_xlim(-1, len(vh1) + 14)
    ax_rsi.set_title(f"H1 RSI(14) = {h1_m['rsi14']}  |  MACD Hist = {(h1_m.get('macd') or {}).get('hist')}", color="#e2e8f0", fontsize=9.5, loc="left", pad=4)
    ax_rsi.tick_params(colors="#cbd5e1", labelsize=7.5)
    for sp in ("top", "right"):
        ax_rsi.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_rsi.spines[sp].set_color("#334155")

    tag = f"  [{setup['direction']} SETUP]" if setup else ""
    fig.suptitle(f"GOLD AI 3D OFFICE  —  {SYMBOL}{tag}  ({fmt_myt(now_ts)} MYT)", color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=115, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _extract_json(raw_text: str) -> dict:
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
    if m:
        txt = m.group(1).strip()
    else:
        s, e = txt.find("{"), txt.rfind("}")
        if s != -1 and e != -1 and e > s:
            txt = txt[s:e + 1]
    return json.loads(txt)


def call_gemini_vision(image_path: Path, prompt_text: str) -> tuple[str, int, str]:
    if not GEMINI_API_KEY:
        raise RuntimeError("缺少 GEMINI_API_KEY，请在 GitHub Secrets 中配置")
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt_text},
                {"inline_data": {"mime_type": "image/png", "data": img_b64}},
            ]
        }],
        "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    candidates: list[str] = []
    for c in [GEMINI_MODEL_MAIN, *FALLBACK_MODELS]:
        if c and c not in candidates:
            candidates.append(c)

    last_err = "未知错误"
    t0 = time.monotonic()
    for m_name in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent"
        for attempt in range(1, 3):
            try:
                log.info("调用 Gemini 视觉模型 %s（第 %d/2 次）...", m_name, attempt)
                resp = requests.post(url, headers=headers, json=payload, timeout=(15, 90))
            except requests.exceptions.RequestException as e:
                last_err = str(e).replace(GEMINI_API_KEY, "***")
                time.sleep(3)
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code} ({m_name})"
                time.sleep(3)
                continue
            if resp.status_code == 404:
                last_err = f"404 ({m_name})"
                break
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:250]}".replace(GEMINI_API_KEY, "***"))
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                break
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            if text:
                return text, int((time.monotonic() - t0) * 1000), m_name
    raise RuntimeError(last_err)


def build_prompt(price: float, tf_metrics: dict, confluence: dict, news_ctx: dict, cal_ctx: dict) -> str:
    ctx = {
        "symbol": SYMBOL,
        "current_price": price,
        "confluence": confluence,
        "timeframes": tf_metrics,
        "news": news_ctx,
        "calendar_72h": cal_ctx,
        "min_rr": MIN_RR,
        "min_confidence": MIN_CONFIDENCE,
    }
    return f"""你是 GOLD AI 投研室的首席交易团队（包含4位成员：首席看图员 Alex、宏观情报员 Maya、策略总监 Victor、风控审核官 Chloe）。
请认真观察这张 {SYMBOL} 的 H4 + H1 + RSI(14) 实盘 K 线截图，结合下方的 D1/H4/H1 指标、宏观新闻与72小时美元高危日历，做出独立、克制、专业的判断。

硬性纪律：
1. 先描述你在图上亲眼看到的价格结构、均线位置、高低点排列、关键影线/突破。
2. 只有结构清晰且最差盈亏比 R:R1 >= {MIN_RR}、置信度 >= {MIN_CONFIDENCE} 时才给 BUY 或 SELL，否则必须给 WAIT。
3. 止损必须放在结构失效位外侧，禁止乱编离现价太远的点位。
4. 全程用自然、简洁的简体中文，只输出合法 JSON：
{{
  "action": "BUY" | "SELL" | "WAIT",
  "order_type": "MARKET_ZONE" | "LIMIT",
  "confidence": 1到10的整数,
  "entry_low": 数字或null,
  "entry_high": 数字或null,
  "chase_price": 数字或null,
  "sl": 数字或null,
  "tp1": 数字或null,
  "tp2": 数字或null,
  "chart_observation": "亲眼看到的 H4/H1 结构与关键形态（2-3句）",
  "why_enter": "为什么建议开单或为什么选择观望（3句以内，说人话）",
  "tech_summary": "D1/H4/H1 浓缩总结（1-2句）",
  "invalidation": "什么走势会让判断失效",
  "risks": ["风险1", "风险2"],
  "office_dialogue": [
    {{"role": "chartist", "text": "Alex(看图员)在会议室对图表形态的1句口语化汇报（25-45字）"}},
    {{"role": "macro", "text": "Maya(宏观情报员)对新闻和美元日历的1句汇报（25-45字）"}},
    {{"role": "strategist", "text": "Victor(策略总监)给出方向/点位或观望建议的1句总结（25-45字）"}},
    {{"role": "risk", "text": "Chloe(风控官)对盈亏比与风控把关的1句定调（25-45字）"}}
  ]
}}

当前实时数据：
{json.dumps(ctx, ensure_ascii=False, indent=2)}
"""


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def evaluate_gatekeeper(parsed: dict, *, now_ts: float, cal_ctx: dict, cooldowns: dict) -> dict:
    action = str(parsed.get("action") or "WAIT").upper().strip()
    if action not in ("BUY", "SELL"):
        return {"decision": "WATCH", "passed": False, "veto_reasons": [], "warnings": [], "rr1": None, "rr2": None, "setup": None}

    veto, warnings = [], []
    elo, ehi = _f(parsed.get("entry_low")), _f(parsed.get("entry_high"))
    chase = _f(parsed.get("chase_price"))
    sl, tp1, tp2 = _f(parsed.get("sl")), _f(parsed.get("tp1")), _f(parsed.get("tp2"))
    conf = int(parsed.get("confidence") or 0)

    if None in (elo, ehi, sl, tp1, tp2):
        veto.append("点位不完整")
        return {"decision": "VETOED", "passed": False, "veto_reasons": veto, "warnings": warnings, "rr1": None, "rr2": None, "setup": None}

    if elo > ehi:
        elo, ehi = ehi, elo
    if chase is None:
        chase = ehi if action == "BUY" else elo

    buy = action == "BUY"
    if buy and not (sl < elo <= ehi < tp1 < tp2):
        veto.append("多单价位顺序非法")
    if (not buy) and not (tp2 < tp1 < elo <= ehi < sl):
        veto.append("空单价位顺序非法")

    d = 1.0 if buy else -1.0
    worst_entry = ehi if buy else elo
    risk_pts = d * (worst_entry - sl)
    rr1 = round(d * (tp1 - worst_entry) / risk_pts, 2) if risk_pts > 0 else None
    rr2 = round(d * (tp2 - worst_entry) / risk_pts, 2) if risk_pts > 0 else None

    if rr1 is None or rr1 < MIN_RR:
        veto.append(f"最差盈亏比 {rr1}R 低于门槛 {MIN_RR}R")
    if conf < MIN_CONFIDENCE:
        veto.append(f"置信度 {conf}/10 低于门槛 {MIN_CONFIDENCE}")

    last_dir_ts = float(cooldowns.get(action, 0) or 0)
    if (now_ts - last_dir_ts) < COOLDOWN_HOURS * 3600:
        veto.append(f"{action} 方向仍在 {COOLDOWN_HOURS:.1f} 小时冷却期内")

    for ev in (cal_ctx.get("upcoming_high_usd") or []):
        ts_val = ev.get("ts")
        if isinstance(ts_val, (int, float)) and abs(ts_val - now_ts) <= NEWS_MUTE_MINUTES * 60:
            veto.append(f"临近美元高危数据：{ev.get('title')}（{ev.get('myt')} MYT）")
            break

    for r in (parsed.get("risks") or [])[:3]:
        if r:
            warnings.append(str(r))

    lot_suggestion = None
    if ACCOUNT_BALANCE > 0 and risk_pts > 0:
        risk_usd = ACCOUNT_BALANCE * (RISK_PERCENT / 100.0)
        lot_suggestion = max(0.01, round(risk_usd / (risk_pts * 100.0), 2))

    passed = len(veto) == 0
    order_type = str(parsed.get("order_type") or "LIMIT").upper()
    if order_type not in ("MARKET_ZONE", "LIMIT"):
        order_type = "LIMIT"

    setup = {
        "direction": action,
        "order_type": order_type,
        "entry_low": round(elo, 2),
        "entry_high": round(ehi, 2),
        "chase_price": round(chase, 2),
        "sl": round(sl, 2),
        "tp1": round(tp1, 2),
        "tp2": round(tp2, 2),
        "rr1": rr1,
        "rr2": rr2,
        "confidence": conf,
        "lot_suggestion": lot_suggestion,
    }
    return {
        "decision": "APPROVED" if passed else "VETOED",
        "passed": passed,
        "veto_reasons": veto,
        "warnings": warnings,
        "rr1": rr1,
        "rr2": rr2,
        "setup": setup,
    }


def send_telegram_photo_and_card(chart_path: Path, caption: str, full_text: str) -> dict:
    if not TG_TOKEN or not TG_CHAT_ID:
        log.warning("未配置 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，跳过 Telegram 推送")
        return {"photo_ok": False, "text_ok": False}

    base = f"https://api.telegram.org/bot{TG_TOKEN}"
    photo_ok, text_ok = False, False
    try:
        with chart_path.open("rb") as f:
            r = requests.post(
                f"{base}/sendPhoto",
                data={"chat_id": TG_CHAT_ID, "caption": caption[:980]},
                files={"photo": (chart_path.name, f, "image/png")},
                timeout=30,
            )
            photo_ok = r.status_code == 200 and r.json().get("ok", False)
    except Exception as e:
        log.error("Telegram 发图失败：%s", e)

    try:
        r2 = requests.post(
            f"{base}/sendMessage",
            data={"chat_id": TG_CHAT_ID, "text": full_text[:3900]},
            timeout=20,
        )
        text_ok = r2.status_code == 200 and r2.json().get("ok", False)
    except Exception as e:
        log.error("Telegram 发文字失败：%s", e)

    return {"photo_ok": photo_ok, "text_ok": text_ok}


def build_trade_messages(price: float, now_ts: float, parsed: dict, gk: dict, confluence: dict, meeting_id: int, model_used: str) -> tuple[str, str]:
    sp = gk.get("setup")
    action = str(parsed.get("action") or "WAIT").upper()
    if gk["decision"] == "APPROVED" and sp:
        emoji = "🟢" if action == "BUY" else "🔴"
        cn_dir = "做多 BUY" if action == "BUY" else "做空 SELL"
        otype = "现价区直接进场" if sp["order_type"] == "MARKET_ZONE" else "限价挂单等待"
        chase_txt = f"高于 {sp['chase_price']:.2f} 不追" if action == "BUY" else f"低于 {sp['chase_price']:.2f} 不追"
        lot_line = f"建议仓位：{sp['lot_suggestion']:.2f} 手（按本金 ${ACCOUNT_BALANCE:.0f} × {RISK_PERCENT:.1f}% 风险）" if sp.get("lot_suggestion") else "建议仓位：按单笔 ≤ 1% 本金风控自定"

        caption = "\n".join([
            f"{emoji} {SYMBOL} 开单建议：{cn_dir}（{otype}）",
            f"现价：{price:.2f}｜置信度：{sp['confidence']}/10｜共振：{confluence['label']}",
            f"🎯 入场区：{sp['entry_low']:.2f} – {sp['entry_high']:.2f}（{chase_txt}）",
            f"🛑 止损 SL：{sp['sl']:.2f}",
            f"✅ 止盈 TP1：{sp['tp1']:.2f}（{sp['rr1']:.2f}R）",
            f"✅ 止盈 TP2：{sp['tp2']:.2f}（{sp['rr2']:.2f}R）",
            lot_line,
            f"⏰ 有效 {TTL_HOURS:.0f}h｜{fmt_myt(now_ts)} MYT｜会议 #{meeting_id}",
        ])
        full_text = "\n".join([
            f"{emoji} 【{SYMBOL} 投研室开单简报｜会议 #{meeting_id}】",
            f"👁 看图观察：{parsed.get('chart_observation', '-')}",
            f"💡 进场理由：{parsed.get('why_enter', '-')}",
            f"🧭 多周期总结：{parsed.get('tech_summary', '-')}",
            f"❌ 失效条件：{parsed.get('invalidation', '-')}",
            f"⚠️ 风险提醒：{'；'.join(gk['warnings']) if gk['warnings'] else '严格带止损，对照券商实时报价微调入场'}",
            f"🤖 审核通过（{model_used}）",
        ])
        return caption, full_text

    caption = "\n".join([
        f"⚪ {SYMBOL} 测试推送：当前结论 {action}（{gk['decision']}）",
        f"现价：{price:.2f}｜共振：{confluence['label']}（{confluence['score']}/{confluence['max_score']}）",
        f"时间：{fmt_myt(now_ts)} MYT｜会议 #{meeting_id}",
        "（平时安静模式下，观望不会打扰你的手机）",
    ])
    full_text = "\n".join([
        f"📋 【{SYMBOL} 投研室纪要｜会议 #{meeting_id}】",
        f"👁 看图观察：{parsed.get('chart_observation', '-')}",
        f"💡 结论说明：{parsed.get('why_enter', '-')}",
        f"🧭 技术总结：{parsed.get('tech_summary', '-')}",
    ])
    return caption, full_text


def build_fallback_dialogue(parsed: dict, gk: dict, tf_metrics: dict, cal_ctx: dict) -> list[dict]:
    h1, h4 = tf_metrics["H1"], tf_metrics["H4"]
    up = cal_ctx.get("upcoming_high_usd") or []
    ev_txt = f"未来留意 {up[0]['title']}（{up[0]['myt']} MYT）带来的波动。" if up else "近72小时暂无重大美元高危数据干扰。"
    action = str(parsed.get("action") or "WAIT").upper()
    sp = gk.get("setup")
    if gk["decision"] == "APPROVED" and sp:
        strat_txt = f"我定调 {action}，入场区 {sp['entry_low']:.1f}-{sp['entry_high']:.1f}，SL {sp['sl']:.1f}，TP1 {sp['tp1']:.1f}。"
        risk_txt = f"风控核验通过！最差盈亏比 {sp['rr1']}R，置信度 {sp['confidence']}/10，已立刻推送老板手机！"
    elif gk["decision"] == "VETOED":
        strat_txt = f"形态略偏向 {action}，我草拟了点位交给风控审核。"
        risk_txt = f"我一票否决了这单：{'；'.join(gk['veto_reasons'][:2])}。先按兵不动，不打扰老板。"
    else:
        strat_txt = "多周期结构还不够干净，这轮我选择观望 WAIT，宁可错过也不乱开。"
        risk_txt = "同意观望，手机保持安静模式，下一根 H1 收线我再带大家复核。"

    return [
        {"role": "chartist", "text": f"刚画完最新图，H4 {h4['trend']}，H1 RSI={h1['rsi14']}，价格在 {h1['close']:.2f} 附近。"},
        {"role": "macro", "text": ev_txt},
        {"role": "strategist", "text": strat_txt},
        {"role": "risk", "text": risk_txt},
    ]


def main() -> None:
    now_ts = time.time()
    state = load_existing_state()
    market_open = is_market_open_approx(now_ts)

    if not market_open and not FORCE_RUN:
        log.info("当前处于周末休市时段，更新状态为休市复盘模式并跳过 API 消耗")
        state["market_open"] = False
        state["last_heartbeat_myt"] = fmt_myt(now_ts)
        save_state(state)
        return

    log.info("正在从 Twelve Data 拉取 %s D1 / H4 / H1 K线...", SYMBOL)
    bars_d1 = fetch_td_bars("1day", 220)
    time.sleep(1.5)
    bars_h4 = fetch_td_bars("4h", 220)
    time.sleep(1.5)
    bars_h1 = fetch_td_bars("1h", 250)

    last_h1_ts = int(bars_h1[-1]["time"])
    if (not FORCE_RUN) and state.get("last_bar_ts") == last_h1_ts:
        log.info("最新 H1 K 线（%s）已经分析过，跳过重复调用 Gemini", fmt_myt(last_h1_ts))
        state["market_open"] = market_open
        state["last_heartbeat_myt"] = fmt_myt(now_ts)
        save_state(state)
        return

    price = float(bars_h1[-1]["close"])
    tf_metrics = {
        "D1": compute_tf_metrics("D1", bars_d1, price),
        "H4": compute_tf_metrics("H4", bars_h4, price),
        "H1": compute_tf_metrics("H1", bars_h1, price),
    }
    confluence = compute_confluence(tf_metrics)
    news_ctx, cal_ctx = fetch_macro_context(now_ts)

    render_chart(bars_h4, bars_h1, tf_metrics["H4"], tf_metrics["H1"], price, now_ts, CHART_LATEST_PATH)
    prompt = build_prompt(price, tf_metrics, confluence, news_ctx, cal_ctx)
    ai_raw, latency_ms, model_used = call_gemini_vision(CHART_LATEST_PATH, prompt)
    parsed = _extract_json(ai_raw)

    cooldowns = state.get("cooldowns") or {}
    gk = evaluate_gatekeeper(parsed, now_ts=now_ts, cal_ctx=cal_ctx, cooldowns=cooldowns)

    if gk["decision"] == "APPROVED" and gk["setup"]:
        render_chart(bars_h4, bars_h1, tf_metrics["H4"], tf_metrics["H1"], price, now_ts, CHART_LATEST_PATH, setup=gk["setup"])
        cooldowns[gk["setup"]["direction"]] = now_ts

    meeting_id = int(state.get("meeting_count") or 0) + 1
    dialogue = parsed.get("office_dialogue")
    if not isinstance(dialogue, list) or len(dialogue) < 4:
        dialogue = build_fallback_dialogue(parsed, gk, tf_metrics, cal_ctx)

    tg_result = {"photo_ok": False, "text_ok": False, "skipped_quiet_mode": False}
    if gk["decision"] == "APPROVED" or FORCE_NOTIFY:
        caption, full_text = build_trade_messages(price, now_ts, parsed, gk, confluence, meeting_id, model_used)
        tg_result = send_telegram_photo_and_card(CHART_LATEST_PATH, caption, full_text)
        log.info("Telegram 推送完成：%s", tg_result)
    else:
        tg_result["skipped_quiet_mode"] = True
        log.info("安静模式生效：本轮结论为 %s（%s），未打扰手机，仅更新 3D 办公室", parsed.get("action"), gk["decision"])

    latest_record = {
        "meeting_id": meeting_id,
        "time_myt": fmt_myt(now_ts),
        "ts": now_ts,
        "symbol": SYMBOL,
        "price": round(price, 2),
        "action": str(parsed.get("action") or "WAIT").upper(),
        "decision": gk["decision"],
        "confidence": int(parsed.get("confidence") or 0),
        "confluence": confluence,
        "setup": gk["setup"],
        "chart_observation": str(parsed.get("chart_observation") or ""),
        "why_enter": str(parsed.get("why_enter") or ""),
        "tech_summary": str(parsed.get("tech_summary") or ""),
        "invalidation": str(parsed.get("invalidation") or ""),
        "veto_reasons": gk["veto_reasons"],
        "warnings": gk["warnings"],
        "dialogue": dialogue[:4],
        "model_used": model_used,
        "latency_ms": latency_ms,
        "telegram": tg_result,
    }

    history = [latest_record, *(state.get("history") or [])][:20]
    new_state = {
        "symbol": SYMBOL,
        "market_open": market_open,
        "last_bar_ts": last_h1_ts,
        "last_updated_myt": fmt_myt(now_ts),
        "last_heartbeat_myt": fmt_myt(now_ts),
        "meeting_count": meeting_id,
        "price": round(price, 2),
        "confluence": confluence,
        "timeframes": tf_metrics,
        "news": news_ctx,
        "calendar": cal_ctx,
        "latest": latest_record,
        "cooldowns": cooldowns,
        "history": history,
        "chart_url": f"charts/latest.png?v={int(now_ts)}",
    }
    save_state(new_state)
    log.info("3D 办公室状态已更新完成：会议 #%d | 结论 %s (%s)", meeting_id, latest_record["action"], latest_record["decision"])


if __name__ == "__main__":
    main()
