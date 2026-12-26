"""
GOLD AI CAPITAL · 真实历史黄金 K 线回测引擎 (Dr. Liam 后端模块)
- 零第三方依赖（纯 Python 标准库），兼容 Twelve Data 原始 JSON 列表、{"values": [...]} 或 pandas.DataFrame
- 自动处理时间倒序/正序与字符串价格转换
- 严格杜绝未来函数：仅用已收盘 K 线出信号，下一根 K 线开盘价进场
- 保守风控撮合：若单根 K 线同时触及 SL 与 TP，优先判为止损，并扣除真实点差/滑点成本
"""

from __future__ import annotations
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional


MYT = timezone(timedelta(hours=8))


def _normalize_bars(raw_bars: Any) -> List[Dict[str, Any]]:
    """统一清洗 OHLC 数据，按时间从旧到新（升序）排列。"""
    bars: List[Dict[str, Any]] = []
    if raw_bars is None:
        return bars

    # 兼容直接传入 Twelve Data 完整响应字典
    if isinstance(raw_bars, dict) and isinstance(raw_bars.get("values"), list):
        raw_bars = raw_bars["values"]

    # 兼容 pandas.DataFrame（无需强制 import pandas）
    if hasattr(raw_bars, "to_dict") and hasattr(raw_bars, "columns"):
        records = raw_bars.reset_index().to_dict("records")
        for r in records:
            dt = r.get("datetime") or r.get("date") or r.get("time") or r.get("index") or ""
            try:
                o = float(r.get("open", r.get("Open")))
                h = float(r.get("high", r.get("High")))
                l = float(r.get("low", r.get("Low")))
                c = float(r.get("close", r.get("Close")))
                bars.append({"datetime": str(dt), "open": o, "high": h, "low": l, "close": c})
            except (TypeError, ValueError):
                continue
    elif isinstance(raw_bars, list):
        for r in raw_bars:
            if not isinstance(r, dict):
                continue
            dt = r.get("datetime") or r.get("date") or r.get("time") or ""
            try:
                o = float(r.get("open", r.get("Open")))
                h = float(r.get("high", r.get("High")))
                l = float(r.get("low", r.get("Low")))
                c = float(r.get("close", r.get("Close")))
                bars.append({"datetime": str(dt), "open": o, "high": h, "low": l, "close": c})
            except (TypeError, ValueError):
                continue

    # Twelve Data 默认返回倒序（最新在前），自动反转为升序
    if len(bars) >= 2 and bars[0]["datetime"] > bars[-1]["datetime"]:
        bars.reverse()
    return bars


def _calc_ema(values: List[float], period: int) -> List[Optional[float]]:
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if n < period or period <= 0:
        return out
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    out[period - 1] = ema
    for i in range(period, n):
        ema = values[i] * k + ema * (1.0 - k)
        out[i] = ema
    return out


def _calc_wilder_atr(bars: List[Dict[str, Any]], period: int = 14) -> List[Optional[float]]:
    n = len(bars)
    out: List[Optional[float]] = [None] * n
    if n <= period:
        return out
    trs: List[float] = []
    for i in range(n):
        h, l = bars[i]["high"], bars[i]["low"]
        if i == 0:
            tr = h - l
        else:
            pc = bars[i - 1]["close"]
            tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)
    atr = sum(trs[1 : period + 1]) / period
    out[period] = atr
    for i in range(period + 1, n):
        atr = (atr * (period - 1) + trs[i]) / period
        out[i] = atr
    return out


def _calc_wilder_rsi(closes: List[float], period: int = 14) -> List[Optional[float]]:
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n <= period:
        return out
    gains, losses = [], []
    for i in range(1, period + 1):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_g = sum(gains) / period
    avg_l = sum(losses) / period
    out[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, n):
        diff = closes[i] - closes[i - 1]
        avg_g = (avg_g * (period - 1) + max(diff, 0.0)) / period
        avg_l = (avg_l * (period - 1) + max(-diff, 0.0)) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def _simulate_strategy(
    bars: List[Dict[str, Any]],
    strategy_id: str,
    name: str,
    timeframe: str,
    initial_capital: float = 10000.0,
    risk_pct: float = 1.0,
    spread_usd: float = 0.35,
) -> Dict[str, Any]:
    n = len(bars)
    if n < 60:
        return {
            "id": strategy_id,
            "name": name,
            "timeframe": timeframe,
            "available": False,
            "reason": f"K 线样本不足（当前 {n} 根，需至少 60 根）",
            "bars_tested": n,
            "trades": 0,
            "equity_curve": [round(initial_capital, 2)],
            "recent_trades": [],
        }

    closes = [b["close"] for b in bars]
    ema12 = _calc_ema(closes, 12)
    ema21 = _calc_ema(closes, 21)
    ema50 = _calc_ema(closes, 50)
    atr14 = _calc_wilder_atr(bars, 14)
    rsi14 = _calc_wilder_rsi(closes, 14)

    if strategy_id == "h4_pullback":
        sl_mult, tp_rr, max_hold = 1.4, 2.0, 20
    elif strategy_id == "h1_breakout":
        sl_mult, tp_rr, max_hold = 1.5, 2.2, 30
    else:  # h1_ema_swing
        sl_mult, tp_rr, max_hold = 1.3, 1.8, 24

    equity = float(initial_capital)
    peak = equity
    max_dd_pct = 0.0
    equity_curve = [round(equity, 2)]

    wins = 0
    losses = 0
    gross_win = 0.0
    gross_loss = 0.0
    total_r = 0.0
    cur_lose_streak = 0
    max_lose_streak = 0
    trade_logs: List[Dict[str, Any]] = []

    open_pos: Optional[Dict[str, Any]] = None
    warmup = 52

    for i in range(warmup, n - 1):
        bar = bars[i]

        # 1. 已有持仓：逐根 K 线检查止损 / 止盈 / 超时平仓
        if open_pos is not None:
            open_pos["held"] += 1
            d = open_pos["dir"]
            sl = open_pos["sl"]
            tp = open_pos["tp"]
            hit_sl = (bar["low"] <= sl) if d == "BUY" else (bar["high"] >= sl)
            hit_tp = (bar["high"] >= tp) if d == "BUY" else (bar["low"] <= tp)

            exit_price = None
            result_tag = None
            if hit_sl:
                # 同根 K 线同时触发 SL 与 TP，按保守原则先判止损
                exit_price = sl
                result_tag = "SL"
            elif hit_tp:
                exit_price = tp
                result_tag = "TP"
            elif open_pos["held"] >= max_hold:
                exit_price = bar["close"]
                result_tag = "TIME"

            if exit_price is not None:
                raw_pts = (exit_price - open_pos["entry"]) if d == "BUY" else (open_pos["entry"] - exit_price)
                net_pts = raw_pts - spread_usd
                risk_dist = open_pos["risk_dist"]
                pnl_r = net_pts / risk_dist if risk_dist > 0 else 0.0
                pnl_usd = open_pos["risk_usd"] * pnl_r

                equity = max(0.0, equity + pnl_usd)
                if equity > peak:
                    peak = equity
                dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
                if dd > max_dd_pct:
                    max_dd_pct = dd
                equity_curve.append(round(equity, 2))

                total_r += pnl_r
                if pnl_usd >= 0:
                    wins += 1
                    gross_win += pnl_usd
                    cur_lose_streak = 0
                else:
                    losses += 1
                    gross_loss += abs(pnl_usd)
                    cur_lose_streak += 1
                    if cur_lose_streak > max_lose_streak:
                        max_lose_streak = cur_lose_streak

                trade_logs.append({
                    "entry_time": open_pos["entry_time"][:16],
                    "exit_time": bar["datetime"][:16],
                    "dir": d,
                    "entry": round(open_pos["entry"], 2),
                    "exit": round(exit_price, 2),
                    "sl": round(sl, 2),
                    "tp": round(tp, 2),
                    "result": result_tag,
                    "pnl_r": round(pnl_r, 2),
                    "pnl_usd": round(pnl_usd, 2),
                })
                open_pos = None
            continue

        # 2. 空仓时扫描交易信号（基于第 i 根已收盘数据，在第 i+1 根开盘价进场）
        e12, e21, e50, atr, rsi = ema12[i], ema21[i], ema50[i], atr14[i], rsi14[i]
        if None in (e12, e21, e50, atr, rsi) or atr <= 0:
            continue

        signal_dir: Optional[str] = None
        c, o = bar["close"], bar["open"]

        if strategy_id == "h4_pullback":
            # 顺势回踩 EMA21 区域 + 反转 K 线确认
            if e21 > e50 and bar["low"] <= e21 + atr * 0.35 and c > e21 and c > o and 40 <= rsi <= 68:
                signal_dir = "BUY"
            elif e21 < e50 and bar["high"] >= e21 - atr * 0.35 and c < e21 and c < o and 32 <= rsi <= 60:
                signal_dir = "SELL"

        elif strategy_id == "h1_breakout":
            # 12 根唐奇安通道顺势突破
            lookback = bars[i - 12 : i]
            hh = max(x["high"] for x in lookback)
            ll = min(x["low"] for x in lookback)
            if c > hh and c > e50 and 50 <= rsi <= 75:
                signal_dir = "BUY"
            elif c < ll and c < e50 and 25 <= rsi <= 50:
                signal_dir = "SELL"

        else:  # h1_ema_swing
            # EMA12/21 金叉死叉 + EMA50 大趋势过滤
            pe12, pe21 = ema12[i - 1], ema21[i - 1]
            if pe12 is not None and pe21 is not None:
                if pe12 <= pe21 and e12 > e21 and c > e50:
                    signal_dir = "BUY"
                elif pe12 >= pe21 and e12 < e21 and c < e50:
                    signal_dir = "SELL"

        if signal_dir:
            nxt = bars[i + 1]
            entry_px = nxt["open"]
            risk_dist = max(atr * sl_mult, 2.5)
            sl_px = entry_px - risk_dist if signal_dir == "BUY" else entry_px + risk_dist
            tp_px = entry_px + risk_dist * tp_rr if signal_dir == "BUY" else entry_px - risk_dist * tp_rr
            risk_usd = equity * (risk_pct / 100.0)
            open_pos = {
                "dir": signal_dir,
                "entry": entry_px,
                "entry_time": nxt["datetime"],
                "sl": sl_px,
                "tp": tp_px,
                "risk_dist": risk_dist,
                "risk_usd": risk_usd,
                "held": 0,
            }

    total_trades = wins + losses
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    net_profit = equity - initial_capital
    return_pct = (net_profit / initial_capital * 100.0) if initial_capital > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
    expectancy_r = (total_r / total_trades) if total_trades > 0 else 0.0

    # 四分之一凯利安全单笔风控建议（上限 2%）
    p = win_rate / 100.0
    kelly = max(0.0, ((p * tp_rr - (1.0 - p)) / tp_rr) * 100.0) if tp_rr > 0 else 0.0
    safe_risk = round(min(2.0, max(0.5, kelly * 0.25)), 2) if total_trades >= 5 else 1.0

    return {
        "id": strategy_id,
        "name": name,
        "timeframe": timeframe,
        "available": True,
        "bars_tested": n,
        "date_range": f"{bars[0]['datetime'][:10]} ~ {bars[-1]['datetime'][:10]}",
        "trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "target_rr": tp_rr,
        "profit_factor": round(pf, 2),
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(equity, 2),
        "net_profit": round(net_profit, 2),
        "return_pct": round(return_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "expectancy_r": round(expectancy_r, 2),
        "max_lose_streak": max_lose_streak,
        "safe_risk_pct": safe_risk,
        "equity_curve": equity_curve[-150:],
        "recent_trades": list(reversed(trade_logs[-12:])),
    }


def run_real_gold_backtests(
    h4_bars: Any = None,
    h1_bars: Any = None,
    initial_capital: float = 10000.0,
    risk_pct: float = 1.0,
    spread_usd: float = 0.35,
) -> Dict[str, Any]:
    """
    主入口函数：传入 Twelve Data 的 H4 和 H1 历史 K 线，
    返回可直接写入 office_state["backtest"] 的回测报告字典。
    """
    h4 = _normalize_bars(h4_bars)
    h1 = _normalize_bars(h1_bars)

    strategies: Dict[str, Any] = {}
    if h4:
        strategies["h4_pullback"] = _simulate_strategy(
            h4, "h4_pullback", "H4 顺势回踩（实盘 K 线）", "H4", initial_capital, risk_pct, spread_usd
        )
    if h1:
        strategies["h1_breakout"] = _simulate_strategy(
            h1, "h1_breakout", "H1 通道突破（实盘 K 线）", "H1", initial_capital, risk_pct, spread_usd
        )
        strategies["h1_ema_swing"] = _simulate_strategy(
            h1, "h1_ema_swing", "H1 均线波段（实盘 K 线）", "H1", initial_capital, risk_pct, spread_usd
        )

    best_key = None
    best_score = -1e9
    for k, s in strategies.items():
        if s.get("available") and s.get("trades", 0) > 0:
            score = s.get("return_pct", 0) - s.get("max_dd_pct", 0) * 0.5
            if score > best_score:
                best_score = score
                best_key = k
    if best_key is None and strategies:
        best_key = next(iter(strategies.keys()))

    return {
        "source": "Twelve Data 真实 XAU/USD 历史 K 线",
        "updated_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M"),
        "initial_capital": initial_capital,
        "risk_pct": risk_pct,
        "spread_usd": spread_usd,
        "default_strategy": best_key,
        "strategies": strategies,
    }
