from dataclasses import dataclass, field
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class ConfigV17:
    tickers: list[str] = field(
        default_factory=lambda: ["MC.PA", "META", "GOOGL", "ASML.AS", "NVDA", "AMD"]
    )
    fx_ticker: str = "EURUSD=X"
    initial_capital: float = 1000.0
    risk_per_trade: float = 0.01
    max_positions: int = 4
    max_exposure: float = 0.80
    max_holding_days: int = 30
    commission: float = 0.001
    slippage: float = 0.0005
    download_period: str = "5y"
    test_years: int = 2
    stop_grid: list[float] = field(default_factory=lambda: [0.06, 0.08, 0.10, 0.12])
    target_grid: list[float] = field(default_factory=lambda: [0.12, 0.16, 0.20, 0.24])
    allow_same_bar_intraday_exit: bool = False
    cache_dir: Path = Path("cache_v17")
    use_cache: bool = True
    out_files: dict[str, str] = field(
        default_factory=lambda: {
            "summary": "comparison_v17.csv",
            "trades": "trades_v17.csv",
            "equity": "equity_v17.csv",
            "sensitivity": "sensitivity_v17.csv",
            "benchmark": "benchmark_v17.csv",
            "ticker": "ticker_attribution_v17.csv",
            "yearly": "yearly_v17.csv",
        }
    )


STRATEGIES = {
    "A_CONSERVADORA": {
        "drawdown": -20, "rsi_min": 30, "rsi_max": 45,
        "require_ma20": True, "require_rising_ma20": True,
        "require_weekly_positive": True, "require_daily_positive": False,
        "require_above_sma200": False, "require_rising_sma200": False,
    },
    "B_RECUPERACION": {
        "drawdown": -20, "rsi_min": 30, "rsi_max": 55,
        "require_ma20": True, "require_rising_ma20": False,
        "require_weekly_positive": True, "require_daily_positive": False,
        "require_above_sma200": False, "require_rising_sma200": False,
    },
    "C_REBOTE": {
        "drawdown": -15, "rsi_min": 30, "rsi_max": 50,
        "require_ma20": False, "require_rising_ma20": False,
        "require_weekly_positive": True, "require_daily_positive": True,
        "require_above_sma200": False, "require_rising_sma200": False,
    },
    "D_REGIMEN": {
        "drawdown": -20, "rsi_min": 30, "rsi_max": 55,
        "require_ma20": True, "require_rising_ma20": False,
        "require_weekly_positive": True, "require_daily_positive": False,
        "require_above_sma200": True, "require_rising_sma200": True,
    },
}


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _cache_path(cfg: ConfigV17, symbol: str) -> Path:
    safe = symbol.replace("=", "_").replace("/", "_")
    return cfg.cache_dir / f"{safe}_{cfg.download_period}.pkl"


def download_series(symbol: str, cfg: ConfigV17, required_cols: list[str], min_rows: int = 1) -> pd.DataFrame:
    cache_file = _cache_path(cfg, symbol)
    if cfg.use_cache and cache_file.exists():
        try:
            cached = pd.read_pickle(cache_file)
            if not cached.empty and len(cached) >= min_rows:
                print(f"-> Cargado de caché: {symbol}")
                return normalize_index(cached[required_cols])
        except Exception:
            pass

    print(f"-> Descargando desde Yahoo Finance: {symbol}...", end="", flush=True)
    try:
        df = yf.download(
            symbol,
            period=cfg.download_period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
            timeout=15,
        )
        print(" OK")
    except Exception as e:
        print(f" ERROR ({e})")
        raise ValueError(f"Fallo de conexión o timeout descargando {symbol}")

    if df.empty:
        raise ValueError(f"Sin datos descargados para {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if any(c not in df.columns for c in required_cols):
        raise ValueError(f"Faltan columnas {required_cols} en {symbol}")

    clean = normalize_index(df[required_cols].dropna())
    if len(clean) < min_rows:
        raise ValueError(f"Historial insuficiente ({len(clean)} < {min_rows}) en {symbol}")

    if cfg.use_cache:
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        clean.to_pickle(cache_file)
    return clean


def is_euro_ticker(ticker: str) -> bool:
    return ticker.endswith((".DE", ".PA", ".AS"))


def get_fx_rate(fx: pd.Series, date: pd.Timestamp, prior_close: bool = False) -> float:
    ts = pd.Timestamp(date)
    if prior_close:
        available = fx.loc[fx.index < ts]
        value = available.iloc[-1] if not available.empty else np.nan
    else:
        value = fx.asof(ts)
    if pd.isna(value) or float(value) <= 0:
        raise ValueError(f"Tipo de cambio no disponible para {ts.date()}")
    return float(value)


def price_to_eur(price: float, ticker: str, fx_rate: float) -> float:
    return float(price) if is_euro_ticker(ticker) else float(price) / float(fx_rate)


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return rsi


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["MA20"] = close.rolling(20).mean()
    out["MA20_PREVIOUS"] = out["MA20"].shift(1)
    out["SMA200"] = close.rolling(200).mean()
    out["SMA200_PREVIOUS"] = out["SMA200"].shift(1)
    out["RSI"] = calculate_rsi(close)
    out["HIGH_252"] = out["High"].rolling(252, min_periods=252).max()
    out["DRAWDOWN"] = (close / out["HIGH_252"] - 1) * 100
    out["WEEKLY_CHANGE"] = (close / close.shift(5) - 1) * 100
    out["DAILY_CHANGE"] = (close / close.shift(1) - 1) * 100
    return out


def generate_signal(row: pd.Series, rules: dict) -> bool:
    cols = [
        "DRAWDOWN", "RSI", "MA20", "MA20_PREVIOUS",
        "SMA200", "SMA200_PREVIOUS", "WEEKLY_CHANGE", "DAILY_CHANGE",
    ]
    if any(pd.isna(row[c]) for c in cols):
        return False
    if row["DRAWDOWN"] > rules["drawdown"]:
        return False
    if not (rules["rsi_min"] <= row["RSI"] <= rules["rsi_max"]):
        return False
    if rules["require_ma20"] and row["Close"] <= row["MA20"]:
        return False
    if rules["require_rising_ma20"] and row["MA20"] <= row["MA20_PREVIOUS"]:
        return False
    if rules["require_weekly_positive"] and row["WEEKLY_CHANGE"] <= 0:
        return False
    if rules["require_daily_positive"] and row["DAILY_CHANGE"] <= 0:
        return False
    if rules.get("require_above_sma200") and row["Close"] <= row["SMA200"]:
        return False
    if rules.get("require_rising_sma200") and row["SMA200"] <= row["SMA200_PREVIOUS"]:
        return False
    return True


def prepare_entries(
    market: dict[str, pd.DataFrame],
    rules: dict,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[pd.Timestamp, list[str]]:
    entries: dict[pd.Timestamp, list[str]] = {}
    for ticker, df in market.items():
        for i in range(1, len(df)):
            entry_date = df.index[i]
            if start <= entry_date <= end and generate_signal(df.iloc[i - 1], rules):
                entries.setdefault(entry_date, []).append(ticker)
    return entries


def mark_portfolio(
    cash: float,
    positions: dict[str, dict],
    market: dict[str, pd.DataFrame],
    date: pd.Timestamp,
    fx: pd.Series,
    at_open: bool = False,
) -> tuple[float, float]:
    equity, exposure = cash, 0.0
    rate = get_fx_rate(fx, date, prior_close=at_open)
    for ticker, pos in positions.items():
        df = market[ticker]
        if date in df.index:
            px = float(df.loc[date]["Open" if at_open else "Close"])
        else:
            prior = df.loc[df.index < date]
            if prior.empty:
                continue
            px = float(prior.iloc[-1]["Close"])
        value = pos["units"] * price_to_eur(px, ticker, rate)
        equity += value
        exposure += value
    return equity, exposure


def gap_exit_signal(row: pd.Series, pos: dict) -> tuple[float | None, str | None]:
    op = float(row["Open"])
    if op <= pos["stop_price"]:
        return op, "STOP GAP"
    if op >= pos["target_price"]:
        return op, "TARGET GAP"
    return None, None


def intraday_exit_signal(row: pd.Series, pos: dict) -> tuple[float | None, str | None]:
    lo, hi = float(row["Low"]), float(row["High"])
    if lo <= pos["stop_price"]:
        return pos["stop_price"], "STOP LOSS"
    if hi >= pos["target_price"]:
        return pos["target_price"], "TAKE PROFIT"
    return None, None


def close_position(
    ticker: str,
    pos: dict,
    exit_local: float,
    date: pd.Timestamp,
    reason: str,
    fx_rate: float,
    cfg: ConfigV17,
) -> tuple[dict, float]:
    exit_eur = price_to_eur(exit_local, ticker, fx_rate)
    effective_exit = exit_eur * (1 - cfg.slippage)
    gross = pos["units"] * effective_exit
    exit_fee = gross * cfg.commission
    net_proceeds = gross - exit_fee
    profit = net_proceeds - pos["entry_value"] - pos["entry_commission"]
    planned_risk = max(pos.get("planned_risk_eur", 0.0), 1e-9)

    trade = {
        "strategy": pos["strategy"],
        "period": pos["period"],
        "stop_pct": pos["stop_pct"],
        "target_pct": pos["target_pct"],
        "ticker": ticker,
        "entry_date": pos["entry_date"],
        "exit_date": date,
        "entry_price_eur": round(pos["entry_price_eur"], 4),
        "exit_price_eur": round(effective_exit, 4),
        "units": round(pos["units"], 6),
        "entry_value_eur": round(pos["entry_value"], 2),
        "planned_risk_eur": round(pos["planned_risk_eur"], 2),
        "profit_eur": round(profit, 2),
        "r_multiple": round(profit / planned_risk, 3),
        "return_pct": round(profit / pos["entry_value"] * 100, 2) if pos["entry_value"] else 0.0,
        "holding_days": pos["holding_days"],
        "exit_reason": reason,
    }
    return trade, net_proceeds


def run_strategy(
    name: str,
    rules: dict,
    market: dict[str, pd.DataFrame],
    fx: pd.Series,
    dates: list[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
    stop_pct: float,
    target_pct: float,
    period: str,
    cfg: ConfigV17,
    precomputed_entries: dict[pd.Timestamp, list[str]] | None = None,
) -> tuple[list[dict], list[dict]]:
    cash, positions, trades, history = cfg.initial_capital, {}, [], []
    entries = (
        precomputed_entries
        if precomputed_entries is not None
        else prepare_entries(market, rules, start, end)
    )

    for date in dates:
        # 1. Gaps de apertura
        for ticker in list(positions):
            if date not in market[ticker].index:
                continue
            row, pos = market[ticker].loc[date], positions[ticker]
            px, reason = gap_exit_signal(row, pos)
            if px is not None:
                fxr = get_fx_rate(fx, date, prior_close=True)
                trade, proceeds = close_position(ticker, pos, px, date, reason, fxr, cfg)
                cash += proceeds
                trades.append(trade)
                del positions[ticker]

        # 2. Entradas en apertura
        for ticker in entries.get(date, []):
            if ticker not in market or date not in market[ticker].index:
                continue
            if ticker in positions or len(positions) >= cfg.max_positions:
                continue

            row = market[ticker].loc[date]
            raw_entry = float(row["Open"])
            if raw_entry <= 0:
                continue
            fxr = get_fx_rate(fx, date, prior_close=True)
            entry_eur = price_to_eur(raw_entry, ticker, fxr) * (1 + cfg.slippage)
            if entry_eur <= 0:
                continue

            equity_open, exposure_open = mark_portfolio(
                cash, positions, market, date, fx, at_open=True
            )
            risk_budget = equity_open * cfg.risk_per_trade
            effective_stop_frac = max(stop_pct + 2 * cfg.slippage + 2 * cfg.commission, 1e-4)
            desired = risk_budget / effective_stop_frac
            remaining = max(0.0, equity_open * cfg.max_exposure - exposure_open)
            affordable = cash / (1 + cfg.commission)
            value = min(desired, remaining, affordable)
            if value <= 0:
                continue

            units = value / entry_eur
            entry_value = units * entry_eur
            entry_fee = entry_value * cfg.commission
            if entry_value + entry_fee > cash:
                continue

            cash -= entry_value + entry_fee
            positions[ticker] = {
                "strategy": name,
                "period": period,
                "stop_pct": stop_pct,
                "target_pct": target_pct,
                "entry_date": date,
                "entry_price_eur": entry_eur,
                "entry_value": entry_value,
                "entry_commission": entry_fee,
                "planned_risk_eur": risk_budget,
                "units": units,
                "stop_price": raw_entry * (1 - stop_pct),
                "target_price": raw_entry * (1 + target_pct),
                "holding_days": 0,
            }

        # 3. Salidas intradía y máximo días
        for ticker in list(positions):
            if date not in market[ticker].index:
                continue
            row, pos = market[ticker].loc[date], positions[ticker]
            is_subsequent = date > pos["entry_date"]
            if is_subsequent:
                pos["holding_days"] += 1

            px, reason = (None, None)
            if is_subsequent or cfg.allow_same_bar_intraday_exit:
                px, reason = intraday_exit_signal(row, pos)
            if px is None and pos["holding_days"] >= cfg.max_holding_days:
                px, reason = float(row["Close"]), "MAX HOLDING"

            if px is not None:
                fxr = get_fx_rate(fx, date, prior_close=(reason != "MAX HOLDING"))
                trade, proceeds = close_position(ticker, pos, px, date, reason, fxr, cfg)
                cash += proceeds
                trades.append(trade)
                del positions[ticker]

        equity, exposure = mark_portfolio(cash, positions, market, date, fx, at_open=False)
        history.append({
            "date": date,
            "strategy": name,
            "period": period,
            "stop_pct": stop_pct,
            "target_pct": target_pct,
            "equity": equity,
            "cash": cash,
            "exposure": exposure,
            "open_positions": len(positions),
        })

    # Cierre final
    for ticker in list(positions):
        pos = positions[ticker]
        available = market[ticker].loc[(market[ticker].index >= start) & (market[ticker].index <= end)]
        if available.empty:
            continue
        last_date, last_row = available.index[-1], available.iloc[-1]
        fxr = get_fx_rate(fx, last_date, prior_close=False)
        trade, proceeds = close_position(
            ticker, pos, float(last_row["Close"]), last_date, "END OF TEST", fxr, cfg
        )
        cash += proceeds
        trades.append(trade)
        del positions[ticker]

    if history:
        history[-1].update({"equity": cash, "cash": cash, "exposure": 0.0, "open_positions": 0})
    return trades, history


def run_buy_hold(
    market: dict[str, pd.DataFrame],
    fx: pd.Series,
    dates: list[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg: ConfigV17,
    exposure_fraction: float = 1.0,
    label: str = "BUY_AND_HOLD",
) -> list[dict]:
    cash = cfg.initial_capital
    holdings = {}
    target_investment = cfg.initial_capital * float(np.clip(exposure_fraction, 0.0, 1.0))
    allocation = target_investment / max(len(market), 1)

    for ticker, df in market.items():
        available = df.loc[(df.index >= start) & (df.index <= end)]
        if available.empty:
            continue
        date, row = available.index[0], available.iloc[0]
        fxr = get_fx_rate(fx, date, prior_close=True)
        px = price_to_eur(float(row["Open"]), ticker, fxr) * (1 + cfg.slippage)
        budget = min(allocation, cash / (1 + cfg.commission))
        if px <= 0 or budget <= 0:
            continue
        units = budget / px
        cost = units * px
        cash -= cost + cost * cfg.commission
        holdings[ticker] = {"units": units, "entry_date": date}

    hist = []
    for date in dates:
        equity, exposure = cash, 0.0
        fxr = get_fx_rate(fx, date, prior_close=False)
        for ticker, h in holdings.items():
            if date < h["entry_date"]:
                continue
            available = market[ticker].loc[
                (market[ticker].index >= start) & (market[ticker].index <= date)
            ]
            if available.empty:
                continue
            px = price_to_eur(float(available.iloc[-1]["Close"]), ticker, fxr)
            value = h["units"] * px
            equity += value
            exposure += value
        hist.append({
            "date": date,
            "strategy": label,
            "equity": equity,
            "cash": cash,
            "exposure": exposure,
            "open_positions": len(holdings),
        })
    return hist


def run_daily_matched_benchmark(
    strategy_history: list[dict],
    market: dict[str, pd.DataFrame],
    fx: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg: ConfigV17,
    label: str,
) -> list[dict]:
    hist_df = pd.DataFrame(strategy_history).sort_values("date")
    if hist_df.empty:
        return []

    tickers = sorted(market.keys())
    per_ticker_weight = 1.0 / max(len(tickers), 1)
    cash = cfg.initial_capital
    units_map = {t: 0.0 for t in tickers}
    out = []

    # Pre-calcular dataframe de precios en EUR para optimización
    prices_eur_df = pd.DataFrame(index=hist_df["date"], columns=tickers)
    for date in hist_df["date"]:
        ts = pd.Timestamp(date)
        fxr = get_fx_rate(fx, ts, prior_close=False)
        for t in tickers:
            avail = market[t].loc[market[t].index <= ts]
            if not avail.empty:
                prices_eur_df.loc[date, t] = price_to_eur(float(avail.iloc[-1]["Close"]), t, fxr)
            else:
                prices_eur_df.loc[date, t] = 0.0

    for _, row_s in hist_df.iterrows():
        date = row_s["date"]
        strat_eq = float(row_s["equity"])
        strat_exp = float(row_s["exposure"])
        target_exp_frac = np.clip(strat_exp / strat_eq, 0.0, 1.0) if strat_eq > 0 else 0.0

        prices_eur = prices_eur_df.loc[date].to_dict()
        port_val = cash + sum(units_map[t] * prices_eur.get(t, 0.0) for t in tickers)
        desired_total_exp = port_val * target_exp_frac

        for t in tickers:
            px = float(prices_eur.get(t, 0.0))
            if px <= 0:
                continue
            target_val = desired_total_exp * per_ticker_weight
            curr_val = units_map[t] * px
            diff = target_val - curr_val
            if diff > 0:
                buy_px = px * (1 + cfg.slippage)
                max_buy = cash / (1 + cfg.commission)
                actual_buy = min(diff, max_buy)
                if actual_buy > 0:
                    added_units = actual_buy / buy_px
                    units_map[t] += added_units
                    cash -= actual_buy * (1 + cfg.commission)
            elif diff < 0 and units_map[t] > 0:
                sell_val = min(-diff, curr_val)
                sell_units = sell_val / px
                sell_px = px * (1 - cfg.slippage)
                gross = sell_units * sell_px
                units_map[t] -= sell_units
                cash += gross * (1 - cfg.commission)

        final_exp = sum(units_map[t] * float(prices_eur.get(t, 0.0)) for t in tickers)
        final_eq = cash + final_exp
        open_pos = sum(1 for t in tickers if units_map[t] > 1e-9)
        out.append({
            "date": date,
            "strategy": label,
            "equity": final_eq,
            "cash": cash,
            "exposure": final_exp,
            "open_positions": open_pos,
        })
    return out


def max_consecutive_losses(profits: pd.Series) -> int:
    streak = max_streak = 0
    for val in profits:
        if val < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return max_streak


def compute_metrics(
    name: str,
    trades: list[dict],
    history: list[dict],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg: ConfigV17,
    benchmark_type: str = "STRATEGY",
) -> dict | None:
    eq = pd.DataFrame(history).sort_values("date")
    if eq.empty:
        return None

    eq["peak"] = eq["equity"].cummax()
    dd = (eq["equity"] / eq["peak"] - 1) * 100
    max_dd = float(dd.min())
    final = float(eq.iloc[-1]["equity"])
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    years = days / 365.25
    cagr = ((final / cfg.initial_capital) ** (1 / years) - 1) * 100 if final > 0 else -100.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else np.nan

    daily_returns = eq["equity"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    vol = daily_returns.std(ddof=1) * np.sqrt(252) * 100 if len(daily_returns) > 1 else np.nan
    sharpe = (
        daily_returns.mean() / daily_returns.std(ddof=1) * np.sqrt(252)
        if len(daily_returns) > 1 and daily_returns.std(ddof=1) > 0
        else np.nan
    )
    downside = daily_returns[daily_returns < 0]
    sortino = (
        daily_returns.mean() / downside.std(ddof=1) * np.sqrt(252)
        if len(downside) > 1 and downside.std(ddof=1) > 0
        else np.nan
    )

    t = pd.DataFrame(trades)
    if t.empty:
        wins = losses = breakeven = max_loss_streak = 0
        gp = gl = 0.0
        win_rate = avg_trade = avg_r = 0.0
        pf = np.nan
    else:
        p = t["profit_eur"]
        wins, losses, breakeven = int((p > 0).sum()), int((p < 0).sum()), int((p == 0).sum())
        gp, gl = float(p[p > 0].sum()), abs(float(p[p < 0].sum()))
        win_rate = wins / len(t) * 100
        pf = gp / gl if gl > 0 else (np.inf if gp > 0 else np.nan)
        avg_trade = float(p.mean())
        avg_r = float(t["r_multiple"].mean()) if "r_multiple" in t else 0.0
        max_loss_streak = max_consecutive_losses(p)

    exp_pct = (eq["exposure"] / eq["equity"].replace(0, np.nan) * 100).fillna(0)
    return {
        "strategy": name,
        "benchmark_type": benchmark_type,
        "period": history[0].get("period", name),
        "initial_capital": cfg.initial_capital,
        "final_equity": round(final, 2),
        "net_profit_eur": round(final - cfg.initial_capital, 2),
        "return_pct": round((final / cfg.initial_capital - 1) * 100, 2),
        "CAGR_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar_ratio": round(float(calmar), 3) if pd.notna(calmar) else np.nan,
        "annual_volatility_pct": round(float(vol), 2) if pd.notna(vol) else np.nan,
        "sharpe_ratio": round(float(sharpe), 3) if pd.notna(sharpe) else np.nan,
        "sortino_ratio": round(float(sortino), 3) if pd.notna(sortino) else np.nan,
        "trades": len(t),
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "max_loss_streak": max_loss_streak,
        "win_rate_pct": round(win_rate, 2),
        "gross_profit_eur": round(gp, 2),
        "gross_loss_eur": round(gl, 2),
        "profit_factor": round(float(pf), 3) if np.isfinite(pf) else pf,
        "average_trade_eur": round(avg_trade, 2),
        "expectancy_R": round(avg_r, 3),
        "average_exposure_pct": round(float(exp_pct.mean()), 2),
        "time_in_market_pct": round(float((eq["exposure"] > 0).mean() * 100), 2),
    }


def main(cfg: ConfigV17 = ConfigV17()) -> None:
    print("=" * 76)
    print("STOCK HUNTER 1.7 - CORRECCION METODOLOGICA Y REGIMEN")
    print("=" * 76)
    print("Paso 1: Descargando datos de divisas y mercado...")

    try:
        fx = download_series(cfg.fx_ticker, cfg, ["Close"], min_rows=100)["Close"]
    except Exception as e:
        print(f"\nERROR CRITICO: No se pudo descargar el tipo de cambio EUR/USD: {e}")
        sys.exit(1)

    market, errors = {}, []
    for ticker in cfg.tickers:
        try:
            raw = download_series(ticker, cfg, ["Open", "High", "Low", "Close"], min_rows=260)
            market[ticker] = prepare_indicators(raw)
        except Exception as exc:
            print(f" ERROR {ticker}: {exc}")
            errors.append(ticker)

    if len(market) < 2:
        print("Menos de dos activos disponibles; se cancela el backtest.")
        sys.exit(1)

    common_end = min([df.index.max() for df in market.values()] + [fx.index.max()])
    test_start = common_end - pd.DateOffset(years=cfg.test_years)
    test_dates = sorted({d for df in market.values() for d in df.index if test_start <= d <= common_end})
    if len(test_dates) < 100:
        print("No hay suficientes fechas comunes para evaluar.")
        sys.exit(1)

    split_date = test_dates[len(test_dates) // 2]
    segments = {
        "DEVELOPMENT": (test_start, split_date),
        "VALIDATION": (split_date + pd.Timedelta(days=1), common_end),
    }

    print("\nPaso 2: Ejecutando simulación de estrategias...")
    all_trades, all_equity, summaries, sensitivity, benchmarks = [], [], [], [], []

    for period, (seg_start, seg_end) in segments.items():
        dates = [d for d in test_dates if seg_start <= d <= seg_end]
        if not dates:
            continue

        print(f"\n-> Procesando periodo {period}...")
        for name, rules in STRATEGIES.items():
            print(f"   Estrategia: {name}")
            pre_entries = prepare_entries(market, rules, seg_start, seg_end)
            for stop in cfg.stop_grid:
                for target in cfg.target_grid:
                    trades, hist = run_strategy(
                        name, rules, market, fx, dates, seg_start, seg_end,
                        stop, target, period, cfg, precomputed_entries=pre_entries
                    )
                    all_trades.extend(trades)
                    all_equity.extend(hist)

                    m = compute_metrics(name, trades, hist, seg_start, seg_end, cfg, benchmark_type="STRATEGY")
                    if m:
                        m.update({"stop_pct": stop * 100, "target_pct": target * 100})
                        summaries.append(m)
                        sensitivity.append(m.copy())

                    dm_label = f"DAILY_MATCHED_{name}_{period}_SL{stop:.2f}_TP{target:.2f}"
                    dm_hist = run_daily_matched_benchmark(
                        hist, market, fx, seg_start, seg_end, cfg, label=dm_label
                    )
                    for r in dm_hist:
                        r.update({"period": period, "stop_pct": stop * 100, "target_pct": target * 100})
                    benchmarks.extend(dm_hist)

                    dm_m = compute_metrics(
                        f"DAILY_MATCHED_{name}", [], dm_hist, seg_start, seg_end, cfg,
                        benchmark_type="DAILY_EXPOSURE_MATCHED",
                    )
                    if dm_m:
                        dm_m.update({"stop_pct": stop * 100, "target_pct": target * 100})
                        summaries.append(dm_m)

        bh_full = run_buy_hold(market, fx, dates, seg_start, seg_end, cfg, 1.0, "BUY_AND_HOLD_100")
        bh_metrics = compute_metrics("BUY_AND_HOLD_100", [], bh_full, seg_start, seg_end, cfg, benchmark_type="STATIC_BH")
        if bh_metrics:
            bh_metrics["period"] = period
            summaries.append(bh_metrics)
            benchmarks.extend(bh_full)

        cash_hist = [{
            "date": d, "strategy": "CASH_0", "period": period,
            "equity": cfg.initial_capital, "cash": cfg.initial_capital,
            "exposure": 0.0, "open_positions": 0,
        } for d in dates]
        cash_metrics = compute_metrics("CASH_0", [], cash_hist, seg_start, seg_end, cfg, benchmark_type="CASH")
        if cash_metrics:
            cash_metrics["period"] = period
            summaries.append(cash_metrics)
        all_equity.extend(cash_hist)

    print("\nPaso 3: Guardando archivos de resultados...")
    trades_df = pd.DataFrame(all_trades)
    equity_df = pd.DataFrame(all_equity)
    summary_df = pd.DataFrame(summaries)
    sensitivity_df = pd.DataFrame(sensitivity)
    benchmark_df = pd.DataFrame(benchmarks)

    if not trades_df.empty:
        ticker_df = (
            trades_df.groupby(["period", "strategy", "stop_pct", "target_pct", "ticker"])
            .agg(
                trades=("profit_eur", "size"),
                net_profit_eur=("profit_eur", "sum"),
                average_trade_eur=("profit_eur", "mean"),
                expectancy_R=("r_multiple", "mean"),
                win_rate_pct=("profit_eur", lambda x: (x > 0).mean() * 100),
            )
            .reset_index()
        )
        yearly_rows = []
        strategy_equity = equity_df[equity_df["strategy"].isin(STRATEGIES)].copy()
        if not strategy_equity.empty:
            strategy_equity["year"] = pd.to_datetime(strategy_equity["date"]).dt.year
            for keys, group in strategy_equity.groupby(["period", "strategy", "stop_pct", "target_pct", "year"]):
                group = group.sort_values("date")
                start_eq, end_eq = float(group.iloc[0]["equity"]), float(group.iloc[-1]["equity"])
                first_day = pd.Timestamp(group.iloc[0]["date"])
                last_day = pd.Timestamp(group.iloc[-1]["date"])
                year_start = pd.Timestamp(year=int(keys[4]), month=1, day=1)
                year_end = pd.Timestamp(year=int(keys[4]), month=12, day=31)
                partial = ((first_day - year_start).days > 10 or (year_end - last_day).days > 10)
                yearly_rows.append({
                    "period": keys[0], "strategy": keys[1], "stop_pct": keys[2],
                    "target_pct": keys[3], "year": keys[4],
                    "start_date": first_day, "end_date": last_day,
                    "return_pct": round((end_eq / start_eq - 1) * 100, 2) if start_eq else np.nan,
                    "partial_calendar_year": partial,
                })
        yearly_df = pd.DataFrame(yearly_rows)
    else:
        ticker_df, yearly_df = pd.DataFrame(), pd.DataFrame()

    for key, filename in cfg.out_files.items():
        df_out = {
            "summary": summary_df,
            "trades": trades_df,
            "equity": equity_df,
            "sensitivity": sensitivity_df,
            "benchmark": benchmark_df,
            "ticker": ticker_df,
            "yearly": yearly_df,
        }[key]
        df_out.to_csv(filename, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 76)
    print("RESUMEN DE EJECUCION DE STOCK HUNTER 1.7")
    print("=" * 76)
    if not summary_df.empty:
        show = summary_df[summary_df["benchmark_type"].isin(["STRATEGY", "STATIC_BH", "CASH"])]
        cols = [
            "period", "strategy", "stop_pct", "target_pct", "return_pct", "CAGR_pct",
            "max_drawdown_pct", "calmar_ratio", "trades", "win_rate_pct", "expectancy_R",
            "profit_factor", "average_exposure_pct",
        ]
        print(show[cols].to_string(index=False))

    if errors:
        print("\nTickers omitidos por errores:", ", ".join(errors))


if __name__ == "__main__":
    main()