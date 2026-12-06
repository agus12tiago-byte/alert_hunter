"""
ALERT HUNTER 2.0
Alertas para NFLX, RDDT, RHM.DE, ETH-EUR y BTC-EUR basadas en las 2 estrategias
mas rentables del backtest v1.9 (F_RUPTURA_55 y G_RSI2_TENDENCIA), con filtro de
regimen y contexto historico PROPIO de cada activo (mini-backtest con las mismas reglas).

Uso:  py alert_hunter_v2.py
Opcional: variables de entorno TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID para recibir avisos.
Dependencias: pip install yfinance pandas numpy
"""
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# TUS DATOS (edita aqui)
# =============================================================================
# pme = precio medio de entrada en la moneda del activo. Pon None si NO tienes posicion.
WATCHLIST = {
    "RHM.DE":  {"name": "Rheinmetall", "kind": "equity", "ccy": "EUR", "pme": 1070.0, "critical_dd_vs_pme_pct": -30.0},
    "RDDT":    {"name": "Reddit",      "kind": "equity", "ccy": "USD", "pme": 127.61, "critical_dd_vs_pme_pct": -22.0},
    "NFLX":    {"name": "Netflix",     "kind": "equity", "ccy": "USD", "pme": 71.87,  "critical_dd_vs_pme_pct": -25.0},
    "ETH-EUR": {"name": "Ethereum",    "kind": "crypto", "ccy": "EUR", "pme": 1407.0, "critical_dd_vs_pme_pct": -35.0},
    "BTC-EUR": {"name": "Bitcoin",     "kind": "crypto", "ccy": "EUR", "pme": 54203.0,"critical_dd_vs_pme_pct": -30.0},
}

# Las 2 estrategias con mejor rentabilidad en tu backtest v1.9 (parametros base 2 ATR / 2R).
STRATEGIES = {
    "F_RUPTURA_55": {
        "mode": "breakout", "rsi_min": 55, "rsi_max": 80, "max_holding_days": 60,
        "desc": "ruptura de maximo de 55 dias con tendencia (SMA200)",
        "kinds": {"equity", "crypto"},
    },
    "G_RSI2_TENDENCIA": {
        "mode": "rsi2", "rsi2_max": 10, "max_holding_days": 14,
        "desc": "RSI(2)<=10 en tendencia (reversion corta)",
        # En el backtest, G fue negativa en cripto (-0.06R, 37 ops, evidencia debil): se desactiva ahi.
        "kinds": {"equity"},
    },
}

# Referencia del backtest de cartera 2017-2026 (de tu informe v1.9), solo informativa.
BACKTEST_REF = {
    "F_RUPTURA_55": "Exp +0.19R | PF 1.37 | 9/9 combos OK | ROBUSTA",
    "G_RSI2_TENDENCIA": "Exp +0.10R | PF 1.21 | 9/9 combos OK | DEBIL",
}


@dataclass
class AlertConfig:
    equity_eur: float = 1000.0             # tu capital de referencia para dimensionar
    risk_per_trade: float = 0.01
    max_position_pct: float = 0.30
    stop_atr: float = 2.0                  # parametros fijados en el backtest
    target_rr: float = 2.0
    min_stop_frac: float = 0.02
    max_stop_frac: float = 0.25
    trail_activation_r: float = 1.0
    trail_atr: float = 3.0
    commission_equity: float = 0.001
    slippage_equity: float = 0.0005
    commission_crypto: float = 0.002
    slippage_crypto: float = 0.001
    history_period: str = "10y"
    regime_ticker: str = "SPY"             # acciones: operar solo si SPY > SMA200
    crypto_regime_ticker: str = "BTC-EUR"  # cripto: operar solo si BTC > SMA200
    regime_sma: int = 200
    recent_years: int = 3
    min_trades_rating: int = 15
    fav_expectancy: float = 0.10
    fav_profit_factor: float = 1.2
    min_vol_ratio_recovery: float = 0.80
    notify_on_first_run: bool = True
    download_retries: int = 3
    state_file: Path = Path("alert_state.json")
    log_file: Path = Path("alerts_log.csv")


# =============================================================================
# DATOS
# =============================================================================
def is_euro_quoted(ticker: str) -> bool:
    return ticker.endswith((".DE", ".PA", ".AS", "-EUR"))


def price_to_eur(price: float, ticker: str, fx_rate: float) -> float:
    p = float(price)
    if is_euro_quoted(ticker):
        return p
    if not np.isfinite(fx_rate) or fx_rate <= 0:
        return float("nan")
    return p / float(fx_rate)


def costs(cfg: AlertConfig, kind: str) -> tuple[float, float]:
    if kind == "crypto":
        return cfg.commission_crypto, cfg.slippage_crypto
    return cfg.commission_equity, cfg.slippage_equity


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def bar_is_complete(ticker: str, kind: str, bar_date: pd.Timestamp, now_utc: datetime) -> bool:
    """Evita usar la vela del dia en curso si el mercado aun no ha cerrado."""
    if bar_date.date() < now_utc.date():
        return True
    if kind == "crypto":
        return False  # la vela diaria cripto cierra a las 00:00 UTC
    minutes = now_utc.hour * 60 + now_utc.minute
    close_min = (16 * 60 + 45) if ticker.endswith((".DE", ".PA", ".AS")) else (21 * 60 + 15)
    return minutes >= close_min


def download_clean(
    symbol: str,
    period: str,
    kind: str = "equity",
    drop_open_bar: bool = True,
    retries: int = 3,
) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            df = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                timeout=30,
            )
            if df is None or df.empty:
                raise ValueError(f"Sin datos para {symbol}")
            if isinstance(df.columns, pd.MultiIndex):
                if symbol in df.columns.get_level_values(-1):
                    df = df.xs(symbol, axis=1, level=-1)
                else:
                    df.columns = df.columns.get_level_values(0)
            need = ["Open", "High", "Low", "Close"]
            if any(c not in df.columns for c in need):
                raise ValueError(f"Faltan columnas en {symbol}")
            if "Volume" not in df.columns:
                df["Volume"] = np.nan
            out = normalize_index(df[need + ["Volume"]].dropna(subset=need))
            if drop_open_bar and len(out) and not bar_is_complete(symbol, kind, out.index[-1], datetime.now(timezone.utc)):
                out = out.iloc[:-1]
            if out.empty:
                raise ValueError(f"Sin velas cerradas disponibles para {symbol}")
            return out
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise ValueError(f"Fallo descargando {symbol} tras {retries} intentos: {last_err}")


def to_float(x) -> float:
    try:
        v = float(np.asarray(x).item())
        return v if np.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


# =============================================================================
# INDICADORES Y SEÑALES (mismas reglas que el backtest v1.9)
# =============================================================================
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
    c, h, l = out["Close"], out["High"], out["Low"]
    out["MA20"] = c.rolling(20).mean()
    out["SMA50"] = c.rolling(50).mean()
    out["SMA200"] = c.rolling(200).mean()
    out["RSI"] = calculate_rsi(c, 14)
    out["RSI2"] = calculate_rsi(c, 2)
    prev_close = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    out["ATR_PCT"] = out["ATR"] / c
    out["ATR_SIG"] = out["ATR"].shift(1)
    out["DONCHIAN_55"] = h.rolling(55).max().shift(1)
    out["DAILY_CHANGE"] = (c / c.shift(1) - 1) * 100
    out["WEEKLY_CHANGE"] = (c / c.shift(5) - 1) * 100
    vol_avg = out["Volume"].rolling(20).mean()
    out["VOL_RATIO_20"] = out["Volume"] / vol_avg.replace(0, np.nan)
    return out


def raw_signal(df: pd.DataFrame, r: dict) -> pd.Series:
    """Señal al CIERRE de cada barra (se ejecutaria en la apertura siguiente)."""
    c = df["Close"]
    ok = df["ATR"].notna() & (df["ATR_PCT"] <= 0.12)
    if r["mode"] == "breakout":
        ok &= (c > df["DONCHIAN_55"]) & (c > df["SMA200"])
        ok &= df["RSI"].between(r["rsi_min"], r["rsi_max"])
    elif r["mode"] == "rsi2":
        ok &= (df["RSI2"] <= r["rsi2_max"]) & (c > df["SMA200"])
    return ok.fillna(False).astype(bool)


def build_regime(close: pd.Series, sma_len: int) -> pd.Series:
    sma = close.rolling(sma_len).mean()
    reg = (close > sma).fillna(False).astype(bool)
    last_close = to_float(close.iloc[-1])
    last_sma = to_float(sma.iloc[-1])
    if np.isfinite(last_close) and np.isfinite(last_sma) and last_sma > 0:
        reg.attrs["dist"] = (last_close / last_sma - 1) * 100
    else:
        reg.attrs["dist"] = float("nan")
    return reg


def align_regime(regime: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    aligned = regime.reindex(index, method="ffill").fillna(False)
    return aligned.astype(bool)


# =============================================================================
# MINI-BACKTEST POR ACTIVO (contexto historico)
# =============================================================================
def simulate_asset(df: pd.DataFrame, regime_ok: pd.Series, rules: dict, kind: str, cfg: AlertConfig) -> pd.DataFrame:
    """Una posicion a la vez. Misma logica de salidas que el backtest: gap, stop, objetivo,
    trailing (a +1R sube a breakeven y luego chandelier de ATR) y maximo de dias."""
    comm, slip = costs(cfg, kind)
    sig = (raw_signal(df, rules) & regime_ok).shift(1, fill_value=False).to_numpy()
    O, H, L, C = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ATR = df["ATR_SIG"].to_numpy(float)
    dates = df.index
    max_hold = rules.get("max_holding_days", 42)
    trades, pos = [], None

    def close(i, px, reason):
        nonlocal pos
        entry_eff = pos["entry"] * (1 + slip) * (1 + comm)
        exit_eff = px * (1 - slip) * (1 - comm)
        ret = exit_eff / entry_eff - 1
        r_mult = ret / (pos["stop_frac"] + 2 * slip + 2 * comm)
        trades.append({
            "entry_date": dates[pos["i"]],
            "exit_date": dates[i],
            "R": r_mult,
            "days": (dates[i] - dates[pos["i"]]).days,
            "reason": reason,
        })
        pos = None

    for i in range(len(df)):
        if pos is not None:  # 1. gaps de apertura
            if O[i] <= pos["stop"]:
                close(i, O[i], "STOP GAP")
            elif O[i] >= pos["target"]:
                close(i, O[i], "TARGET GAP")
        if pos is None and sig[i] and np.isfinite(ATR[i]) and ATR[i] > 0 and O[i] > 0:  # 2. entrada
            stop_frac = float(np.clip(cfg.stop_atr * ATR[i] / O[i], cfg.min_stop_frac, cfg.max_stop_frac))
            pos = {
                "i": i,
                "entry": O[i],
                "atr": ATR[i],
                "stop_frac": stop_frac,
                "init_stop": O[i] * (1 - stop_frac),
                "stop": O[i] * (1 - stop_frac),
                "target": O[i] * (1 + stop_frac * cfg.target_rr),
                "high": O[i],
            }
        if pos is not None:  # 3. intradia / max dias / trailing
            if i > pos["i"]:
                if L[i] <= pos["stop"]:
                    close(i, pos["stop"], "STOP/TRAILING")
                elif H[i] >= pos["target"]:
                    close(i, pos["target"], "TARGET")
                elif (dates[i] - dates[pos["i"]]).days >= max_hold:
                    close(i, C[i], "MAX HOLDING")
            if pos is not None:
                pos["high"] = max(pos["high"], H[i])
                risk_dist = pos["entry"] - pos["init_stop"]
                if risk_dist > 0 and pos["high"] >= pos["entry"] + cfg.trail_activation_r * risk_dist:
                    trail = pos["high"] - cfg.trail_atr * pos["atr"]
                    pos["stop"] = min(max(pos["stop"], trail, pos["entry"]), pos["target"] * 0.999)
    return pd.DataFrame(trades)


def summarize(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {"n": 0, "win": np.nan, "exp": np.nan, "pf": np.nan, "days": np.nan}
    gp = float(trades.loc[trades["R"] > 0, "R"].sum())
    gl = abs(float(trades.loc[trades["R"] < 0, "R"].sum()))
    return {
        "n": len(trades),
        "win": float((trades["R"] > 0).mean() * 100),
        "exp": float(trades["R"].mean()),
        "pf": gp / gl if gl > 0 else (np.inf if gp > 0 else np.nan),
        "days": float(trades["days"].mean()),
    }


def rate_history(all_s: dict, rec_s: dict, cfg: AlertConfig) -> str:
    if all_s["n"] < cfg.min_trades_rating:
        return "POCOS DATOS"
    pf = 99.0 if all_s["pf"] == np.inf else (0.0 if pd.isna(all_s["pf"]) else all_s["pf"])
    if all_s["exp"] >= cfg.fav_expectancy and pf >= cfg.fav_profit_factor:
        if rec_s["n"] >= 8 and rec_s["exp"] < 0:
            return "NEUTRO"
        return "FAVORABLE"
    if all_s["exp"] > 0:
        return "NEUTRO"
    return "DESFAVORABLE"


# =============================================================================
# EVALUACION DE UN ACTIVO
# =============================================================================
def fmt(x, d=2, sign=False, suffix=""):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/D"
    if isinstance(x, float) and np.isinf(x):
        return "inf"
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}") + suffix


def trade_plan(close: float, atr: float, kind: str, rules: dict, ticker: str, fx: float, cfg: AlertConfig) -> dict:
    comm, slip = costs(cfg, kind)
    safe_atr = atr if (np.isfinite(atr) and atr > 0) else (close * 0.02)
    stop_frac = float(np.clip(cfg.stop_atr * safe_atr / close, cfg.min_stop_frac, cfg.max_stop_frac))
    value = min(
        cfg.equity_eur * cfg.risk_per_trade / (stop_frac + 2 * slip + 2 * comm),
        cfg.equity_eur * cfg.max_position_pct,
    )
    close_eur = price_to_eur(close, ticker, fx)
    units = (value / close_eur) if (np.isfinite(close_eur) and close_eur > 0) else float("nan")
    return {
        "ref": close,
        "stop": close * (1 - stop_frac),
        "target": close * (1 + stop_frac * cfg.target_rr),
        "stop_pct": stop_frac * 100,
        "target_pct": stop_frac * cfg.target_rr * 100,
        "value_eur": value,
        "units": units,
        "risk_eur": cfg.equity_eur * cfg.risk_per_trade,
        "max_days": rules.get("max_holding_days", 42),
    }


def overall_state(res: dict) -> tuple[str, str]:
    """Devuelve (estado, accion_recomendada)."""
    pos = res["position"]
    if pos and pos["critical"]:
        return "CRITICO", "VENTA (REVISAR / REDUCIR)"
    ratings = [(n, s["rating"]) for n, s in res["strategies"].items() if s["fired"]]
    if any(r == "FAVORABLE" for _, r in ratings):
        return "COMPRA", "COMPRA"
    if any(r == "NEUTRO" for _, r in ratings):
        return "COMPRA CON CAUTELA", "COMPRA (CAUTELA)"
    if pos and pos["recovery"]:
        return "RECUPERACION", "MANTENER"
    if any(r == "POCOS DATOS" for _, r in ratings):
        return "SEÑAL SIN DATOS", "ESPERAR"
    if any(r == "DESFAVORABLE" for _, r in ratings):
        return "SEÑAL SIN RESPALDO", "ESPERAR"
    if any(s["blocked"] for s in res["strategies"].values()):
        return "BLOQUEADA POR REGIMEN", "ESPERAR"
    return "ESPERAR", "ESPERAR"


def evaluate(ticker, meta, df, regime_series, regime_name, fx, cfg: AlertConfig) -> dict:
    kind = meta["kind"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    close = to_float(last["Close"])
    atr = to_float(last["ATR"])
    reg_full = align_regime(regime_series, df.index)
    regime_ok = bool(reg_full.iloc[-1])
    reg_close_info = regime_series.attrs.get("dist", float("nan"))

    res = {
        "ticker": ticker,
        "meta": meta,
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": close,
        "close_eur": price_to_eur(close, ticker, fx),
        "rsi": to_float(last["RSI"]),
        "rsi2": to_float(last["RSI2"]),
        "regime_ok": regime_ok,
        "regime_name": regime_name,
        "regime_dist": reg_close_info,
        "strategies": {},
        "alerts": [],
    }

    for name, rules in STRATEGIES.items():
        if kind not in rules["kinds"]:
            continue
        base_sig = raw_signal(df, rules)
        fired_raw = bool(base_sig.iloc[-1])
        fired = fired_raw and regime_ok
        trades = simulate_asset(df, reg_full, rules, kind, cfg)
        all_s = summarize(trades)
        cutoff = df.index[-1] - pd.DateOffset(years=cfg.recent_years)
        rec_s = summarize(trades[trades["exit_date"] >= cutoff]) if not trades.empty else summarize(None)
        rating = rate_history(all_s, rec_s, cfg)

        info = {
            "fired": fired,
            "blocked": fired_raw and not regime_ok,
            "rating": rating,
            "all": all_s,
            "recent": rec_s,
            "plan": None,
            "hint": "",
        }
        if fired:
            info["plan"] = trade_plan(close, atr, kind, rules, ticker, fx, cfg)
        elif fired_raw:
            info["hint"] = "señal tecnica presente, bloqueada por filtro de regimen"
        elif rules["mode"] == "breakout":
            level = float(df["High"].tail(55).max())
            info["hint"] = (
                f"ruptura si cierra > {level:.2f} ({(level / close - 1) * 100:+.1f}%), "
                f"con RSI {rules['rsi_min']}-{rules['rsi_max']} y precio > SMA200"
            )
        else:
            info["hint"] = f"RSI(2) actual {fmt(res['rsi2'], 1)} (dispara si <= {rules['rsi2_max']}) y precio > SMA200"
        res["strategies"][name] = info

    # --- Posicion existente
    pme_raw = meta.get("pme")
    crit_raw = meta.get("critical_dd_vs_pme_pct")
    res["position"] = None
    if pme_raw is not None and float(pme_raw) > 0 and crit_raw is not None:
        pme = float(pme_raw)
        crit = float(crit_raw)
        pnl = (close / pme - 1) * 100
        vol_ratio = to_float(last["VOL_RATIO_20"])
        vol_ok = pd.notna(vol_ratio) and vol_ratio >= cfg.min_vol_ratio_recovery
        rec = []
        for col in ("MA20", "SMA50"):
            pc, pm, cc, cm = to_float(prev["Close"]), to_float(prev[col]), close, to_float(last[col])
            if all(np.isfinite(v) for v in (pc, pm, cc, cm)) and pc <= pm and cc > cm and vol_ok:
                rec.append(f"cruce alcista {col} con volumen ({vol_ratio:.2f}x)")
        crit_price = pme * (1 + crit / 100)
        res["position"] = {
            "pme": pme,
            "pnl": pnl,
            "crit": crit,
            "critical": pnl <= crit,
            "dist_crit": ((close / crit_price - 1) * 100) if crit_price > 0 else float("nan"),
            "recovery": rec,
            "vol_ratio": vol_ratio,
        }

    res["state"], res["action"] = overall_state(res)
    return res


# =============================================================================
# INFORME
# =============================================================================
STATE_HELP = {
    "CRITICO": "has superado tu limite critico vs PME: revisa exposicion y tesis",
    "COMPRA": "señal activa y el historico del activo la respalda",
    "COMPRA CON CAUTELA": "señal activa, pero el historico del activo es mediocre o reciente en negativo",
    "RECUPERACION": "cruce alcista con volumen en una posicion que ya tienes",
    "SEÑAL SIN DATOS": "señal activa, pero hay pocas operaciones historicas para valorarla",
    "SEÑAL SIN RESPALDO": "señal activa, pero en este activo la estrategia HA PERDIDO historicamente: no actuar solo por esto",
    "BLOQUEADA POR REGIMEN": "habria señal, pero el mercado general esta bajo su SMA200: no se opera",
    "ESPERAR": "sin señales",
}


def print_asset(res: dict, cfg: AlertConfig) -> None:
    m = res["meta"]
    ccy = m["ccy"]
    eur_note = "" if ccy == "EUR" or not np.isfinite(res["close_eur"]) else f" ({res['close_eur']:.2f} EUR)"
    print(f"\n[{res['ticker']}] {m['name']} | cierre {res['date']} | {res['close']:.2f} {ccy}{eur_note}")
    reg = "SOBRE" if res["regime_ok"] else "BAJO"
    print(
        f"  Regimen: {res['regime_name']} {reg} su SMA200 ({fmt(res['regime_dist'], 1, True, '%')})"
        f" -> {'se puede operar' if res['regime_ok'] else 'NO se opera'}"
    )
    print(f"  RSI(14) {fmt(res['rsi'], 1)} | RSI(2) {fmt(res['rsi2'], 1)}")

    for name, s in res["strategies"].items():
        a, r = s["all"], s["recent"]
        hist = (
            f"{a['n']} ops, acierto {fmt(a['win'], 0, False, '%')}, Exp {fmt(a['exp'], 2, True)}R, "
            f"PF {fmt(a['pf'], 2)}, {fmt(a['days'], 0)}d medios"
            f" | ultimos {cfg.recent_years}a: {r['n']} ops, Exp {fmt(r['exp'], 2, True)}R"
        )
        tag = "SEÑAL ACTIVA" if s["fired"] else ("BLOQUEADA (regimen)" if s["blocked"] else "sin señal")
        print(f"  {name}: {tag}")
        print(f"      Historico en {res['ticker']}: {hist}  => {s['rating']}")
        if s["fired"]:
            p = s["plan"]
            print(f"      PLAN (entrada en la APERTURA de la proxima sesion, ref. {p['ref']:.2f} {ccy}):")
            print(f"        Stop {p['stop']:.2f} (-{p['stop_pct']:.1f}%) | Objetivo {p['target']:.2f} (+{p['target_pct']:.1f}%)")
            print(
                f"        Tamaño sugerido: {p['value_eur']:.0f} EUR (~{p['units']:.4g} uds), arriesgando {p['risk_eur']:.0f} EUR "
                f"sobre {cfg.equity_eur:.0f}"
            )
            print(
                f"        Gestion: al llegar a +1R sube el stop a breakeven y luego a {cfg.trail_atr:g} ATR bajo el maximo; "
                f"salida por tiempo a los {p['max_days']} dias"
            )
        elif s["hint"]:
            print(f"      Disparador: {s['hint']}")

    p = res["position"]
    if p:
        print(
            f"  Posicion: PME {p['pme']:.2f} {ccy} | P&L {p['pnl']:+.1f}% | limite critico {p['crit']:+.1f}% "
            f"(distancia {p['dist_crit']:+.1f}%)"
        )
        if p["recovery"]:
            print("  -> RECUPERACION TECNICA: " + " ; ".join(p["recovery"]))
        if p["critical"]:
            print("  -> LIMITE CRITICO SUPERADO")
        if any(s["fired"] for s in res["strategies"].values()):
            print("  Nota: ya tienes posicion; las señales del bot son para ENTRADAS nuevas, no para promediar a ciegas.")
    print(f"  ACCION RECOMENDADA: {res['action']}")
    print(f"  ESTADO: {res['state']} - {STATE_HELP[res['state']]}")


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 108)
    print("RESUMEN")
    print("=" * 108)
    print(
        f"{'Activo':<9}{'Cierre':>12}{'Regimen':>10}{'F_RUPTURA':>14}{'G_RSI2':>14}"
        f"{'P&L vs PME':>12}{'Accion':>22}  Estado"
    )
    print("-" * 108)
    for r in results:
        def cell(n):
            s = r["strategies"].get(n)
            if s is None:
                return "n/a"
            return "SEÑAL" if s["fired"] else ("bloq." if s["blocked"] else "-")
        pnl = fmt(r["position"]["pnl"], 1, True, "%") if r["position"] else "sin pos."
        print(
            f"{r['ticker']:<9}{r['close']:>9.2f} {r['meta']['ccy']:<2}{('ON' if r['regime_ok'] else 'OFF'):>9}"
            f"{cell('F_RUPTURA_55'):>14}{cell('G_RSI2_TENDENCIA'):>14}{pnl:>12}{r['action']:>22}  {r['state']}"
        )


# =============================================================================
# AVISOS (solo cuando cambia el estado o en la primera ejecucion si aplica)
# =============================================================================
def load_state(cfg: AlertConfig) -> dict:
    try:
        if not cfg.state_file.exists():
            return {}
        data = json.loads(cfg.state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _post_telegram_chunk(token: str, chat_id: str, text: str) -> None:
    payload = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if not parsed.get("ok"):
            raise RuntimeError(f"Respuesta Telegram no OK: {parsed}")


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return
    try:
        max_len = 4000
        lines = text.splitlines()
        chunk = ""
        for line in lines:
            candidate = f"{chunk}\n{line}" if chunk else line
            if len(candidate) > max_len:
                if chunk:
                    _post_telegram_chunk(token, chat, chunk)
                chunk = line[:max_len]
            else:
                chunk = candidate
        if chunk:
            _post_telegram_chunk(token, chat, chunk)
    except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
        print(f"(No se pudo enviar el aviso de Telegram: {e})")


def notify_changes(results: list[dict], cfg: AlertConfig) -> None:
    old = load_state(cfg)
    is_first_run = len(old) == 0
    new: dict[str, str] = {}
    msgs: list[str] = []

    for r in results:
        active_strats = ",".join(sorted(n for n, s in r["strategies"].items() if s["fired"]))
        current_key = f"{r['state']}|{r['action']}[{active_strats}]" if r["state"] != "ESPERAR" else "ESPERAR"
        new[r["ticker"]] = current_key

        prev_key = old.get(r["ticker"])
        should_notify = (
            r["state"] != "ESPERAR"
            and ((prev_key is not None and current_key != prev_key) or (prev_key is None and is_first_run and cfg.notify_on_first_run))
        )
        if should_notify:
            extra = f" ({active_strats})" if active_strats else ""
            msgs.append(
                f"{r['ticker']} [{r['action']}]: {r['state']}{extra} | cierre {r['date']} @ {r['close']:.2f} {r['meta']['ccy']}"
            )

    cfg.state_file.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")

    new_file = not cfg.log_file.exists()
    with cfg.log_file.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run_utc", "ticker", "bar_date", "close", "state", "action"])
        for r in results:
            w.writerow([
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                r["ticker"],
                r["date"],
                round(r["close"], 4),
                r["state"],
                r["action"],
            ])

    if msgs:
        print("\nAVISOS NUEVOS:")
        for m in msgs:
            print("  *", m)
        send_telegram("ALERT HUNTER\n" + "\n".join(msgs))


# =============================================================================
# MAIN
# =============================================================================
def run(cfg: AlertConfig = AlertConfig()) -> None:
    print(f"=== ALERT HUNTER 2.0 - {datetime.now().strftime('%Y-%m-%d %H:%M')} ===")
    print("Estrategias: " + " | ".join(f"{n} ({BACKTEST_REF[n]})" for n in STRATEGIES))
    print("Las señales usan el ULTIMO CIERRE COMPLETO; la entrada seria en la apertura siguiente.")

    try:
        fx_df = download_clean("EURUSD=X", "10d", kind="equity", drop_open_bar=False, retries=cfg.download_retries)
        fx = to_float(fx_df["Close"].iloc[-1])
        spy_df = download_clean(cfg.regime_ticker, cfg.history_period, kind="equity", retries=cfg.download_retries)
        spy = spy_df["Close"]
    except Exception as e:
        print(f"ERROR CRITICO descargando FX/regimen: {e}")
        sys.exit(1)

    print(f"EUR/USD: {fmt(fx, 4)}")
    equity_regime = build_regime(spy, cfg.regime_sma)

    raw_cache: dict[str, pd.DataFrame] = {}
    crypto_regime_series: pd.Series | None = None
    try:
        crypto_kind = WATCHLIST.get(cfg.crypto_regime_ticker, {}).get("kind", "crypto")
        cr_df = download_clean(
            cfg.crypto_regime_ticker, cfg.history_period, kind=crypto_kind, retries=cfg.download_retries
        )
        raw_cache[cfg.crypto_regime_ticker] = cr_df
        if len(cr_df) >= 200:
            crypto_regime_series = build_regime(cr_df["Close"], cfg.regime_sma)
    except Exception as e:
        print(f"AVISO descargando regimen cripto ({cfg.crypto_regime_ticker}): {e}")

    results, errors = [], []
    for ticker, meta in WATCHLIST.items():
        try:
            if ticker not in raw_cache:
                raw_cache[ticker] = download_clean(
                    ticker, cfg.history_period, meta["kind"], retries=cfg.download_retries
                )
            raw = raw_cache[ticker]
            if len(raw) < 260:
                raise ValueError(f"historial insuficiente ({len(raw)} barras)")
            df = prepare_indicators(raw)

            if meta["kind"] == "crypto":
                if crypto_regime_series is None:
                    raise ValueError(f"sin datos para regimen cripto {cfg.crypto_regime_ticker}")
                reg, rname = crypto_regime_series, cfg.crypto_regime_ticker
            else:
                reg, rname = equity_regime, cfg.regime_ticker

            res = evaluate(ticker, meta, df, reg, rname, fx, cfg)
            results.append(res)
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")

    if results:
        print_summary(results)
        for r in results:
            print_asset(r, cfg)
        notify_changes(results, cfg)

    for e in errors:
        print(f"\n[ERROR] {e}")

    print("\nAviso: herramienta de apoyo basada en datos historicos; no es asesoramiento financiero ni garantiza resultados.")


if __name__ == "__main__":
    run()
