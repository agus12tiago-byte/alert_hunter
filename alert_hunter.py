import csv
from datetime import datetime
import json
import os
from pathlib import Path
from urllib import error, request

import numpy as np
import pandas as pd
import yfinance as yf

from backtest_v17 import calculate_rsi, normalize_index, price_to_eur

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "alert_state.json"
HISTORY_CSV = BASE_DIR / "alerts_history.csv"

CSV_COLUMNS = [
    "checked_at",
    "close_date",
    "ticker",
    "currency",
    "fx_eur_usd",
    "close_local",
    "close_eur",
    "pme_local",
    "pme_eur",
    "pnl_pct",
    "crit_pct",
    "dist_crit_pct",
    "rsi_14",
    "chg_1d_pct",
    "chg_5d_pct",
    "dd_252_pct",
    "dist_sma50_pct",
    "dist_sma200_pct",
    "vol_ratio_20",
    "benchmark",
    "benchmark_regime",
    "forward_pe",
    "rev_growth_pct",
    "op_margin_pct",
    "status",
    "recovery_alerts",
    "critical_alerts",
    "suggestions",
]

MY_POSITIONS = {
    "RHM.DE": {
        "currency": "EUR",
        "pme": 1070.0,
        "critical_dd_vs_pme_pct": -30.0,
        "min_vol_ratio_recovery": 0.80,
        "benchmark": "^STOXX50E",
    },
    "RDDT": {
        "currency": "USD",
        "pme": 95.0,
        "critical_dd_vs_pme_pct": -22.0,
        "min_vol_ratio_recovery": 0.80,
        "benchmark": "^GSPC",
    },
    "NFLX": {
        "currency": "USD",
        "pme": 70.0,
        "critical_dd_vs_pme_pct": -25.0,
        "min_vol_ratio_recovery": 0.80,
        "benchmark": "^GSPC",
    },
}


def to_float(val) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, pd.Series):
        if val.empty:
            return float("nan")
        val = val.iloc[-1]
    try:
        out = float(np.asarray(val).item())
        return out if np.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def fmt_num(val: float, decimals: int = 2) -> str:
    if pd.isna(val) or not np.isfinite(val):
        return ""
    return f"{val:.{decimals}f}"


def download_clean(symbol: str, period: str, required_cols: list[str]) -> pd.DataFrame:
    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
        timeout=15,
    )
    if df is None or df.empty:
        raise ValueError(f"Sin datos para {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas {missing} en {symbol}")
    return normalize_index(df[required_cols].dropna())


def fetch_fundamentals(symbol: str) -> dict:
    try:
        raw_info = yf.Ticker(symbol).info or {}
        rev_g = to_float(raw_info.get("revenueGrowth"))
        op_m = to_float(raw_info.get("operatingMargins"))
        return {
            "forward_pe": to_float(raw_info.get("forwardPE")),
            "rev_growth_pct": rev_g * 100.0 if pd.notna(rev_g) else float("nan"),
            "op_margin_pct": op_m * 100.0 if pd.notna(op_m) else float("nan"),
        }
    except Exception:
        return {
            "forward_pe": float("nan"),
            "rev_growth_pct": float("nan"),
            "op_margin_pct": float("nan"),
        }


def fetch_benchmark_regime(bench_symbol: str) -> dict:
    try:
        df = download_clean(bench_symbol, period="1y", required_cols=["Close"])
        close = df["Close"]
        sma50 = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()

        last_px = to_float(close.iloc[-1])
        last_50 = to_float(sma50.iloc[-1])
        last_200 = to_float(sma200.iloc[-1])

        diff50 = (last_px / last_50 - 1.0) * 100.0 if pd.notna(last_50) and last_50 > 0 else float("nan")
        diff200 = (last_px / last_200 - 1.0) * 100.0 if pd.notna(last_200) and last_200 > 0 else float("nan")

        if pd.notna(diff50) and pd.notna(diff200):
            if diff50 < 0 and diff200 < 0:
                regime = "BAJISTA (<SMA50 y <SMA200)"
            elif diff50 >= 0 and diff200 >= 0:
                regime = "ALCISTA (>SMA50 y >SMA200)"
            else:
                regime = "MIXTO / TRANSICION"
        elif pd.notna(diff50):
            regime = "BAJISTA (<SMA50)" if diff50 < 0 else "ALCISTA (>SMA50)"
        else:
            regime = "N/D"

        return {
            "symbol": bench_symbol,
            "regime": regime,
            "diff_sma50": diff50,
            "diff_sma200": diff200,
        }
    except Exception:
        return {
            "symbol": bench_symbol,
            "regime": "N/D",
            "diff_sma50": float("nan"),
            "diff_sma200": float("nan"),
        }


def prepare_enriched_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    out["MA20"] = close.rolling(20).mean()
    out["SMA50"] = close.rolling(50).mean()
    out["SMA200"] = close.rolling(200).mean()
    out["RSI"] = calculate_rsi(close)
    out["HIGH_252"] = out["High"].rolling(252, min_periods=200).max()
    out["DRAWDOWN_252"] = (close / out["HIGH_252"] - 1) * 100
    out["WEEKLY_CHANGE"] = (close / close.shift(5) - 1) * 100
    out["DAILY_CHANGE"] = (close / close.shift(1) - 1) * 100
    if "Volume" in out.columns:
        vol_avg20 = out["Volume"].rolling(20).mean()
        out["VOL_RATIO_20"] = out["Volume"] / vol_avg20.replace(0, np.nan)
    else:
        out["VOL_RATIO_20"] = np.nan
    return out


def pct_diff(a: float, b: float) -> float:
    if pd.isna(a) or pd.isna(b) or b == 0:
        return float("nan")
    return (a / b - 1.0) * 100.0


def crossed_above(prev_df: pd.DataFrame, curr_row: pd.Series, ma_col: str) -> bool:
    if prev_df.empty:
        return False
    prev_row = prev_df.iloc[-1]
    prev_c = to_float(prev_row["Close"])
    prev_ma = to_float(prev_row[ma_col])
    curr_c = to_float(curr_row["Close"])
    curr_ma = to_float(curr_row[ma_col])
    if any(pd.isna(x) for x in (prev_c, prev_ma, curr_c, curr_ma)):
        return False
    return (prev_c <= prev_ma) and (curr_c > curr_ma)


def build_suggestions(info: dict) -> list[str]:
    sug = []
    regime = info["bench"]["regime"]
    vol = info["vol_ratio"]
    pnl = info["pnl_pct"]
    has_recovery = bool(info["recovery_alerts"])
    has_critical = bool(info["critical_alerts"])

    if has_critical:
        sug.append("Superado limite critico de tolerancia vs PME: revisar exposicion y tesis de espera.")
    elif has_recovery:
        if "BAJISTA" in regime:
            sug.append("Cruce alcista con volumen en indice bajista: confirmar si sostiene o es rebote previo a resistencia.")
        else:
            sug.append("Senal de recuperacion tecnica con volumen: evaluar seguimiento de tendencia o tramo gradual.")
    else:
        if pd.notna(pnl) and pnl < 0:
            sug.append("Modo espera: sin cruce alcista con volumen ni limite critico superado; evitar promediar a ciegas.")
        else:
            sug.append("Modo espera: sin senales de recuperacion ni alertas criticas en el ultimo cierre.")

    if pd.notna(vol) and vol < 0.5:
        sug.append("Nota: volumen de la ultima sesion por debajo de 0.5x.")
    return sug


def evaluate_ticker(ticker: str, pos: dict, df: pd.DataFrame, fx_rate: float, bench_cache: dict) -> dict:
    row = df.iloc[-1]
    prev_df = df.iloc[:-1]
    last_date = df.index[-1].strftime("%Y-%m-%d")

    close_local = to_float(row["Close"])
    close_eur = price_to_eur(close_local, ticker, fx_rate)
    pme_local = float(pos["pme"])
    pme_eur = price_to_eur(pme_local, ticker, fx_rate)
    pnl_pct = pct_diff(close_local, pme_local)

    sma50 = to_float(row["SMA50"])
    sma200 = to_float(row["SMA200"])
    rsi = to_float(row["RSI"])
    dd252 = to_float(row["DRAWDOWN_252"])
    chg_1d = to_float(row["DAILY_CHANGE"])
    chg_5d = to_float(row["WEEKLY_CHANGE"])
    vol_ratio = to_float(row["VOL_RATIO_20"])

    dist_sma50 = pct_diff(close_local, sma50)
    dist_sma200 = pct_diff(close_local, sma200)
    crit_pct = float(pos["critical_dd_vs_pme_pct"])
    crit_level_local = pme_local * (1.0 + crit_pct / 100.0)
    dist_crit = pct_diff(close_local, crit_level_local)

    bench_sym = pos["benchmark"]
    if bench_sym not in bench_cache:
        bench_cache[bench_sym] = fetch_benchmark_regime(bench_sym)
    bench = bench_cache[bench_sym]
    fund = fetch_fundamentals(ticker)

    min_vol_rec = float(pos.get("min_vol_ratio_recovery", 0.80))
    vol_ok = pd.notna(vol_ratio) and vol_ratio >= min_vol_rec

    recovery_alerts = []
    if crossed_above(prev_df, row, "MA20") and vol_ok:
        recovery_alerts.append(f"Cruce alcista MA20 con volumen ({vol_ratio:.2f}x >= {min_vol_rec:.2f}x)")
    if crossed_above(prev_df, row, "SMA50") and vol_ok:
        recovery_alerts.append(f"Cruce alcista SMA50 con volumen ({vol_ratio:.2f}x >= {min_vol_rec:.2f}x)")

    critical_alerts = []
    if pd.notna(pnl_pct) and pnl_pct <= crit_pct:
        critical_alerts.append(
            f"Limite critico vs PME superado ({pnl_pct:+.1f}% vs umbral {crit_pct:+.1f}%)"
        )

    res = {
        "ticker": ticker,
        "date": last_date,
        "currency": pos["currency"],
        "close_local": close_local,
        "close_eur": close_eur,
        "pme_local": pme_local,
        "pme_eur": pme_eur,
        "pnl_pct": pnl_pct,
        "crit_pct": crit_pct,
        "dist_crit": dist_crit,
        "rsi": rsi,
        "dd252": dd252,
        "chg_1d": chg_1d,
        "chg_5d": chg_5d,
        "dist_sma50": dist_sma50,
        "dist_sma200": dist_sma200,
        "vol_ratio": vol_ratio,
        "fund": fund,
        "bench": bench,
        "recovery_alerts": recovery_alerts,
        "critical_alerts": critical_alerts,
    }
    res["suggestions"] = build_suggestions(res)
    return res


def append_history_csv(results: list[dict], checked_at: str, fx_rate: float) -> None:
    if not results:
        return
    file_exists = HISTORY_CSV.exists() and HISTORY_CSV.stat().st_size > 0
    try:
        with HISTORY_CSV.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if not file_exists:
                writer.writeheader()

            for info in results:
                has_rec = bool(info["recovery_alerts"])
                has_crit = bool(info["critical_alerts"])
                if has_rec and has_crit:
                    status = "RECUPERACION_Y_LIMITE_CRITICO"
                elif has_crit:
                    status = "LIMITE_CRITICO"
                elif has_rec:
                    status = "RECUPERACION_TECNICA"
                else:
                    status = "ESPERA_ACTIVA"

                writer.writerow(
                    {
                        "checked_at": checked_at,
                        "close_date": info["date"],
                        "ticker": info["ticker"],
                        "currency": info["currency"],
                        "fx_eur_usd": fmt_num(fx_rate, 4),
                        "close_local": fmt_num(info["close_local"], 2),
                        "close_eur": fmt_num(info["close_eur"], 2),
                        "pme_local": fmt_num(info["pme_local"], 2),
                        "pme_eur": fmt_num(info["pme_eur"], 2),
                        "pnl_pct": fmt_num(info["pnl_pct"], 2),
                        "crit_pct": fmt_num(info["crit_pct"], 2),
                        "dist_crit_pct": fmt_num(info["dist_crit"], 2),
                        "rsi_14": fmt_num(info["rsi"], 2),
                        "chg_1d_pct": fmt_num(info["chg_1d"], 2),
                        "chg_5d_pct": fmt_num(info["chg_5d"], 2),
                        "dd_252_pct": fmt_num(info["dd252"], 2),
                        "dist_sma50_pct": fmt_num(info["dist_sma50"], 2),
                        "dist_sma200_pct": fmt_num(info["dist_sma200"], 2),
                        "vol_ratio_20": fmt_num(info["vol_ratio"], 2),
                        "benchmark": info["bench"]["symbol"],
                        "benchmark_regime": info["bench"]["regime"],
                        "forward_pe": fmt_num(info["fund"]["forward_pe"], 2),
                        "rev_growth_pct": fmt_num(info["fund"]["rev_growth_pct"], 2),
                        "op_margin_pct": fmt_num(info["fund"]["op_margin_pct"], 2),
                        "status": status,
                        "recovery_alerts": " | ".join(info["recovery_alerts"]),
                        "critical_alerts": " | ".join(info["critical_alerts"]),
                        "suggestions": " | ".join(info["suggestions"]),
                    }
                )
        print(f"\n[Historial] Guardadas {len(results)} filas en {HISTORY_CSV.name}.")
    except Exception as exc:
        print(f"\n[Historial] Error al escribir {HISTORY_CSV.name}: {exc}")


def load_alert_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_alert_state(state: dict) -> None:
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"\n[Estado] No se pudo guardar {STATE_FILE.name}: {exc}")


def filter_new_alerts(triggered_items: list[dict], state: dict) -> tuple[list[dict], dict]:
    updated_state = dict(state)
    new_items = []

    for info in triggered_items:
        ticker = info["ticker"]
        bar_date = info["date"]
        alerts_list = sorted(info["recovery_alerts"] + info["critical_alerts"])
        signature = f"{bar_date}|" + "||".join(alerts_list)

        if updated_state.get(ticker) != signature:
            new_items.append(info)
            updated_state[ticker] = signature

    return new_items, updated_state


def format_telegram_message(triggered_items: list[dict]) -> str:
    lines = [f"ALERT HUNTER - {datetime.now().strftime('%Y-%m-%d %H:%M')}"]
    for info in triggered_items:
        ccy = info["currency"]
        vol_str = f"{info['vol_ratio']:.2f}x" if pd.notna(info["vol_ratio"]) else "N/D"
        lines.append(
            f"\n[{info['ticker']}] Cierre {info['date']}: {info['close_local']:.2f} {ccy} "
            f"({info['close_eur']:.2f} EUR) | P&L PME: {info['pnl_pct']:+.1f}% | "
            f"RSI: {info['rsi']:.1f} | Vol: {vol_str}"
        )
        lines.append(f"Indice ({info['bench']['symbol']}): {info['bench']['regime']}")
        for r in info["recovery_alerts"]:
            lines.append(f"RECUPERACION TECNICA: {r}")
        for c in info["critical_alerts"]:
            lines.append(f"LIMITE CRITICO: {c}")
        lines.append("Sugerencia: " + " ".join(info["suggestions"]))
    return "\n".join(lines)


def send_telegram_alert(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("\n[Telegram] Omitido: define TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en el entorno.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=15) as resp:
            ok = 200 <= resp.status < 300
            print(f"\n[Telegram] Enviado (HTTP {resp.status})." if ok else f"\n[Telegram] Respuesta HTTP {resp.status}.")
            return ok
    except error.URLError as exc:
        print(f"\n[Telegram] Error de red al enviar alerta: {exc}")
        return False


def print_report(info: dict) -> None:
    ccy = info["currency"]
    b = info["bench"]
    d50 = f"{b['diff_sma50']:+.1f}%" if pd.notna(b["diff_sma50"]) else "N/D"
    d200 = f"{b['diff_sma200']:+.1f}%" if pd.notna(b["diff_sma200"]) else "N/D"

    fpe = f"{info['fund']['forward_pe']:.1f}x" if pd.notna(info["fund"]["forward_pe"]) else "N/D"
    rev_g = f"{info['fund']['rev_growth_pct']:+.1f}%" if pd.notna(info["fund"]["rev_growth_pct"]) else "N/D"
    op_m = f"{info['fund']['op_margin_pct']:.1f}%" if pd.notna(info["fund"]["op_margin_pct"]) else "N/D"
    vol_str = f"{info['vol_ratio']:.2f}x" if pd.notna(info["vol_ratio"]) else "N/D"

    print(f"\n[{info['ticker']}] Fecha cierre: {info['date']}")
    print(f"  Indice ({b['symbol']}): {b['regime']} | vs SMA50: {d50} | vs SMA200: {d200}")
    print(
        f"  Precio: {info['close_local']:.2f} {ccy} ({info['close_eur']:.2f} EUR) | "
        f"PME: {info['pme_local']:.2f} {ccy} ({info['pme_eur']:.2f} EUR) | "
        f"P&L vs PME: {info['pnl_pct']:+.1f}%"
    )
    print(
        f"  RSI(14): {info['rsi']:.1f} | Var 1d: {info['chg_1d']:+.1f}% | "
        f"Var 5d: {info['chg_5d']:+.1f}% | DD 252d: {info['dd252']:+.1f}%"
    )
    print(
        f"  Dist SMA50: {info['dist_sma50']:+.1f}% | Dist SMA200: {info['dist_sma200']:+.1f}% | "
        f"Umbral critico: {info['crit_pct']:+.1f}% (dist {info['dist_crit']:+.1f}%) | Vol/MA20: {vol_str}"
    )
    print(f"  Fundamentales: PER fwd {fpe} | Crec. ingresos {rev_g} | Margen op. {op_m}")

    if info["recovery_alerts"]:
        print("  -> RECUPERACION TECNICA:", " ; ".join(info["recovery_alerts"]))
    if info["critical_alerts"]:
        print("  -> LIMITE CRITICO:", " ; ".join(info["critical_alerts"]))
    if not info["recovery_alerts"] and not info["critical_alerts"]:
        print("  -> ESPERA ACTIVA: sin cruce alcista con volumen ni limite critico superado.")
    print("  -> SUGERENCIA:", " ".join(info["suggestions"]))


def check_portfolio_alerts() -> None:
    checked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== ALERT HUNTER (MODO ESPERA Y RECUPERACION) - {checked_at} ===")
    fx_df = download_clean("EURUSD=X", period="10d", required_cols=["Close"])
    fx_rate = to_float(fx_df["Close"].iloc[-1])
    print(f"EUR/USD de referencia: {fx_rate:.4f}")

    bench_cache: dict[str, dict] = {}
    evaluated_results: list[dict] = []
    triggered_items: list[dict] = []

    for ticker, pos in MY_POSITIONS.items():
        try:
            raw = download_clean(
                ticker, period="1y", required_cols=["Open", "High", "Low", "Close", "Volume"]
            )
            df = prepare_enriched_indicators(raw)
            info = evaluate_ticker(ticker, pos, df, fx_rate, bench_cache)
            print_report(info)
            evaluated_results.append(info)
            if info["recovery_alerts"] or info["critical_alerts"]:
                triggered_items.append(info)
        except Exception as exc:
            print(f"\n[{ticker}] Error al evaluar: {exc}")

    append_history_csv(evaluated_results, checked_at, fx_rate)

    if not triggered_items:
        print("\n[Telegram] No se envia mensaje: sin alertas de RECUPERACION TECNICA ni LIMITE CRITICO.")
        return

    state = load_alert_state()
    new_items, updated_state = filter_new_alerts(triggered_items, state)

    if not new_items:
        print("\n[Telegram] No se envia mensaje: alertas ya notificadas para esta fecha de cierre.")
        return

    msg = format_telegram_message(new_items)
    if send_telegram_alert(msg):
        save_alert_state(updated_state)


if __name__ == "__main__":
    check_portfolio_alerts()
