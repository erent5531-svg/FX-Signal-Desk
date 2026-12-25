"""Forward signal journal: records new signals, resolves them later, keeps a daily backup and a weekly summary."""
from __future__ import annotations

import datetime as dt
import os
import shutil

import pandas as pd

from .news import fetch_news
from .strategies import STRATEGIES
from .trading.config import DEMO
from .trading.filters import news_block

PATH = "journal/signals.csv"
COLS = "time,symbol,tf,strategy,side,entry,sl,tp,rr,kind,expiry,status,r,news,corr".split(",")
TFS = {"15m": "scalp", "4h": "swing"}


def load() -> pd.DataFrame:
    return pd.read_csv(PATH) if os.path.exists(PATH) else pd.DataFrame(columns=COLS)


def resolve(row, df):
    """(status, R). Stop is checked before target on the same candle (the conservative choice)."""
    after = df[df.index > pd.Timestamp(row["time"])]
    filled = row["kind"] == "market"
    for i, (_, k) in enumerate(after.iterrows()):
        if not filled:
            if k["low"] <= row["entry"] <= k["high"]:
                filled = True
            elif i + 1 >= row["expiry"]:
                return "nofill", 0.0
            else:
                continue
        if (k["low"] <= row["sl"]) if row["side"] > 0 else (k["high"] >= row["sl"]):
            return "sl", -1.0
        if (k["high"] >= row["tp"]) if row["side"] > 0 else (k["low"] <= row["tp"]):
            return "tp", float(row["rr"])
    return "open", 0.0


def correlated(rows, symbol) -> bool:
    groups = DEMO["risk"]["correlation_groups"]
    peers = {s for g in groups if symbol in g for s in g} | {symbol}
    return any(x["status"] == "open" and x["symbol"] in peers for x in rows)


def stats(j: pd.DataFrame) -> list[dict]:
    done = j[j["status"].isin(["tp", "sl"])]
    return [dict(strategy=k, n=len(g), win=round(100 * (g["status"] == "tp").mean()), r=round(float(g["r"].sum()), 2))
            for k, g in done.groupby("strategy")]


def extra() -> dict:
    j = load()
    opened = j[j["status"] == "open"].tail(30).fillna("")
    return dict(stats=stats(j), open=opened.to_dict("records"))


def run(frames=None, events=None, now=None, symbols=None):
    from .dashboard import DEFAULT_SYMBOLS
    from .data import fetch_many

    now = now or pd.Timestamp.now(tz="UTC")
    symbols = symbols or DEFAULT_SYMBOLS
    frames = frames or {tf: fetch_many(symbols, tf) for tf in TFS}
    events = fetch_news().get("events", []) if events is None else events
    rows = load().to_dict("records")
    seen = {(x["symbol"], x["tf"], x["strategy"], x["time"]) for x in rows}
    for tf, mode in TFS.items():
        for sym, full in frames.get(tf, {}).items():
            df = full.iloc[:-1].tail(700)  # drop the candle that is still forming
            if len(df) < 250:
                continue
            for x in rows:
                if x["symbol"] == sym and x["tf"] == tf and x["status"] == "open":
                    x["status"], x["r"] = resolve(x, df)
            for name, cls in STRATEGIES.items():
                if mode not in cls.PRESETS:
                    continue
                try:
                    sigs = cls(mode).generate(df, sym)
                except Exception as e:
                    print(f"[journal] {sym} {name}: {e}")
                    continue
                for s in sigs:
                    t = pd.Timestamp(s.time)
                    t = t.tz_localize("UTC") if t.tzinfo is None else t
                    key = (sym, tf, name, t.isoformat())
                    if t < now - pd.Timedelta(hours=24) or key in seen:
                        continue
                    row = dict(time=key[3], symbol=sym, tf=tf, strategy=name, side=s.side, entry=s.entry, sl=s.sl,
                               tp=s.tp, rr=s.rr, kind=s.entry_type, expiry=s.expiry,
                               news=int(bool(news_block(events, sym, t, DEMO))), corr=int(correlated(rows, sym)))
                    row["status"], row["r"] = resolve(row, df)
                    rows.append(row)
                    seen.add(key)
    j = pd.DataFrame(rows, columns=COLS)
    os.makedirs("journal/backup", exist_ok=True)
    j.to_csv(PATH, index=False)
    shutil.copy(PATH, f"journal/backup/{now:%Y-%m-%d}.csv")
    weekly(j, now)
    return j


def weekly(j, now):
    y, w, _ = (now - dt.timedelta(days=7)).isocalendar()
    tag, mark = f"{y}-W{w:02d}", "journal/last_week.txt"
    if os.path.exists(mark) and open(mark).read() == tag:
        return
    t = pd.to_datetime(j["time"], utc=True, format="ISO8601")
    iso = t.dt.isocalendar()
    week = j[(iso["year"] == y) & (iso["week"] == w)]
    if week.empty:
        return
    lines = [f"Haftalık özet {tag}"] + [f"{s['strategy']}: {s['n']} sinyal, %{s['win']} başarı, {s['r']:+}R"
                                        for s in stats(week)]
    text = "\n".join(lines)
    open("journal/weekly.md", "w").write(text)
    open(mark, "w").write(tag)
    try:
        from .notify import send
        send(text)
    except Exception as e:
        print(f"[journal] telegram: {e}")


if __name__ == "__main__":
    run()
