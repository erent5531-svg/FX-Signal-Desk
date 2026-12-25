"""Widely used strategies added on top of the base set. None is proven profitable: backtest before use.
All use only data up to the signal bar, enter at market with an ATR stop and a fixed reward-to-risk."""
from __future__ import annotations

import numpy as np

from ..indicators import atr, ema
from ..regime import RANGING
from .base import Strategy


class _Atr(Strategy):
    style = "intraday"
    PRESETS = {
        "swing": dict(interval="4h", rr=2.0, stop=2.0, cooldown=6),
        "scalp": dict(interval="15m", rr=1.8, stop=1.5, cooldown=8),
    }
    why = ""

    def sides(self, df, a, reg):
        """Array of +1 / -1 / 0 per bar."""
        raise NotImplementedError

    def generate(self, df, symbol):
        p = self.preset
        a, sess, reg = self.context(df)
        side = self.sides(df, a, reg)
        c = df["close"].to_numpy()
        out, last = [], -10**9
        for i in range(210, len(df)):
            s = int(side[i])
            if not s or i - last <= p["cooldown"] or np.isnan(a[i]):
                continue
            sig = self.make(df, i, symbol, s, c[i], c[i] - s * p["stop"] * a[i], a=a, sess=sess, reg=reg,
                            rr=p["rr"], reason=self.why)
            if sig:
                out.append(sig)
                last = i
        return out


def _cross(x, y):
    d = np.sign(np.asarray(x - y, dtype=float))
    prev = np.roll(d, 1)
    prev[0] = 0
    return np.where((d > 0) & (prev <= 0), 1, np.where((d < 0) & (prev >= 0), -1, 0))


class Supertrend(_Atr):
    name, label, family = "supertrend", "Supertrend (10, 3)", "trend"
    summary = why = "Supertrend flips direction, confirmed by the 200 EMA."

    def sides(self, df, a, reg):
        h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
        a10 = atr(df, 10).to_numpy()
        up, dn = (h + l) / 2 + 3 * a10, (h + l) / 2 - 3 * a10
        d = np.ones(len(c))
        for i in range(1, len(c)):
            if c[i - 1] <= up[i - 1]:
                up[i] = min(up[i], up[i - 1])
            if c[i - 1] >= dn[i - 1]:
                dn[i] = max(dn[i], dn[i - 1])
            d[i] = 1 if c[i] > up[i - 1] else -1 if c[i] < dn[i - 1] else d[i - 1]
        flip = np.where(d != np.roll(d, 1), d, 0)
        e = ema(df["close"], 200).to_numpy()
        return np.where(flip * (c - e) > 0, flip, 0)


class MacdTrend(_Atr):
    name, label, family = "macd200", "MACD + 200 EMA", "trend"
    summary = why = "MACD signal cross below zero in an uptrend (above zero in a downtrend)."

    def sides(self, df, a, reg):
        c = df["close"]
        m = ema(c, 12) - ema(c, 26)
        x = _cross(m, ema(m, 9))
        e, mv, cv = ema(c, 200).to_numpy(), m.to_numpy(), c.to_numpy()
        ok = ((x == 1) & (cv > e) & (mv < 0)) | ((x == -1) & (cv < e) & (mv > 0))
        return np.where(ok, x, 0)


class Ichimoku(_Atr):
    name, label, family = "ichimoku", "Ichimoku TK cross", "trend"
    summary = why = "Tenkan / Kijun cross with price on the matching side of the cloud."

    def sides(self, df, a, reg):
        def mid(n):
            return (df["high"].rolling(n).max() + df["low"].rolling(n).min()) / 2
        t, k = mid(9), mid(26)
        sa, sb = ((t + k) / 2).shift(26), mid(52).shift(26)
        x = _cross(t, k)
        c = df["close"].to_numpy()
        top, bot = np.fmax(sa, sb).to_numpy(), np.fmin(sa, sb).to_numpy()
        return np.where(((x == 1) & (c > top)) | ((x == -1) & (c < bot)), x, 0)


class Keltner(_Atr):
    name, label, family = "keltner", "Keltner breakout", "breakout"
    summary = why = "Close breaks out of the Keltner channel (EMA20 +/- 2 ATR) in a non-ranging market."

    def sides(self, df, a, reg):
        c = df["close"].to_numpy()
        e = ema(df["close"], 20).to_numpy()
        pos = np.where(c > e + 2 * a, 1, np.where(c < e - 2 * a, -1, 0))
        return np.where((pos != np.roll(pos, 1)) & (reg != RANGING), pos, 0)


class RsiDivergence(_Atr):
    name, label, family = "rsidiv", "RSI divergence", "mean_reversion"
    summary = why = "Price makes a new 20-bar extreme but RSI(14) does not, then the candle turns."

    def sides(self, df, a, reg):
        c = df["close"]
        d = c.diff()
        up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        lo, hi = c <= c.rolling(20).min(), c >= c.rolling(20).max()
        bull = lo.shift(1, fill_value=False) & (r.shift(1) > r.shift(2).rolling(18).min() + 3) & (c > df["open"])
        bear = hi.shift(1, fill_value=False) & (r.shift(1) < r.shift(2).rolling(18).max() - 3) & (c < df["open"])
        return np.where(bull, 1, np.where(bear, -1, 0))
