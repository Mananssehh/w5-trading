"""Real-time data from a Charles Schwab account (free with the account):

  * every change in the SPY / QQQ quote and last trade  -> order flow, each
    trade marked as a buy (at the ask) or a sell (at the bid)
  * the order book, several price levels deep           -> who has more size waiting
  * /ES and /NQ futures, live                           -> futures moves and futures order flow

It runs in the background while the bot runs and only supplies data. The bot
still trades through Alpaca: nothing here can place an order at Schwab.

Setup (once): see "Schwab data" in README.md. Then every 7 days:
    python schwab_login.py
because Schwab makes you sign in again in the browser once a week.
"""
import asyncio
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Optional

import pandas as pd

log = logging.getLogger("bot")
NY = "America/New_York"
TOKEN_FILE = "schwab_token.json"
CALLBACK_URL = "https://127.0.0.1:8182"
FUTURES = {"SPY": "/ES", "SPX": "/ES", "XSP": "/ES", "QQQ": "/NQ"}
BOOK = {"SPY": "nyse", "QQQ": "nasdaq"}          # where each ETF is listed decides which book feed carries it
TOKEN_DAYS = 7.0


def keys() -> tuple:
    return os.environ.get("SCHWAB_APP_KEY", ""), os.environ.get("SCHWAB_APP_SECRET", "")


def token_age_days(path: str = TOKEN_FILE) -> Optional[float]:
    """Days since the last browser sign-in, or None if there is no token."""
    try:
        with open(path) as f:
            return (time.time() - float(json.load(f)["creation_timestamp"])) / 86400
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ready() -> Optional[str]:
    """None if the feed can start, otherwise what is missing (in plain words)."""
    import importlib.util
    if importlib.util.find_spec("schwab") is None:
        return 'the Schwab library is not installed. Run: pip install "schwab-py<2.0"'
    if not all(keys()):
        return "SCHWAB_APP_KEY and SCHWAB_APP_SECRET are not set"
    age = token_age_days()
    if age is None:
        return "not signed in to Schwab yet. Run: python schwab_login.py"
    if age >= TOKEN_DAYS:
        return "the weekly Schwab sign-in has expired. Run: python schwab_login.py"
    return None


class SchwabFeed:
    def __init__(self, symbols: list):
        self.symbols = [s for s in symbols if s not in ("SPX", "XSP", "NDX")]     # indexes have no trades of their own
        self.futures = sorted({FUTURES[s] for s in symbols if s in FUTURES})
        self.lock = threading.Lock()
        self.state = {}                                   # symbol -> latest known fields (the stream only sends changes)
        self.trades = {s: deque(maxlen=200000) for s in self.symbols + self.futures}    # (time, price, size, side)
        self.books = {}                                   # symbol -> (time, bid sizes by level, ask sizes by level)
        self.last_msg = 0.0
        self.error = ""
        self.thread = None

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self.thread = threading.Thread(target=self._thread, name="schwab-feed", daemon=True)
        self.thread.start()

    def _thread(self) -> None:
        while True:
            try:
                asyncio.run(self._stream())
            except Exception as e:                        # dropped connection, expired sign-in...
                self.error = str(e)[:200]
                log.warning("Schwab data stream stopped (%s); retrying in 30 s", self.error)
            time.sleep(30)
            why = ready()
            if why:                                       # cannot reconnect until the user acts
                log.warning("Schwab data is OFF: %s. The bot carries on with Alpaca data.", why)
                return

    async def _stream(self) -> None:
        from schwab import auth
        from schwab.streaming import StreamClient
        key, secret = keys()
        client = auth.client_from_token_file(TOKEN_FILE, key, secret)
        sc = StreamClient(client)
        await sc.login()
        E, F = StreamClient.LevelOneEquityFields, StreamClient.LevelOneFuturesFields
        sc.add_level_one_equity_handler(self._on_quote)
        sc.add_level_one_futures_handler(self._on_quote)
        sc.add_nyse_book_handler(self._on_book)
        sc.add_nasdaq_book_handler(self._on_book)
        await sc.level_one_equity_subs(self.symbols, fields=[E.SYMBOL, E.BID_PRICE, E.ASK_PRICE, E.LAST_PRICE, E.BID_SIZE,
                                                              E.ASK_SIZE, E.TOTAL_VOLUME, E.LAST_SIZE])
        if self.futures:
            await sc.level_one_futures_subs(self.futures, fields=[F.SYMBOL, F.BID_PRICE, F.ASK_PRICE, F.LAST_PRICE, F.BID_SIZE,
                                                                  F.ASK_SIZE, F.TOTAL_VOLUME, F.LAST_SIZE])
        for venue, subs in (("nyse", sc.nyse_book_subs), ("nasdaq", sc.nasdaq_book_subs)):
            names = [s for s in self.symbols if BOOK.get(s, venue) == venue]       # unknown listing: ask both books
            if names:
                await subs(names)
        log.info("Schwab data stream connected: %s, books, futures %s", self.symbols, self.futures)
        self.error = ""
        while True:
            await sc.handle_message()

    # ---- incoming messages ---------------------------------------------------
    def _on_quote(self, msg: dict) -> None:
        now = pd.Timestamp.now(tz=NY).tz_localize(None)
        with self.lock:
            self.last_msg = time.time()
            for c in msg.get("content", []):
                sym = c.get("key")
                if sym not in self.trades:
                    continue
                st = self.state.setdefault(sym, {})
                before = st.get("TOTAL_VOLUME")
                bid, ask = st.get("BID_PRICE"), st.get("ASK_PRICE")          # the quote the trade arrived into
                st.update({k: v for k, v in c.items() if k != "key" and v is not None})
                vol, last = st.get("TOTAL_VOLUME"), st.get("LAST_PRICE")
                if before is None or vol is None or last is None or vol <= before:
                    continue
                size = vol - before
                prev = self.trades[sym][-1] if self.trades[sym] else None
                if ask is not None and last >= ask:
                    side = 1.0
                elif bid is not None and last <= bid:
                    side = -1.0
                elif prev is not None and last != prev[1]:
                    side = 1.0 if last > prev[1] else -1.0                   # between the quotes: tick rule
                else:
                    side = prev[3] if prev is not None else 0.0
                self.trades[sym].append((now, float(last), float(size), side))

    def _on_book(self, msg: dict) -> None:
        now = time.time()
        with self.lock:
            self.last_msg = now
            for c in msg.get("content", []):
                sym = c.get("key")
                bids = [float(b.get("TOTAL_VOLUME") or 0) for b in c.get("BIDS", [])]
                asks = [float(a.get("TOTAL_VOLUME") or 0) for a in c.get("ASKS", [])]
                if sym and (bids or asks):
                    self.books[sym] = (now, bids, asks)

    # ---- what the bot reads --------------------------------------------------
    def alive(self, max_silence: float = 20.0) -> bool:
        return self.thread is not None and self.thread.is_alive() and time.time() - self.last_msg <= max_silence

    def recent_trades(self, symbol: str, minutes: int = 15) -> Optional[pd.DataFrame]:
        with self.lock:
            rows = list(self.trades.get(symbol, ()))
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["time", "price", "size", "side"]).set_index("time")
        return df[df.index >= pd.Timestamp.now(tz=NY).tz_localize(None) - pd.Timedelta(minutes=minutes)]

    def quote_sizes(self, symbol: str) -> Optional[tuple]:
        with self.lock:
            st = self.state.get(symbol, {})
        return (float(st["BID_SIZE"]), float(st["ASK_SIZE"])) if "BID_SIZE" in st and "ASK_SIZE" in st else None

    def book_balance(self, symbol: str, levels: int = 5, max_age: float = 30.0) -> Optional[float]:
        """+1 = all the size on the nearest `levels` price levels is on the bid, -1 = all on the ask."""
        with self.lock:
            b = self.books.get(symbol)
        if not b or time.time() - b[0] > max_age:
            return None
        bid, ask = sum(b[1][:levels]), sum(b[2][:levels])
        return round((bid - ask) / (bid + ask), 3) if bid + ask > 0 else None

    def futures_closes(self, symbol: str) -> Optional[pd.DataFrame]:
        """1-minute closes of the future behind `symbol`, built from its live trades and quotes."""
        fut = FUTURES.get(symbol)
        t = self.recent_trades(fut, minutes=600) if fut else None
        if t is None or t.empty:
            return None
        return t["price"].resample("1min").last().dropna().to_frame("close")

    def futures_trades(self, symbol: str, minutes: int = 15) -> Optional[pd.DataFrame]:
        fut = FUTURES.get(symbol)
        return self.recent_trades(fut, minutes) if fut else None
