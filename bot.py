"""Live bot for Alpaca. Buys calls on bullish signals, puts on bearish ones,
and sells when a reversal, stop, target or time limit is hit.

    export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...
    python bot.py --dry-run     # print signals only, send no orders
Trades 1-minute bars confirmed by 5m/15m (config.py). Day trades only: all
positions are sold by 15:50 ET. Manual controls: see control.py (pause, resume,
close). Every alert and trade is written to journal/ for model training.
    python bot.py               # PAPER account (default)
    python bot.py --live        # real money; also needs ALLOW_LIVE_TRADING=yes

Open positions are saved to state.json so a restart picks them back up.
"""
import argparse
import math
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import numpy as np
from typing import Dict, Optional, Tuple

import pandas as pd
from alpaca.data.enums import DataFeed, OptionsFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import OptionSnapshotRequest, StockBarsRequest, StockLatestQuoteRequest, StockTradesRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetStatus, ContractType, OrderSide, TimeInForce
from alpaca.trading.requests import GetOptionContractsRequest, LimitOrderRequest, StopOrderRequest

import adaptive
import context
import events_update
import flow
import schwab_feed
import report
import weekly_report
import contracts
import direction
import journal
from config import Config
from contracts import Quote
from control import read_control, write_control
from mtf import DAILY, HTFContext, LevelBook, live_context, tf_label
from quant import add_quant
from signals import Snapshot, add_indicators, evaluate
from strategy import Position, market_pressure, clues_against, conflict_exits, confidence_budget, edge_ratio, entry_signal, ladder_due, ladder_plan, manage_exit, plan_exit, plan_trade, reversal_warning, exit_signal, in_entry_window, past_suggested_hold, position_size

NY = "America/New_York"
STATE_FILE = "state.json"
log = logging.getLogger("bot")


class AlpacaBroker:
    def __init__(self, cfg: Config, paper: bool = True):
        key, secret = os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]
        self.cfg = cfg
        self.trading = TradingClient(key, secret, paper=paper)
        self.stocks = StockHistoricalDataClient(key, secret)
        self.options = OptionHistoricalDataClient(key, secret)
        self.option_feed = OptionsFeed.OPRA if cfg.data_feed == "sip" else OptionsFeed.INDICATIVE
        self._daily: Dict[str, tuple] = {}
        self.last_qty = 0

    # ---- account / clock --------------------------------------------------
    def market_open(self) -> bool:
        return bool(self.trading.get_clock().is_open)

    def equity(self) -> Tuple[float, float]:
        """(current equity, equity at the previous close)"""
        a = self.trading.get_account()
        return float(a.equity), float(a.last_equity)

    def held_symbols(self) -> set:
        return {p.symbol for p in self.trading.get_all_positions()}

    def option_positions(self) -> Dict[str, tuple]:
        """{contract: (underlying, contracts held)} for every option in the account."""
        out = {}
        for p in self.trading.get_all_positions():
            m = re.match(r"^([A-Z]+)\d{6}[CP]\d{8}$", p.symbol)
            if m:
                out[p.symbol] = (m.group(1), int(float(p.qty)))
        return out

    # ---- market data ------------------------------------------------------
    def bars(self, symbol: str) -> pd.DataFrame:
        """Completed regular-session bars in New York time."""
        cfg = self.cfg
        now = datetime.now(timezone.utc)
        biggest = max([cfg.bar_minutes] + [tf for tf in cfg.confirm_timeframes if tf < DAILY])
        sessions = math.ceil(biggest * cfg.lookback_bars / 390) + 1
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(cfg.bar_minutes, TimeFrameUnit.Minute),
            start=now - timedelta(days=int(sessions * 1.5) + 4),
            feed=DataFeed.SIP if cfg.data_feed == "sip" else DataFeed.IEX,
        )
        df = self.stocks.get_stock_bars(req).df
        if df.empty:
            return df
        df = df.xs(symbol, level="symbol")
        df.index = df.index.tz_convert(NY).tz_localize(None)
        df = df.between_time("09:30", "15:59")[["open", "high", "low", "close", "volume"]]
        now_ny = pd.Timestamp.now(tz=NY).tz_localize(None)
        return df[df.index + pd.Timedelta(minutes=cfg.bar_minutes) <= now_ny]  # drop the bar still forming

    def daily_bars(self, symbol: str) -> pd.DataFrame:
        """Completed daily candles (today's unfinished one excluded), indexed
        at 09:30 of each day. Fetched once per day and remembered."""
        today = pd.Timestamp.now(tz=NY).date()
        if self._daily.get(symbol, (None, None))[0] != today:
            req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day,
                                   start=datetime.now(timezone.utc) - timedelta(days=420),
                                   feed=DataFeed.SIP if self.cfg.data_feed == "sip" else DataFeed.IEX)
            df = self.stocks.get_stock_bars(req).df
            if not df.empty:
                df = df.xs(symbol, level="symbol")[["open", "high", "low", "close", "volume"]]
                df.index = pd.DatetimeIndex(df.index.tz_convert(NY).date) + pd.Timedelta(hours=9, minutes=30)
                df = df[df.index.date < today]
            self._daily[symbol] = (today, df)
        return self._daily[symbol][1]

    def quote(self, contract: str) -> Optional[Tuple[float, float]]:
        snap = self.options.get_option_snapshot(
            OptionSnapshotRequest(symbol_or_symbols=[contract], feed=self.option_feed)).get(contract)
        if not snap or not snap.latest_quote:
            return None
        bid, ask = float(snap.latest_quote.bid_price or 0), float(snap.latest_quote.ask_price or 0)
        return (bid, ask) if bid > 0 and ask > 0 else None

    def find_contract(self, symbol: str, right: str, spot: float, move: float, now: pd.Timestamp,
                      rv: float = None, clock=None):
        """Best contract by greeks (see contracts.py) among every expiry in
        the DTE range. Returns (Quote, details) or None."""
        cfg = self.cfg
        today = pd.Timestamp.now(tz=NY).date()
        first = np.busday_offset(np.datetime64(today), cfg.min_dte, roll="forward").astype(object)
        last = np.busday_offset(np.datetime64(today), cfg.max_dte, roll="forward").astype(object)
        band = max(0.02, 8.0 / max(spot, 1.0))  # 2% of spot, wider for cheaper stocks so several strikes are always included
        req = GetOptionContractsRequest(
            underlying_symbols=[symbol], status=AssetStatus.ACTIVE,
            type=ContractType.CALL if right == "CALL" else ContractType.PUT,
            expiration_date_gte=first, expiration_date_lte=last,
            strike_price_gte=str(round(spot * (1 - band), 2)), strike_price_lte=str(round(spot * (1 + band), 2)),
            limit=1000,
        )
        listed = [c for c in (self.trading.get_option_contracts(req).option_contracts or []) if c.tradable]
        quotes = []
        for k in range(0, len(listed), 100):
            chunk = listed[k:k + 100]
            snaps = self.options.get_option_snapshot(
                OptionSnapshotRequest(symbol_or_symbols=[c.symbol for c in chunk], feed=self.option_feed))
            for c in chunk:
                s = snaps.get(c.symbol)
                if not s or not s.latest_quote:
                    continue
                g = s.greeks
                quotes.append(Quote(
                    c.symbol, right, float(c.strike_price),
                    pd.Timestamp(c.expiration_date) + pd.Timedelta(hours=16),
                    float(s.latest_quote.bid_price or 0), float(s.latest_quote.ask_price or 0),
                    delta=getattr(g, "delta", None), gamma=getattr(g, "gamma", None),
                    theta=getattr(g, "theta", None), vega=getattr(g, "vega", None),
                    iv=s.implied_volatility or None,
                    open_interest=float(c.open_interest) if c.open_interest is not None else None))
        return contracts.choose(quotes, spot, move, now, cfg, rv, clock)

    # ---- orders -----------------------------------------------------------
    def _limit(self, contract: str, qty: int, side: OrderSide, price: float, wait: int = 20) -> Tuple[int, float]:
        """Send a limit order, wait briefly, cancel what is unfilled.
        Returns (contracts filled, average price)."""
        order = self.trading.submit_order(LimitOrderRequest(
            symbol=contract, qty=qty, side=side, time_in_force=TimeInForce.DAY, limit_price=round(price, 2)))
        for _ in range(wait):
            time.sleep(1)
            order = self.trading.get_order_by_id(order.id)
            if str(order.status.value) == "filled":
                journal.log_order(dict(contract=contract, side=side.value, type="limit", qty=qty, limit=round(price, 2),
                                       filled=int(float(order.filled_qty)), avg_price=float(order.filled_avg_price),
                                       status="filled", order_id=str(order.id)))
                return int(float(order.filled_qty)), float(order.filled_avg_price)
            if str(order.status.value) in ("canceled", "rejected", "expired"):
                break
        else:
            try:
                self.trading.cancel_order_by_id(order.id)
            except Exception as e:  # may have filled in the meantime
                log.warning("cancel failed: %s", e)
            time.sleep(1)
            order = self.trading.get_order_by_id(order.id)
        done = int(float(order.filled_qty or 0))
        avg = float(order.filled_avg_price) if done else 0.0
        journal.log_order(dict(contract=contract, side=side.value, type="limit", qty=qty, limit=round(price, 2),
                               filled=done, avg_price=avg, status=str(order.status.value), order_id=str(order.id)))
        return done, avg

    def _work(self, contract: str, qty: int, side: OrderSide, urgent: bool, final_tries: int) -> Tuple[int, float]:
        """Fill an order as cheaply as it reasonably can: start at the middle
        of the bid/ask and step toward the far side, then stay at the far
        side. Urgent orders (stops) go straight to the far side.
        Returns (contracts filled, average price)."""
        cfg, done, cost = self.cfg, 0, 0.0
        steps = 0 if (urgent or not cfg.mid_price_orders) else cfg.order_steps
        for k in range(steps + final_tries):
            q = self.quote(contract)
            if not q:
                time.sleep(2)
                continue
            bid, ask = q
            frac = min(k / steps, 1.0) if steps else 1.0              # 0 = mid, 1 = far side
            mid = (bid + ask) / 2
            price = mid + frac * (ask - mid) if side == OrderSide.BUY else mid - frac * (mid - bid)
            price = math.ceil(price * 100 - 1e-9) / 100 if side == OrderSide.BUY else math.floor(price * 100 + 1e-9) / 100
            n, px = self._limit(contract, qty - done, side, price,
                                wait=cfg.order_step_seconds if frac < 1 else 10)
            cost, done = cost + n * px, done + n
            if done >= qty:
                break
        return done, (cost / done if done else 0.0)

    def buy(self, contract: str, qty: int, ask: float) -> Optional[float]:
        """Average price paid, or None if nothing filled. self.last_qty holds
        how many contracts were actually bought (it can be fewer than asked)."""
        self.last_qty, px = self._work(contract, qty, OrderSide.BUY, urgent=False, final_tries=1)
        return px if self.last_qty else None

    def sell(self, contract: str, qty: int, urgent: bool = False) -> Optional[float]:
        """Average price received, or None if nothing sold. self.last_qty
        holds how many contracts were actually sold."""
        self.last_qty, px = self._work(contract, qty, OrderSide.SELL, urgent, final_tries=4)
        return px if self.last_qty else None

    def sell_n(self, contract: str, qty: int, urgent: bool = False) -> Tuple[int, float]:
        """Like sell(), but returns (contracts sold, average price) instead of
        using last_qty, so it is safe to run in a background thread."""
        return self._work(contract, qty, OrderSide.SELL, urgent, final_tries=4)

    def place_stop(self, contract: str, qty: int, stop_price: float) -> Optional[str]:
        """Rest a sell-stop at the broker (the safety net). Returns its order id."""
        try:
            o = self.trading.submit_order(StopOrderRequest(
                symbol=contract, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
                stop_price=round(max(stop_price, 0.05), 2)))
            journal.log_order(dict(contract=contract, side="sell", type="safety stop", qty=qty,
                                   stop=round(max(stop_price, 0.05), 2), status="placed", order_id=str(o.id)))
            return str(o.id)
        except Exception as e:
            log.warning("could not place the safety stop for %s: %s", contract, e)
            journal.log_order(dict(contract=contract, side="sell", type="safety stop", qty=qty, status=f"rejected: {e}"))
            return None

    def cancel_stop(self, order_id: str) -> Tuple[int, float, bool]:
        """Take the safety stop off before the bot sells. Returns (contracts the
        stop had already sold, their average price, True if it is no longer
        resting). While it rests, its contracts cannot be sold by another order."""
        def info(o):
            n = int(float(o.filled_qty or 0))
            return n, (float(o.filled_avg_price) if n else 0.0)
        try:
            o = self.trading.get_order_by_id(order_id)
            if str(o.status.value) in ("filled", "canceled", "expired", "rejected", "replaced"):
                return (*info(o), True)
            self.trading.cancel_order_by_id(order_id)
        except Exception as e:
            log.warning("cancel of safety stop %s: %s", order_id, e)
        for _ in range(10):
            time.sleep(0.5)
            try:
                o = self.trading.get_order_by_id(order_id)
            except Exception:
                continue
            if str(o.status.value) in ("filled", "canceled", "expired", "rejected", "replaced"):
                journal.log_order(dict(contract=str(o.symbol), side="sell", type="safety stop", qty=int(float(o.qty or 0)),
                                       filled=info(o)[0], avg_price=info(o)[1], status=str(o.status.value), order_id=order_id))
                return (*info(o), True)
        return 0, 0.0, False

    def recent_trades(self, symbol: str, minutes: int = 15) -> Optional[pd.DataFrame]:
        """Every trade in `symbol` over the last few minutes (New York time)."""
        feed = DataFeed.SIP if self.cfg.data_feed == "sip" else DataFeed.IEX
        df = self.stocks.get_stock_trades(StockTradesRequest(
            symbol_or_symbols=symbol, start=datetime.now(timezone.utc) - timedelta(minutes=minutes), feed=feed, limit=20000)).df
        if df.empty:
            return None
        df = df.xs(symbol, level="symbol")
        df.index = df.index.tz_convert(NY).tz_localize(None)
        return df[["price", "size"]]

    def quote_sizes(self, symbol: str) -> Optional[tuple]:
        """(bid size, ask size) of the latest stock quote."""
        feed = DataFeed.SIP if self.cfg.data_feed == "sip" else DataFeed.IEX
        q = self.stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=feed)).get(symbol)
        return (float(q.bid_size), float(q.ask_size)) if q else None

    def recent_bars(self, symbols: list, minutes: int = 120) -> dict:
        """{symbol: last couple of hours of 1-minute bars} in one request."""
        req = StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                               start=datetime.now(timezone.utc) - timedelta(minutes=minutes),
                               feed=DataFeed.SIP if self.cfg.data_feed == "sip" else DataFeed.IEX)
        df = self.stocks.get_stock_bars(req).df
        return {} if df.empty else {s: df.xs(s, level="symbol") for s in df.index.get_level_values("symbol").unique()}


# --------------------------------------------------------------------------
def sell_job(broker: AlpacaBroker, contract: str, n: int, held: int, urgent: bool, stop_id: str,
             restop: Optional[float]) -> dict:
    """Runs in a background thread so the main loop keeps watching the other
    trades: take the safety stop off, sell n contracts, and put a new safety
    stop on whatever is still held."""
    out = {"stop_n": 0, "stop_px": 0.0, "sold": 0, "px": 0.0, "new_stop": "", "stop_cleared": not stop_id}
    if stop_id:
        out["stop_n"], out["stop_px"], out["stop_cleared"] = broker.cancel_stop(stop_id)
        if not out["stop_cleared"]:
            out["new_stop"] = stop_id          # still resting: its contracts can't be sold yet; tried again next poll
            return out
    n = min(n, held - out["stop_n"])
    if n > 0:
        out["sold"], out["px"] = broker.sell_n(contract, n, urgent)
    left = held - out["stop_n"] - out["sold"]
    if left > 0 and restop:
        out["new_stop"] = broker.place_stop(contract, left, restop) or ""
    return out


def load_state() -> Dict[str, Position]:
    if not os.path.exists(STATE_FILE):
        return {}
    with open(STATE_FILE) as f:
        raw = json.load(f)
    out = {}
    for sym, d in raw.items():
        d["expiry"], d["entry_time"] = pd.Timestamp(d["expiry"]), pd.Timestamp(d["entry_time"])
        d.setdefault("trough_price", d["entry_price"])
        out[sym] = Position(**d)
    return out


def save_state(positions: Dict[str, Position]) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump({s: asdict(p) for s, p in positions.items()}, f, default=str, indent=2)


def clear_done_closes(positions: Dict[str, Position]) -> None:
    """Drop manual close requests once those positions are gone."""
    ctl = read_control()
    if not ctl["close"]:
        return
    left = [s for s in ctl["close"] if s in positions or s + "|H" in positions] if "ALL" not in ctl["close"] else (["ALL"] if positions else [])
    if left != ctl["close"]:
        ctl["close"] = left
        write_control(ctl)


def run(cfg: Config, paper: bool, dry_run: bool, poll_seconds: int = 15) -> None:
    broker = AlpacaBroker(cfg, paper=paper)
    positions = load_state()
    snaps: Dict[str, Snapshot] = {}
    htfs: Dict[str, Optional[HTFContext]] = {}
    last_bar: Dict[str, pd.Timestamp] = {}
    cooldown_until: Dict[str, pd.Timestamp] = {}
    was_paused = False
    risk_day = [None, 0.0]              # [date, planned risk opened that day in $]
    shadows: Dict[str, Position] = {}   # trades a filter blocked, followed on paper only (never sent to the broker)
    reported = [None]                   # last date the end-of-day report was written
    mnum: Dict[str, tuple] = {}         # symbol -> (market number, biggest contributors)
    acct = [None, {}]                   # [minute, options held at the broker]

    def account_options() -> Dict[str, tuple]:
        minute = pd.Timestamp.now(tz=NY).floor("min")
        if acct[0] != minute:
            acct[0], acct[1] = minute, broker.option_positions()
        return acct[1]

    def close_unknown(now) -> None:
        """Sell options on the bot's symbols that it is not tracking: left from
        an earlier day, or orphaned because state.json was lost. Without this
        they sit in the account unmanaged, and the bot can buy the other side."""
        mine = {p.contract for p in positions.values()}
        roots = set(cfg.symbols) | {"SPXW"}
        for contract, (root, qty) in list(account_options().items()):
            if root not in roots or contract in mine or qty <= 0:
                continue
            log.warning("ALERT %s x%d is in the account but the bot is not tracking it%s", contract, qty,
                        ": selling it now" if cfg.close_unknown_positions and not dry_run else " (not selling: close_unknown_positions is off or dry run)")
            if cfg.close_unknown_positions and not dry_run:
                fill = broker.sell(contract, qty, urgent=True)
                journal.log_alert("UNTRACKED", root, "sold" if fill is not None else "sell_failed", now, 0.0,
                                  detail=f"{contract} x{qty}" + (f" at {fill:.2f}" if fill is not None else ""))
                log.warning("  %s", f"sold at {fill:.2f}" if fill is not None else "could not sell it; will retry in a minute. Close it by hand in Alpaca if this repeats")
                acct[0] = None                              # re-read the account next time
            else:
                journal.log_alert("UNTRACKED", root, "alert_only", now, 0.0, detail=f"{contract} x{qty}")

    last_unknown_check = [None]
    ctx_memo = [None, {}]               # [minute, readings]: leaders and volatility gauge, fetched once a minute

    def market_ctx() -> dict:
        minute = pd.Timestamp.now(tz=NY).floor("min")
        if ctx_memo[0] != minute:
            try:
                got = broker.recent_bars(cfg.leader_symbols + [cfg.vix_proxy]) if cfg.context_filter else {}
                ctx_memo[0], ctx_memo[1] = minute, context.market_context(got, cfg)
            except Exception as e:
                log.warning("market context unavailable: %s", e)
                ctx_memo[0], ctx_memo[1] = minute, {}
        return ctx_memo[1]

    flow_memo: Dict[str, tuple] = {}    # symbol -> (minute, readings)
    history: Dict[str, list] = {}       # symbol -> recent (time, number) for the app's chart

    def write_status(state: str, equity: float = None) -> None:
        """Everything the app's dashboard shows, written each loop to live_status.json."""
        try:
            t = pd.Timestamp.now(tz=NY).tz_localize(None)
            syms = {}
            for s in cfg.symbols:
                if s in mnum:
                    h = history.setdefault(s, [])
                    if not h or h[-1][0] != str(last_bar.get(s)):
                        h.append((str(last_bar.get(s)), round(mnum[s][0], 1)))
                        del h[:-400]
                    sn = snaps.get(s)
                    syms[s] = {"number": round(mnum[s][0], 1), "drivers": mnum[s][1],
                               "price": round(sn.price * (cfg.proxy_ratio.get(s, 1.0) if cfg.signal_proxy.get(s, s) != s else 1.0), 2) if sn else None,
                               "rsi": round(sn.extras.get("rsi", 0), 1) if sn else None,
                               "history": h, "flow": flow_memo.get(cfg.signal_proxy.get(s, s), (None, {}))[1]}
            pos = []
            for k, p in positions.items():
                pos.append({"symbol": k.split("|")[0], "contract": p.contract, "right": p.right, "qty": p.qty,
                            "entry": round(p.entry_price, 2), "peak": round(p.peak_price, 2), "mode": p.mode, "setup": p.setup,
                            "opened": str(p.entry_time), "number": round(p.pressure, 1) if p.pressure_set else None,
                            "target": round(p.target_px, 2), "stop": round(p.stop_px, 2)})
            out = {"time": str(t), "state": state, "mode": "LIVE" if not paper else ("dry run" if dry_run else "paper"), "paused": read_control()["paused"], "equity": equity,
                   "symbols": syms, "positions": pos, "schwab": "on" if feed is not None and feed.alive() else "off",
                   "schwab_days_left": round(schwab_feed.TOKEN_DAYS - schwab_feed.token_age_days(), 1)
                   if schwab_feed.token_age_days() is not None else None}
            with open("live_status.json.tmp", "w") as f:
                json.dump(out, f, default=str)
            os.replace("live_status.json.tmp", "live_status.json")
        except Exception as e:
            log.debug("status not written: %s", e)
    feed = None                         # Schwab real-time data, when set up
    if cfg.flow_source == "auto" and cfg.order_flow:
        why = schwab_feed.ready()
        if why is None:
            feed = schwab_feed.SchwabFeed(sorted({cfg.signal_proxy.get(s, s) for s in cfg.symbols}))
            feed.start()
            left = schwab_feed.TOKEN_DAYS - (schwab_feed.token_age_days() or 0)
            log.info("Order flow and futures: Schwab real-time data. Sign-in is good for %.1f more days%s", left,
                     ". RUN python schwab_login.py SOON" if left < 1.5 else "")
        else:
            log.info("Order flow: Alpaca (Schwab real-time data is off: %s)", why)

    def flow_ctx(src: str, now) -> dict:
        """Order flow and futures for one symbol, fetched at most once a minute."""
        minute = now.floor("min")
        if flow_memo.get(src, (None,))[0] == minute:
            return flow_memo[src][1]
        out = {}
        try:
            live = feed is not None and feed.alive()
            out["flow_source"] = "schwab" if live else "alpaca"
            if cfg.order_flow:
                src_ = feed if live else broker
                out.update(flow.order_flow(src_.recent_trades(src), now, cfg))
                sizes = src_.quote_sizes(src)
                out["flow_quote"] = flow.quote_balance(*sizes) if sizes else None
                if live:
                    out["flow_book"] = feed.book_balance(src)                     # several price levels deep
                    ff = flow.order_flow(feed.futures_trades(src), now, cfg)      # buying vs selling in the future itself
                    out["fut_flow_5m"], out["fut_flow_1m"] = ff["flow_5m"], ff["flow_1m"]
        except Exception as e:
            log.warning("order flow unavailable for %s: %s", src, e)
        try:
            out.update(flow.futures_context(src, now, cfg, feed.futures_closes(src) if feed is not None and feed.alive() else None))
        except Exception as e:
            log.warning("futures unavailable for %s: %s", src, e)
        flow_memo[src] = (minute, out)
        return out

    def follow_shadow(key, snap, htf, now, new_bar) -> None:
        """Follow a blocked trade with the same exit rules, at real quotes, and
        record how it would have ended. Assumes buying at the ask and selling
        at the bid, so it is slightly harsher than the bot's real orders."""
        sh = shadows[key]
        q = broker.quote(sh.contract)
        if not q:
            return
        mid = (q[0] + q[1]) / 2
        sh.peak_price, sh.trough_price = max(sh.peak_price, mid), min(sh.trough_price or mid, mid)
        if new_bar:
            manage_exit(sh, snap, htf, snap.price, cfg, dm, now)
        n, reached = ladder_due(sh, mid, cfg)
        if n:
            sh.realized += n * q[0]
            sh.qty, sh.ladder_done = sh.qty - n, reached
        reason = exit_signal(sh, snap, mid, now, cfg, htf)
        if reason:
            rec = journal.trade_record(sh, q[0], now, reason, cfg.commission_per_contract)
            rec["skip_reason"] = sh.features.get("skip_reason", "")
            journal.log_skipped(rec)
            log.info("Skipped trade %s (%s) would have ended %+.1f%% after %d min: %s", sh.contract,
                     rec["skip_reason"], rec["ret_pct"], rec["minutes"], reason)
            del shadows[key]

    # ---- selling in the background, and the broker-side safety stops ------------
    pool = ThreadPoolExecutor(max_workers=4)
    inflight: Dict[str, tuple] = {}     # position key -> (future, details): a sale being worked in the background
    stop_retry: Dict[str, pd.Timestamp] = {}   # contract -> when to try placing its safety stop again

    def protect_price(pos: Position) -> float:
        """Option price at which the broker-side safety stop sells: further away
        than the bot's own stop (broker_stop_cushion), never below the -75% backstop."""
        floor = pos.entry_price * (1 - cfg.stop_loss_pct)
        if pos.unit and pos.delta:
            dist = max(abs(pos.entry_under - pos.stop_px), 0.5 * pos.unit)
            floor = max(floor, pos.entry_price - cfg.broker_stop_cushion * abs(pos.delta) * dist * pos.scale)
        return max(0.05, round(floor, 2))

    def protect(key: str, now) -> None:
        """Make sure a trade has a safety stop resting at the broker."""
        pos = positions[key]
        if not cfg.broker_stop or dry_run or pos.stop_order_id or now < stop_retry.get(pos.contract, now):
            return
        price = protect_price(pos)
        sid = broker.place_stop(pos.contract, pos.qty, price)
        if sid:
            pos.stop_order_id = sid
            log.info("  safety stop at the broker: sell %d x %s if it trades at %.2f or lower", pos.qty, pos.contract, price)
        else:
            stop_retry[pos.contract] = now + pd.Timedelta(minutes=10)

    def close_trade(key: str, fill: float, now, reason: str, meta: Optional[dict] = None) -> None:
        """Everything still open in this trade has been sold at `fill`: journal it and forget it."""
        pos = positions.pop(key)
        sym = key.split("|")[0]
        rec = journal.trade_record(pos, fill, now, reason, cfg.commission_per_contract)
        snap_ = (meta or {}).get("snap")
        if meta and meta.get("q"):
            q_, mid_ = meta["q"], meta["mid"]
            rec["exit_spread_pct"] = round(100 * (q_[1] - q_[0]) / mid_, 2)       # real cost of trading,
            rec["exit_vs_mid_pct"] = round(100 * (fill / mid_ - 1), 2)            # to compare with the backtest's assumption
        journal.log_trade(rec)
        journal.log_alert("SELL", sym, "sold", now, snap_.price if snap_ is not None else 0.0, detail=reason)
        if snap_ is not None:
            tracker.add(sym, now, pos.direction, snap_.price, snap_.atr,
                        clues_against(pos.direction, snap_, meta.get("htf")), True, rec["reason_type"])
        log.info("Sold %s at %.2f (entry %.2f, %+.1f%%, held %d min): %s", pos.contract, fill, pos.entry_price,
                 100 * (fill / pos.entry_price - 1), (now - pos.entry_time).total_seconds() // 60, reason)
        cooldown_until[sym] = now + pd.Timedelta(minutes=cfg.cooldown_minutes)
        save_state(positions)

    def apply_sale(key: str, r: dict, meta: dict, now) -> None:
        """Book the result of a sell_job."""
        pos = positions.get(key)
        if pos is None:
            return
        pos.stop_order_id = r["new_stop"]
        got = r["stop_n"] + r["sold"]
        proceeds = r["stop_n"] * r["stop_px"] + r["sold"] * r["px"]
        if r["stop_n"]:
            log.warning("%s: the safety stop at the broker had already sold %d at %.2f", pos.contract, r["stop_n"], r["stop_px"])
        if got >= pos.qty:
            close_trade(key, proceeds / got, now, meta["reason"] if r["sold"] else "broker safety stop", meta)
            return
        if got:
            pos.realized += proceeds
            pos.qty -= got
            if meta["kind"] == "part" and r["sold"]:
                pos.ladder_done = meta["reached"]
        snap_ = meta.get("snap")
        journal.log_alert("SELL_PART" if meta["kind"] == "part" else "SELL", meta["sym"], "sold" if got else "sell_failed",
                          now, snap_.price if snap_ is not None else 0.0, detail=meta["reason"])
        if meta["kind"] == "all":
            log.error("Sold %d of %s, %d still open; will try again next poll", got, pos.contract, pos.qty)
        save_state(positions)

    def start_sell(key: str, n: int, kind: str, reason: str, urgent: bool, meta: dict) -> None:
        """Sell in the background; the loop carries on watching everything else."""
        pos = positions[key]
        restop = protect_price(pos) if (cfg.broker_stop and not dry_run) else None
        meta = dict(meta, kind=kind, reason=reason, sym=key.split("|")[0])
        inflight[key] = (pool.submit(sell_job, broker, pos.contract, n, pos.qty, urgent, pos.stop_order_id, restop), meta)

    def finish_sells(now, wait: bool = False) -> None:
        for key in list(inflight):
            fut, meta = inflight[key]
            if not (wait or fut.done()):
                continue
            del inflight[key]
            try:
                r = fut.result()
            except Exception as e:
                log.error("Selling %s failed: %s; will retry", key, e)
                if key in positions:
                    positions[key].stop_order_id = ""      # unknown state: checked again by check_stops
                continue
            apply_sale(key, r, meta, now)

    last_stop_check = [None]

    def check_stops(now) -> None:
        """Once a minute: has a safety stop been triggered at the broker, and
        does every trade still have one?"""
        if not cfg.broker_stop or dry_run or last_stop_check[0] == now.floor("min"):
            return
        last_stop_check[0] = now.floor("min")
        for key in list(positions):
            if key in inflight:
                continue
            pos = positions[key]
            if pos.stop_order_id:
                try:
                    o = broker.trading.get_order_by_id(pos.stop_order_id)
                except Exception as e:
                    log.warning("could not check the safety stop on %s: %s", pos.contract, e)
                    continue
                st = str(o.status.value)
                if st == "filled":
                    log.warning("ALERT the safety stop at the broker sold %s", pos.contract)
                    close_trade(key, float(o.filled_avg_price), now, "broker safety stop")
                    continue
                if st not in ("canceled", "expired", "rejected", "replaced"):
                    continue                                   # still resting (or part-filled): fine
                pos.stop_order_id = ""
            protect(key, now)
        save_state(positions)

    def shutdown(why: str) -> None:
        """The bot is stopping: finish any sale in progress, then (close_on_stop)
        sell everything still open while the market is open."""
        now = pd.Timestamp.now(tz=NY).tz_localize(None)
        finish_sells(now, wait=True)
        pool.shutdown(wait=False)
        if not positions or not cfg.close_on_stop or dry_run:
            return
        try:
            is_open = broker.market_open()
        except Exception:
            is_open = False
        if not is_open:
            return
        log.warning("%s: selling every open trade (close_on_stop is on)", why)
        for key in list(positions):
            pos = positions[key]
            try:
                r = sell_job(broker, pos.contract, pos.qty, pos.qty, True, pos.stop_order_id,
                             protect_price(pos) if cfg.broker_stop else None)
                apply_sale(key, r, {"kind": "all", "reason": "bot stopped" if why == "Stopped" else "bot stopped unexpectedly", "sym": key.split("|")[0]}, now)
            except Exception as e:
                log.error("could not sell %s while stopping: %s", pos.contract, e)
        save_state(positions)

    def check_events(force: bool = False) -> None:
        """Refresh events.csv from the Fed and BLS calendars, once a day."""
        if not cfg.event_filter or (not force and events_update.checked_today()):
            return
        try:
            log.info(events_update.update())
        except Exception as e:
            log.warning("event calendar check failed: %s (keeping the dates already in events.csv)", e)
        context._events = None                       # reload the file next time it is needed

    def stopped() -> None:
        """Stop button, Ctrl+C: sell what is open (close_on_stop), then report."""
        try:
            shutdown("Stopped")
        except Exception as e:
            log.error("problem while stopping: %s", e)
        write_status("stopped")
        if positions:
            log.warning("STOPPED WITH OPEN POSITIONS: %s. They were not sold (market closed, close_on_stop off, a sale "
                        "failed, or dry run). Start the bot again before the close, or close them in Alpaca.",
                        [p.contract for p in positions.values()])
        else:
            log.info("Stopped. No open positions.")

    check_events(force=True)
    dm = direction.load(cfg)
    log.info("Entries decided by: %s", f"{cfg.entry_mode} {dm.info}" if dm else "score rules")
    tracker = journal.ClueTracker(cfg.clue_followup_minutes, journal.log_clue)
    adaptive.load(cfg)
    log.info(adaptive.update_if_due(cfg, pd.Timestamp.now(tz=NY).tz_localize(None)))
    log.info(adaptive.describe(cfg))
    last_adapt_check = pd.Timestamp.now(tz=NY).date()

    # forget positions that were closed outside the bot
    held = broker.held_symbols()
    for sym in [s for s, p in positions.items() if p.contract not in held]:
        p = positions[sym]
        try:
            o = broker.trading.get_order_by_id(p.stop_order_id) if p.stop_order_id else None
        except Exception:
            o = None
        if o is not None and str(o.status.value) == "filled":
            log.warning("%s was sold by its safety stop at the broker while the bot was off", p.contract)
            close_trade(sym, float(o.filled_avg_price), pd.Timestamp(o.filled_at).tz_convert(NY).tz_localize(None)
                        if o.filled_at else pd.Timestamp.now(tz=NY).tz_localize(None), "broker safety stop")
            continue
        log.warning("%s no longer held at the broker; dropping from state", p.contract)
        del positions[sym]
    save_state(positions)
    log.info("Started (%s%s). Watching %s on %dm, confirming with %s",
             "PAPER" if paper else "LIVE", ", dry run" if dry_run else "", cfg.symbols,
             cfg.bar_minutes, [tf_label(t) for t in cfg.confirm_timeframes])

    while True:
        try:
            if read_control().get("stop"):                # Stop button in the app
                c = read_control()
                c["stop"] = False
                write_control(c)
                raise KeyboardInterrupt
            if not broker.market_open():
                today = pd.Timestamp.now(tz=NY).date()
                nowc = pd.Timestamp.now(tz=NY)
                shadows.clear()
                if cfg.daily_report and reported[0] != today and nowc.hour >= 16 and not positions:
                    reported[0] = today
                    try:
                        text = report.write(str(today))
                        if text:
                            log.info("End-of-day report saved in journal/reports/%s.txt\n%s", today, text)
                    except Exception as e:
                        log.warning("could not write the daily report: %s", e)
                if cfg.daily_report and reported[0] == today and not positions and weekly_report.due():
                    try:                                        # weekly: paper results vs the backtest, warning signs
                        log.info("Weekly check saved in journal/reports/weekly_%s.txt\n%s", today, weekly_report.write())
                    except Exception as e:
                        log.warning("could not write the weekly check: %s", e)
                if today != last_adapt_check and not positions:   # once a day, outside market hours
                    last_adapt_check = today
                    log.info(adaptive.update_if_due(cfg, pd.Timestamp.now(tz=NY).tz_localize(None)))
                check_events()                                  # once a day, while the market is shut
                write_status("market closed")
                time.sleep(60)
                continue
            now = pd.Timestamp.now(tz=NY).tz_localize(None)
            equity, last_equity = broker.equity()
            ctl = read_control()
            if ctl["paused"] != was_paused:
                was_paused = ctl["paused"]
                log.info("Trading %s", "PAUSED by you: alerts stay on, no new trades" if was_paused else "RESUMED")
            halted = equity <= last_equity * (1 - cfg.daily_loss_limit_pct)
            finish_sells(now)                             # book any sale finished in the background
            check_stops(now)                              # safety stops at the broker: triggered? all in place?
            if last_unknown_check[0] != now.floor("min"):
                last_unknown_check[0] = now.floor("min")
                close_unknown(now)

            for sym in list(cfg.symbols) + sorted({k.split('|')[0] for k in positions} - set(cfg.symbols)):   # removed symbols: still manage open trades
                src = cfg.signal_proxy.get(sym, sym)       # SPX signals come from SPY bars
                bars = broker.bars(src)
                if len(bars) < cfg.lookback_bars:
                    continue
                new_bar = last_bar.get(sym) != bars.index[-1]
                if new_bar:
                    last_bar[sym] = bars.index[-1]
                    partner = cfg.pairs.get(src)
                    snaps[sym] = evaluate(add_quant(add_indicators(bars, cfg), cfg,
                                                    broker.bars(partner) if partner else None), cfg)
                    daily = broker.daily_bars(src) if any(tf >= DAILY for tf in cfg.confirm_timeframes) else None
                    htfs[sym] = live_context(bars, cfg, daily) if cfg.confirm_timeframes else None
                    h = htfs[sym]
                    est = snaps[sym].price * cfg.proxy_ratio.get(sym, 1.0) if src != sym else snaps[sym].price
                    mnum[sym] = market_pressure(snaps[sym], h, cfg)
                    log.info("%s number %+.0f (%s; biggest: %s)", sym, mnum[sym][0],
                             "bullish" if mnum[sym][0] >= cfg.continuation_level else "bearish" if mnum[sym][0] <= -cfg.continuation_level else "neutral",
                             ", ".join(mnum[sym][1]))
                    log.info("%s %.2f%s %s | %s", sym, est, f" (from {src})" if src != sym else "", snaps[sym].describe(),
                             h.describe() if h else "htf warming up")
                snap, htf = snaps.get(sym), htfs.get(sym)
                if snap is None:
                    continue
                if new_bar:
                    tracker.update(sym, now, snap.price)
                    if sym in positions or sym + "|H" in positions:
                        d = positions.get(sym, positions.get(sym + "|H")).direction
                        tracker.add(sym, now, d, snap.price, snap.atr, clues_against(d, snap, htf))

                for key in [k for k in shadows if k.startswith(sym + "|")]:     # one per symbol per filter
                    try:
                        follow_shadow(key, snap, htf, now, new_bar)
                    except Exception as e:
                        log.warning("dropped the skipped-trade follow-up for %s: %s", sym, e)
                        shadows.pop(key, None)
                keys = [k for k in (sym, sym + "|H") if k in positions]      # normally one; two while both sides are held
                for key in keys:
                    if key in inflight:                    # being sold in the background right now
                        continue
                    pos = positions[key]
                    q = broker.quote(pos.contract)
                    if not q:
                        continue
                    mid = (q[0] + q[1]) / 2
                    pos.peak_price = max(pos.peak_price, mid)
                    pos.trough_price = min(pos.trough_price or mid, mid)
                    if cfg.exit_mode != "plan" and not pos.hold_alerted and past_suggested_hold(pos, now, cfg):
                        pos.hold_alerted = True
                        log.info("ALERT %s held past the suggested %d min (now %+.1f%%); still open",
                                 pos.contract, cfg.suggested_hold_minutes, 100 * (mid / pos.entry_price - 1))
                        journal.log_alert("HOLD_TIME", sym, "alert_only", now, snap.price)
                    warned = reversal_warning(pos.direction, snap, htf, cfg)
                    if new_bar:
                        for note in manage_exit(pos, snap, htf, snap.price, cfg, dm, now):
                            log.info("ALERT %s %s", pos.contract, note)
                            journal.log_alert("EXIT_PLAN", sym, "adjusted", now, snap.price, detail=note)
                    if warned and not pos.reversal_alerted and not cfg.reversal_exit and cfg.exit_mode == "fixed":
                        log.info("ALERT reversal warning on %s (now %+.1f%%), not selling (reversal_exit is off): %s",
                                 pos.contract, 100 * (mid / pos.entry_price - 1),
                                 " + ".join(clues_against(pos.direction, snap, htf)))
                        journal.log_alert("REVERSAL_WARNING", sym, "alert_only", now, snap.price)
                    pos.reversal_alerted = warned
                    manual = "ALL" in ctl["close"] or sym in ctl["close"]
                    ext_before, mode_before = pos.extensions, pos.mode
                    sell_qty, reached = (0, 0) if manual else ladder_due(pos, mid, cfg)
                    decided = None
                    if len(keys) > 1 and sym in mnum and mnum[sym][0] * pos.direction <= -cfg.decide_level:
                        decided = f"direction decided ({sym} number {mnum[sym][0]:+.0f}): selling the {pos.right.lower()} side"
                    reason = "manual close" if manual else (decided or conflict_exits(positions, snaps, cfg).get(key)      # e.g. SPY puts held with QQQ calls
                                                            or exit_signal(pos, snap, mid, now, cfg, htf))
                    if pos.mode != mode_before:
                        log.info("ALERT %s kept open as a longer trade (larger timeframes agree, potential over +%.0f%%). "
                                 "Selling part at %s", pos.contract, 100 * cfg.runner_min_potential,
                                 ", ".join(f"+{lv:.0%}" for lv in ladder_plan(pos, cfg)) or "no partial sales (1 contract)")
                        journal.log_alert("EXIT_PLAN", sym, "kept_open_longer", now, snap.price)
                    if pos.extensions > ext_before:
                        log.info("ALERT %s kept open, continuation signs still point its way: target now %.2f, stop %.2f",
                                 pos.contract, pos.target_px, pos.stop_px)
                        journal.log_alert("EXIT_PLAN", sym, "extended", now, snap.price)
                    meta = {"q": q, "mid": mid, "snap": snap, "htf": htf}
                    if reason:
                        log.info("ALERT SELL %s x%d: %s", pos.contract, pos.qty, reason)
                        start_sell(key, pos.qty, "all", reason, "stop" in reason, meta)
                    elif sell_qty:                 # longer trade: take part of the profit
                        log.info("ALERT SELL PART %s: %d of %d at %+.0f%%", pos.contract, sell_qty, pos.qty,
                                 100 * (mid / pos.entry_price - 1))
                        start_sell(key, sell_qty, "part", f"{sell_qty} contracts, step {reached}", False,
                                   dict(meta, reached=reached))
                    save_state(positions)
                held_now = [positions[k] for k in (sym, sym + "|H") if k in positions]
                only_right = None
                if held_now:
                    one = held_now[0]
                    if (len(held_now) > 1 or not cfg.hedge_on_reversal or not cfg.pressure_trading or not one.pressure_set
                            or one.pressure > cfg.hedge_level):
                        continue
                    only_right = "PUT" if one.right == "CALL" else "CALL"      # a reversal is being detected: the other side may be bought
                if sym not in cfg.symbols or not new_bar or not in_entry_window(now, cfg):
                    continue
                sig = entry_signal(snap, cfg, htf, now, dm)
                if not sig:
                    raw = dm.signal(snap, htf, now, cfg.model_long_only) if dm is not None else None
                    if raw and not (only_right and raw != only_right):    # the model fired but an entry check said no
                        journal.log_alert(f"BUY_{raw}", sym, "skipped: entry checks (1-minute candle, 5-minute reversal "
                                          "or trade number)", now, snap.price,
                                          journal.build_features(sym, raw, snap, htf, now, cfg))
                    continue
                right, setup = sig
                if only_right and right != only_right:
                    continue
                blocked, event_day = context.event_block(now, cfg)
                ctx = dict(market_ctx())
                fl = flow_ctx(src, now)
                ctx.update(fl)
                veto = (blocked or context.context_veto(1 if right == "CALL" else -1, ctx, cfg)
                        or flow.flow_veto(1 if right == "CALL" else -1, fl, cfg))
                if fl:
                    log.info("  %s order flow (%s) 1m/5m/15m: %s / %s / %s (%s trades), big trades %s, quote %s, book %s | "
                             "futures 15m %s, futures flow 5m %s, overnight %s%%, %s min old",
                             src, fl.get("flow_source"), fl.get("flow_1m"), fl.get("flow_5m"), fl.get("flow_15m"), fl.get("flow_trades_5m"),
                             fl.get("flow_big_5m"), fl.get("flow_quote"), fl.get("flow_book"), fl.get("fut_15m"), fl.get("fut_flow_5m"),
                             fl.get("fut_overnight_pct"), fl.get("fut_age_min"))
                if setup == "rsi_scalp":
                    rs = snap if cfg.rsi_scalp_tf == cfg.bar_minutes else htf.snaps[cfg.rsi_scalp_tf]
                    log.info("  RSI scalp: %s RSI %.0f; its lines are at %.0f / %.0f for the current momentum",
                             tf_label(cfg.rsi_scalp_tf), rs.extras["rsi"], rs.extras["rsi_ob"], rs.extras["rsi_os"])
                feats = journal.build_features(sym, right, snap, htf, now, cfg)
                feats.update(journal.vote_features(dm, right))
                feats.update(ctx, event_day=int(event_day))
                num = mnum.get(sym, (0.0, []))[0] * (1 if right == "CALL" else -1)
                feats["pressure"] = round(num, 1)
                if getattr(dm, "last_votes", None):
                    log.info("  signal votes: %s", ", ".join(f"{k} {v:+.2f}" for k, v in dm.last_votes.items()))

                shadow = None                                  # reason this trade is only being followed on paper

                def alert(action):
                    if shadow:                                 # already reported as skipped
                        return
                    log.info("ALERT BUY %s %s (%s) [%s] %s", right, sym, setup, action, feats["alerts"])
                    journal.log_alert(f"BUY_{right}", sym, action, now, snap.price, feats)

                if cfg.pressure_trading and num <= cfg.pressure_entry_min:
                    alert(f"skipped: trade number {num:+.0f} says the market is moving the other way")
                    continue
                if veto:
                    alert(f"skipped: {veto}")
                    shadow = ("event: " if blocked else "flow: " if ("order flow" in veto or "futures" in veto) else "context: ") + veto
                    if not cfg.track_skipped or f"{sym}|{shadow.split(':')[0]}" in shadows:
                        continue
                elif dry_run:
                    alert("dry_run")
                    continue
                if ctl["paused"]:
                    alert("paused")
                    continue
                if halted:
                    alert("skipped: daily loss limit")
                    continue
                if not only_right and cfg.one_side_per_symbol and any(root in (sym, "SPXW" if sym == "SPX" else sym)
                                                   for root, n in account_options().values() if n > 0):
                    alert(f"skipped: the account already holds an option on {sym}")
                    continue
                if len(positions) >= cfg.max_open_positions:
                    alert("skipped: max positions")
                    continue
                if now < cooldown_until.get(sym, now):
                    alert("skipped: cooldown")
                    continue
                ratio = cfg.proxy_ratio.get(sym, 1.0) if src != sym else 1.0
                found = broker.find_contract(sym, right, snap.price * ratio,
                                             contracts.expected_move(snap.atr * ratio, cfg), now,
                                             contracts.realized_vol(bars) if cfg.iv_check else None,
                                             contracts.VarClock(bars) if cfg.iv_check else None)
                if not found:
                    alert("skipped: no contract passed the greek/liquidity/pricing filters")
                    continue
                q, greek_info = found
                feats.update(greek_info)
                if greek_info.get("opt_iv_to_realized"):
                    log.info("  option priced at %.2fx recent actual volatility (normal is about %.2fx)",
                             greek_info["opt_iv_to_realized"], cfg.iv_fair_ratio)
                if cfg.edge_filter and dm is not None:      # is the model's forecast worth what the trade costs?
                    edge = edge_ratio(1 if right == "CALL" else -1, dm.expected_move(snap, htf, now), greek_info["opt_delta"],
                                      greek_info["opt_gamma"], q.bid, q.ask, greek_info["opt_theta_burn_pct"], cfg, ratio)
                    feats["edge_ratio"] = round(edge, 2)
                    if edge < cfg.min_edge_ratio:
                        alert(f"skipped: expected gain is {edge:.2f}x the cost (needs {cfg.min_edge_ratio:.2f}x)")
                        if shadow or not cfg.track_skipped or f"{sym}|edge filter" in shadows:
                            continue          # (a trade another filter blocked first would not have been taken anyway)
                        shadow = "edge filter"
                d = 1 if right == "CALL" else -1
                unit, levels = LevelBook(bars, cfg).at(now) if cfg.exit_mode in ("dynamic", "plan") else (None, [])
                plan, tp, budget = None, None, 1.0
                if cfg.exit_mode == "plan":
                    if not unit:
                        alert("skipped: not enough 15-minute history yet")
                        continue
                    tp = plan_trade(d, snap.price, unit, htf, cfg, setup, greek_info["opt_delta"], greek_info["opt_gamma"],
                                    q.ask, ratio)
                    if cfg.sizing_mode == "confidence":
                        tp["budget"] = confidence_budget(d, setup, snap, htf, cfg, dm, now)
                    budget, planned_loss = tp["budget"], greek_info["opt_delta"] * abs(snap.price - tp["stop"]) * ratio
                    feats.update(setup=setup, mode0=tp["mode"], agreement=tp["agreement"], budget=tp["budget"],
                                 potential=tp["potential"])
                else:
                    plan = plan_exit(d, snap.price, unit, levels, cfg) if unit else None    # this trade's own target and stop
                    planned_loss = greek_info["opt_delta"] * abs(snap.price - plan[1]) * ratio if plan else None
                qty = position_size(equity, q.ask, cfg, planned_loss, budget)
                if shadow:
                    qty = max(qty, 1)
                if qty < 1:
                    alert("skipped: too expensive for risk budget")
                    continue
                risk = qty * (planned_loss or q.ask * cfg.stop_loss_pct) * 100
                if risk_day[0] != now.date():
                    risk_day[0], risk_day[1] = now.date(), 0.0
                if not shadow and risk_day[1] + risk > cfg.max_daily_risk_pct * equity:
                    alert("skipped: today's risk budget is used up")
                    continue
                if shadow:                                     # no order: just follow it on paper
                    fill = q.ask
                    feats = dict(feats, skip_reason=shadow)
                    log.info("  following this skipped trade on paper: %d x %s from %.2f", qty, q.symbol, fill)
                else:
                    log.info("BUY %d x %s at <= %.2f", qty, q.symbol, q.ask)
                    log.info("  picked on greeks -> %s", contracts.describe(q, greek_info))
                    fill = broker.buy(q.symbol, qty, q.ask)
                    if fill is not None:
                        qty = getattr(broker, "last_qty", qty)     # may be fewer than asked for
                alert("bought" if fill is not None else "skipped: order not filled")
                if fill is not None:
                    quiet = log.debug if shadow else log.info
                    if not shadow:
                        risk_day[1] += risk
                    feats["entry_vs_mid_pct"] = round(100 * (fill / q.mid - 1), 2)
                    pos = Position(sym, q.symbol, right, q.strike, q.expiry, qty, fill, now, fill,
                                   trough_price=fill, features=feats, qty0=qty, setup=setup,
                                   delta=greek_info["opt_delta"], gamma=greek_info["opt_gamma"], scale=ratio)
                    if tp:
                        pos.entry_under, pos.unit, pos.mode = snap.price, unit, tp["mode"]
                        pos.target_px, pos.stop_px, pos.target_tf = tp["target"], tp["stop"], tp["target_tf"]
                        kind = "LONGER TRADE" if tp["mode"] == "runner" else "scalp"
                        target = ("no fixed target; part sold at " + ", ".join(f"+{lv:.0%}" for lv in ladder_plan(pos, cfg))
                                  if tp["mode"] == "runner" else
                                  f"target {pos.target_px:.2f}" + (f" ({tf_label(tp['target_tf'])} Bollinger band)" if tp["target_tf"] else ""))
                        quiet("  plan: %s, %s, stop %.2f on %s (entry %.2f). %d of 3 larger timeframes agree; budget x%.2f",
                                 kind, target, pos.stop_px, src, snap.price, tp["agreement"], tp["budget"])
                    if plan:
                        if unit:
                            pos.entry_under, pos.unit = snap.price, unit
                            pos.target_px, pos.stop_px = plan
                            quiet("  exit plan on %s: %s, stop %.2f (entry %.2f)", src,
                                     f"target {pos.target_px:.2f}" if cfg.dyn_target_atr > 0 else "no target, trailing stop",
                                     pos.stop_px, snap.price)
                    if shadow:
                        shadows[f"{sym}|{shadow.split(':')[0]}"] = pos
                        continue
                    if only_right:
                        log.info("ALERT %s: holding BOTH sides while the reversal is unclear. The wrong side is sold as soon as "
                                 "the number passes +/-%.0f", sym, cfg.decide_level)
                        journal.log_alert("BOTH_SIDES", sym, "opened", now, snap.price)
                    new_key = sym if sym not in positions else sym + "|H"
                    positions[new_key] = pos
                    protect(new_key, now)
                    save_state(positions)
                    acct[0] = None
            write_status("running", equity)
        except KeyboardInterrupt:
            stopped()
            return
        except Exception:
            log.exception("Loop error; retrying")
        except BaseException:                             # anything else ending the bot: sell first, then exit
            try:
                shutdown("Unexpected stop")
            finally:
                raise
        clear_done_closes(positions)
        try:
            time.sleep(poll_seconds)
        except KeyboardInterrupt:                         # Ctrl+C between polls
            stopped()
            return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="trade real money")
    ap.add_argument("--dry-run", action="store_true", help="log signals, send no orders")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("bot.log")])
    if a.live and os.environ.get("ALLOW_LIVE_TRADING") != "yes":
        raise SystemExit("Refusing to trade live: set ALLOW_LIVE_TRADING=yes if you really mean it.")
    import keys
    from config import load_config
    keys.load()
    if a.live and os.environ.get("APCA_LIVE_KEY_ID") and os.environ.get("APCA_LIVE_SECRET_KEY"):
        os.environ["APCA_API_KEY_ID"] = os.environ["APCA_LIVE_KEY_ID"]          # live account keys, never the paper ones
        os.environ["APCA_API_SECRET_KEY"] = os.environ["APCA_LIVE_SECRET_KEY"]
    elif a.live:
        raise SystemExit("Live mode needs your Alpaca LIVE keys: enter them in the app's Keys window.")
    run(load_config(), paper=not a.live, dry_run=a.dry_run)
