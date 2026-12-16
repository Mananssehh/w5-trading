"""Overnight-hold strategy, PAPER ACCOUNT ONLY.

Rule (tested in options_bot_tests/simple_strategies/RESULTS_2026-12-09.md):
  At the close, if SPY (or QQQ) is above its 200-day average, buy it in the closing auction;
  sell it in the next morning's opening auction. Otherwise stay in cash that night.
  Half-days are skipped (the backtest left them out).

How it trades (Alpaca paper; always paper, there is no live switch):
  ~3:40-3:49pm ET  market-on-close BUY  (if Alpaca refuses it: plain market buy at ~3:58pm)
  ~9:00-9:27am ET  market-on-open SELL  (if that misses: plain market sell just after 9:30am)
It only ever sells shares it bought itself (tracked in overnight_state.json), so it leaves the
options bot's positions alone. Fills go to overnight_journal/trades.csv.

    python overnight_paper.py status            # account, today's signal, what it holds
    python overnight_paper.py run --dry-run     # runs all day, prints what it WOULD do, sends nothing
    python overnight_paper.py run               # runs all day on the paper account
    python overnight_paper.py report            # paper results so far vs the backtest

Options: --capital 10000 (total dollars used, split evenly between SPY and QQQ)
Keys: uses APCA_API_KEY_ID / APCA_API_SECRET_KEY from your environment (or the app's Keys page),
the same paper keys the bot uses.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import keys

ET = ZoneInfo("America/New_York")
SYMBOLS = ("SPY", "QQQ")
MA_DAYS = 200
STATE_FILE = "overnight_state.json"
JOURNAL_DIR = "overnight_journal"
JOURNAL = os.path.join(JOURNAL_DIR, "trades.csv")
BACKTEST = {"avg_net_bp_per_night": 4.8, "win_rate": 0.586, "nights_in_market_per_year": 222,
            "pct_per_year": 10.6, "note": "final exam 2024-26, 2bp round-trip costs, 50/50 SPY/QQQ"}


def log(msg):
    print(f"{datetime.now(ET):%Y-%m-%d %H:%M:%S} ET  {msg}", flush=True)


# ---------- state ----------
def set_dry_run_files():
    global STATE_FILE
    STATE_FILE = "overnight_state_dryrun.json"     # a dry run never touches the real state file


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"holdings": {}, "buy_orders": {}, "sell_orders": {}, "last_buy_day": None, "fallback_buy": False}


def save_state(s):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, STATE_FILE)


def journal(row):
    os.makedirs(JOURNAL_DIR, exist_ok=True)
    new = not os.path.exists(JOURNAL)
    with open(JOURNAL, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ---------- broker ----------
class Broker:
    def __init__(self, dry_run):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient
        keys.load()
        k, s = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
        if not k or not s:
            sys.exit("No Alpaca paper keys found (APCA_API_KEY_ID / APCA_API_SECRET_KEY).")
        self.trading = TradingClient(k, s, paper=True)          # hard-wired to paper
        self.data = StockHistoricalDataClient(k, s)
        self.dry = dry_run

    def today_session(self):
        """(open, close) datetimes in ET for today, or None if the market is closed today."""
        from alpaca.trading.requests import GetCalendarRequest
        today = datetime.now(ET).date()
        cal = self.trading.get_calendar(GetCalendarRequest(start=today, end=today))
        if not cal or cal[0].date != today:
            return None
        c = cal[0]
        op = c.open if isinstance(c.open, datetime) else datetime.combine(today, c.open)
        cl = c.close if isinstance(c.close, datetime) else datetime.combine(today, c.close)
        return op.replace(tzinfo=ET) if op.tzinfo is None else op, cl.replace(tzinfo=ET) if cl.tzinfo is None else cl

    def price(self, sym):
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestTradeRequest
        r = self.data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym, feed=DataFeed.IEX))
        return float(r[sym].price)

    def daily_closes(self, sym, n=MA_DAYS + 20):
        """Completed daily closes before today (oldest first)."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        end = datetime.now(ET).replace(hour=0, minute=0, second=0, microsecond=0)
        req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Day, start=end - timedelta(days=int(n * 1.6)),
                               end=end, feed=DataFeed.SIP, adjustment=Adjustment.SPLIT)
        df = self.data.get_stock_bars(req).df
        if hasattr(df.index, "levels"):
            df = df.xs(sym, level="symbol")
        return [float(x) for x in df["close"].values]

    def signal(self, sym):
        """(above_ma, price, ma). MA includes the current price as today's close, like the backtest."""
        closes = self.daily_closes(sym)
        px = self.price(sym)
        if len(closes) < MA_DAYS - 1:
            return None, px, None
        ma = (sum(closes[-(MA_DAYS - 1):]) + px) / MA_DAYS
        return px > ma, px, ma

    def position_qty(self, sym):
        try:
            return int(float(self.trading.get_open_position(sym).qty))
        except Exception:                                      # noqa: BLE001 - no position
            return 0

    def order(self, sym, qty, buy, tif):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        side = "BUY" if buy else "SELL"
        if self.dry:
            log(f"[dry run] would send {side} {qty} {sym} market, time-in-force {tif}")
            return "dry-run"
        o = self.trading.submit_order(MarketOrderRequest(symbol=sym, qty=qty, side=OrderSide.BUY if buy else OrderSide.SELL,
                                                         time_in_force=getattr(TimeInForce, tif)))
        log(f"sent {side} {qty} {sym} market {tif}: order {o.id}")
        return str(o.id)

    def fill(self, order_id):
        """(status, filled_qty, avg_price)"""
        if order_id == "dry-run":
            return "dry-run", 0, None
        o = self.trading.get_order_by_id(order_id)
        st = str(o.status.value if hasattr(o.status, "value") else o.status)
        return st, int(float(o.filled_qty or 0)), float(o.filled_avg_price) if o.filled_avg_price else None


# ---------- strategy steps ----------
def do_buys(b, st, capital, tif):
    today = datetime.now(ET).date().isoformat()
    per = capital / len(SYMBOLS)
    for sym in SYMBOLS:
        if sym in st["holdings"] or sym in st["buy_orders"]:
            continue
        above, px, ma = b.signal(sym)
        if above is None:
            log(f"{sym}: not enough history for the 200-day average, skipping")
            continue
        if not above:
            log(f"{sym}: {px:.2f} is below its 200-day average {ma:.2f}: no trade tonight")
            continue
        qty = math.floor(per / px)
        if qty < 1:
            continue
        log(f"{sym}: {px:.2f} above 200-day average {ma:.2f}: buying {qty} at the close")
        try:
            oid = b.order(sym, qty, True, tif)
        except Exception as e:                                 # noqa: BLE001
            log(f"{sym}: {tif} buy refused ({e}); will try a plain market buy at 3:58pm")
            st["fallback_buy"] = True
            continue
        st["buy_orders"][sym] = {"id": oid, "qty": qty, "signal_px": px, "ma": round(ma, 2), "day": today}
    st["last_buy_day"] = today
    save_state(st)


def check_buys(b, st):
    for sym, o in list(st["buy_orders"].items()):
        status, q, avg = b.fill(o["id"])
        if status == "dry-run":       # pretend it filled at the signal price so the morning step can be shown
            st["holdings"][sym] = {"qty": o["qty"], "px_in": o["signal_px"], "day_in": o["day"]}
            st["buy_orders"].pop(sym)
            continue
        if q > 0 and status in ("filled", "canceled", "expired", "done_for_day", "partially_filled"):
            st["holdings"][sym] = {"qty": q, "px_in": avg, "day_in": o["day"]}
            st["buy_orders"].pop(sym)
            log(f"{sym}: bought {q} at {avg:.2f}")
        elif status in ("canceled", "expired", "rejected"):
            st["buy_orders"].pop(sym)
            log(f"{sym}: buy order {status}, nothing bought")
    save_state(st)


def do_sells(b, st, tif):
    for sym, h in st["holdings"].items():
        if sym in st["sell_orders"]:
            continue
        qty = min(h["qty"], b.position_qty(sym)) if not b.dry else h["qty"]
        if qty < 1:
            log(f"{sym}: expected {h['qty']} shares but the account holds none; dropping it from the state file")
            st["sell_orders"][sym] = {"id": None, "qty": 0}
            continue
        try:
            st["sell_orders"][sym] = {"id": b.order(sym, qty, False, tif), "qty": qty}
        except Exception as e:                                 # noqa: BLE001
            log(f"{sym}: {tif} sell refused ({e}); will sell at market after the open")
    save_state(st)


def check_sells(b, st):
    for sym, o in list(st["sell_orders"].items()):
        h = st["holdings"].get(sym)
        if o["id"] is None:
            st["holdings"].pop(sym, None); st["sell_orders"].pop(sym)
            continue
        status, q, avg = b.fill(o["id"])
        if status == "dry-run":
            st["holdings"].pop(sym, None); st["sell_orders"].pop(sym)
            continue
        if status == "filled" and h:
            ret_bp = 1e4 * (avg / h["px_in"] - 1) if h.get("px_in") else None
            journal({"day_in": h["day_in"], "day_out": datetime.now(ET).date().isoformat(), "sym": sym, "qty": q,
                     "px_in": h["px_in"], "px_out": avg, "ret_bp": round(ret_bp, 2) if ret_bp is not None else "",
                     "pnl": round(q * (avg - h["px_in"]), 2) if h.get("px_in") else ""})
            log(f"{sym}: sold {q} at {avg:.2f} ({ret_bp:+.1f} bp)")
            st["holdings"].pop(sym); st["sell_orders"].pop(sym)
        elif status in ("canceled", "expired", "rejected"):
            log(f"{sym}: opening sell {status}; will sell at market")
            st["sell_orders"].pop(sym)
    save_state(st)


def run(dry_run, capital):
    b = Broker(dry_run)
    if dry_run:
        set_dry_run_files()
    st = load_state()
    log(f"overnight strategy started on the PAPER account{' (dry run: no orders)' if dry_run else ''}, "
        f"capital ${capital:,.0f}. Holding: {st['holdings'] or 'nothing'}")
    session, session_day = None, None
    while True:
        now = datetime.now(ET)
        if session_day != now.date():
            session, session_day = b.today_session(), now.date()
            st["fallback_buy"] = False
            if session is None:
                log("market closed today")
        if session:
            op, cl = session
            full_day = cl.hour == 16
            hm = now.hour * 60 + now.minute
            # morning: sell what we hold in the opening auction, else at market after the open
            if st["holdings"]:
                if 9 * 60 <= hm < 9 * 60 + 28:
                    do_sells(b, st, "OPG")
                elif now >= op + timedelta(minutes=1) and now < cl:
                    do_sells(b, st, "DAY")
                if st["sell_orders"] and now >= op:
                    check_sells(b, st)
            # afternoon: buy in the closing auction if above the 200-day average
            if full_day and st["last_buy_day"] != now.date().isoformat() and not st["holdings"]:
                if 15 * 60 + 40 <= hm < 15 * 60 + 49:
                    do_buys(b, st, capital, "CLS")
            if full_day and st["fallback_buy"] and 15 * 60 + 58 <= hm < 16 * 60:
                st["fallback_buy"] = False
                st["last_buy_day"] = None
                do_buys(b, st, capital, "DAY")
            if st["buy_orders"] and now >= cl + timedelta(minutes=5):
                check_buys(b, st)
        time.sleep(20)


def status(capital):
    b = Broker(dry_run=True)
    st = load_state()
    acct = b.trading.get_account()
    print(f"Paper account equity ${float(acct.equity):,.2f}. Strategy capital ${capital:,.0f}.")
    print(f"Holding overnight: {st['holdings'] or 'nothing'}   pending: buys {st['buy_orders'] or '-'} sells {st['sell_orders'] or '-'}")
    for sym in SYMBOLS:
        above, px, ma = b.signal(sym)
        if ma is None:
            print(f"{sym}: not enough history"); continue
        print(f"{sym}: {px:.2f}, 200-day average {ma:.2f} -> {'BUY at the close' if above else 'no trade'} (if it holds at 3:45pm)")


def report():
    if not os.path.exists(JOURNAL):
        print("No paper trades yet.")
        return
    with open(JOURNAL) as f:
        rows = [r for r in csv.DictReader(f) if r["ret_bp"]]
    if not rows:
        print("No completed paper trades yet.")
        return
    bp = [float(r["ret_bp"]) for r in rows]
    nights = sorted({r["day_out"] for r in rows})
    print(f"Paper: {len(rows)} trades over {len(nights)} nights, avg {sum(bp)/len(bp):+.1f} bp per trade "
          f"(after real fills), won {100*sum(x > 0 for x in bp)/len(bp):.0f}%, P&L ${sum(float(r['pnl']) for r in rows):,.2f}")
    print(f"Backtest expectation: avg {BACKTEST['avg_net_bp_per_night']:+.1f} bp per trade, won {100*BACKTEST['win_rate']:.0f}% "
          f"({BACKTEST['note']}). Single nights swing ~+/-50-100 bp, so judge it after 3+ months, not days.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "status", "report"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--capital", type=float, default=10000)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.dry_run, a.capital)
    elif a.cmd == "status":
        status(a.capital)
    else:
        report()
