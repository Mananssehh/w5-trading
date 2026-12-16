"""Desktop app for the options bot. Start it from the bot's folder:

    python app.py

  * Keys window      Alpaca and Schwab keys (stored in keys.json on this computer)
  * Dashboard        live -100..+100 number per symbol, open trades, closed trades,
                     Start / Stop / Pause / Close all, and the bot's log
  * Settings         every setting in config.py, grouped, with its explanation

Uses only Tkinter, which comes with Python. The bot runs as a separate
program started from here; the app reads what it writes (live_status.json,
journal/, bot.log) and sends it instructions through control.json.
"""
import dataclasses
import json
import os
import re
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import keys
from config import SETTINGS_FILE, Config
from control import read_control, write_control

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
STATUS_FILE = "live_status.json"
TRADES_FILE = os.path.join("journal", "trades.jsonl")
LOG_FILE = "bot.log"
REFRESH_MS = 2000

BG, PANEL, TEXT, MUTED = "#15181e", "#1e232b", "#e6e8eb", "#8b93a1"
GREEN, RED, AMBER, LINE = "#3fb950", "#f85149", "#d29922", "#2d333b"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_trades():
    out = []
    try:
        with open(TRADES_FILE) as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return out


def tail(path, n=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 60000))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def number_colour(v):
    if v is None:
        return MUTED
    return GREEN if v >= 25 else RED if v <= -25 else AMBER


def settings_layout():
    """[(section, [(field, help text)])] read from config.py, in file order."""
    sections, cur, last = [], None, None
    src = open("config.py").read().split("\n")
    names = {f.name for f in dataclasses.fields(Config)}
    in_class = False
    for line in src:
        if line.startswith("class Config"):
            in_class = True
            continue
        if not in_class:
            continue
        if line and not line.startswith(" "):
            break
        m = re.match(r"\s{4}# ---- (.*?) -*\s*$", line)
        if m:
            cur = (m.group(1).strip(), [])
            sections.append(cur)
            last = None
            continue
        m = re.match(r"\s{4}(\w+)\s*:\s*[^=]+=.*?(?:#\s*(.*))?$", line)
        if m and m.group(1) in names:
            if cur is None:
                cur = ("general", [])
                sections.append(cur)
            last = [m.group(1), (m.group(2) or "").strip()]
            cur[1].append(last)
            continue
        m = re.match(r"\s+#\s*(.*)$", line)
        if m and last is not None and line.index("#") > 20:      # continuation of the previous field's comment
            last[1] = (last[1] + " " + m.group(1).strip()).strip()
        elif m:
            last = None
    return [(s, [tuple(x) for x in f]) for s, f in sections if f]


# --------------------------------------------------------------------------
# Keys window
# --------------------------------------------------------------------------
class KeysWindow(tk.Toplevel):
    def __init__(self, app, first_time=False):
        super().__init__(app)
        self.app = app
        self.title("Keys")
        self.configure(bg=BG, padx=24, pady=20)
        self.resizable(False, False)
        self.transient(app)
        tk.Label(self, text="Account keys", font=("Segoe UI", 16, "bold"), bg=BG, fg=TEXT).grid(row=0, column=0, columnspan=3, sticky="w")
        tk.Label(self, text="Saved only on this computer, in keys.json. Leave a box empty to keep what is saved.",
                 bg=BG, fg=MUTED, wraplength=440, justify="left").grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 14))
        saved = keys.read()
        self.entries = {}
        r = 2
        for group, names in (("Alpaca PAPER account (practice, required)", ["APCA_API_KEY_ID", "APCA_API_SECRET_KEY"]),
                             ("Alpaca LIVE account (real money, only for Live mode)", ["APCA_LIVE_KEY_ID", "APCA_LIVE_SECRET_KEY"]),
                             ("Schwab (real-time data, optional)", ["SCHWAB_APP_KEY", "SCHWAB_APP_SECRET"])):
            tk.Label(self, text=group, font=("Segoe UI", 11, "bold"), bg=BG, fg=TEXT).grid(row=r, column=0, columnspan=3, sticky="w", pady=(8, 4))
            r += 1
            for name in names:
                tk.Label(self, text=keys.FIELDS[name], bg=BG, fg=MUTED, width=18, anchor="w").grid(row=r, column=0, sticky="w")
                e = tk.Entry(self, show="•", width=40, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
                e.grid(row=r, column=1, pady=3, ipady=4)
                v = saved.get(name) or os.environ.get(name, "")
                state = f"saved …{v[-4:]}" if v else "not set"
                tk.Label(self, text=state, bg=BG, fg=GREEN if v else RED, width=12, anchor="w").grid(row=r, column=2, padx=(8, 0))
                self.entries[name] = e
                r += 1
        self.show = tk.BooleanVar(value=False)
        tk.Checkbutton(self, text="Show what I type", variable=self.show, command=self._toggle, bg=BG, fg=MUTED,
                       selectcolor=PANEL, activebackground=BG).grid(row=r, column=1, sticky="w", pady=(6, 0))
        r += 1
        days = None
        try:
            import schwab_feed
            age = schwab_feed.token_age_days()
            days = None if age is None else schwab_feed.TOKEN_DAYS - age
        except Exception:
            pass
        sch = ("Schwab sign-in: not done yet" if days is None else
               f"Schwab sign-in: {days:.1f} days left" if days > 0 else "Schwab sign-in: expired")
        tk.Label(self, text=sch, bg=BG, fg=GREEN if days and days > 1 else AMBER).grid(row=r, column=0, columnspan=2, sticky="w", pady=(14, 0))
        r += 1
        bar = tk.Frame(self, bg=BG)
        bar.grid(row=r, column=0, columnspan=3, sticky="e", pady=(16, 0))
        ttk.Button(bar, text="Sign in to Schwab (weekly)", command=self.schwab_login).pack(side="left", padx=4)
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=4)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="left", padx=4)
        if first_time:
            self.grab_set()

    def _toggle(self):
        for e in self.entries.values():
            e.configure(show="" if self.show.get() else "•")

    def save(self):
        keys.save({k: e.get() for k, e in self.entries.items()})
        keys.load()
        messagebox.showinfo("Keys", "Saved. They are used the next time the bot starts.", parent=self)
        self.destroy()
        self.app.keys_window()

    def schwab_login(self):
        self.save_quiet()
        if not keys.read().get("SCHWAB_APP_KEY") or not keys.read().get("SCHWAB_APP_SECRET"):
            messagebox.showwarning("Schwab", "Enter and save the Schwab app key and secret first.", parent=self)
            return
        env = dict(os.environ, **keys.read())
        subprocess.Popen([sys.executable, "schwab_login.py"], cwd=HERE, env=env)
        messagebox.showinfo("Schwab", "A browser window opens on Schwab's sign-in page. Sign in and press Allow.\n\n"
                            "If the browser then says the page is not private, choose Advanced, then Proceed "
                            "(it is a page on your own computer).", parent=self)

    def save_quiet(self):
        keys.save({k: e.get() for k, e in self.entries.items()})
        keys.load()


# --------------------------------------------------------------------------
# Settings tab
# --------------------------------------------------------------------------
class SettingsTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.defaults = Config()
        self.saved = read_json(SETTINGS_FILE, {}) or {}
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(top, text="Settings", font=("Segoe UI", 15, "bold"), bg=BG, fg=TEXT).pack(side="left")
        tk.Label(top, text="Changes apply when the bot is next started.  Changed values are in yellow.",
                 bg=BG, fg=MUTED).pack(side="left", padx=12)
        ttk.Button(top, text="Reset all to defaults", command=self.reset).pack(side="right", padx=4)
        ttk.Button(top, text="Save", command=self.save).pack(side="right", padx=4)
        self.search = tk.StringVar()
        s = tk.Frame(self, bg=BG)
        s.pack(fill="x", padx=16)
        tk.Label(s, text="Find:", bg=BG, fg=MUTED).pack(side="left")
        e = tk.Entry(s, textvariable=self.search, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat", width=30)
        e.pack(side="left", padx=6, ipady=3)
        self.search.trace_add("write", lambda *a: self.build())

        wrap = tk.Frame(self, bg=BG)
        wrap.pack(fill="both", expand=True, padx=16, pady=8)
        self.canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-3, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(3, "units"))
        self.layout = settings_layout()
        self.vars = {}
        self.build()

    def _wheel(self, e):
        if self.winfo_ismapped():
            self.canvas.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units")

    def value(self, name):
        return self.saved.get(name, getattr(self.defaults, name))

    def build(self):
        for name, (kind, var) in list(self.vars.items()):     # keep anything typed before rebuilding
            try:
                self.saved_pending = getattr(self, "saved_pending", {})
                self.saved_pending[name] = var.get()
            except tk.TclError:
                pass
        for w in self.inner.winfo_children():
            w.destroy()
        self.vars = {}
        q = self.search.get().lower().strip()
        r = 0
        for section, fields in self.layout:
            shown = [(n, h) for n, h in fields if not q or q in n.lower() or q in h.lower() or q in section.lower()]
            if not shown:
                continue
            tk.Label(self.inner, text=section.capitalize(), font=("Segoe UI", 12, "bold"), bg=BG, fg=TEXT
                     ).grid(row=r, column=0, columnspan=3, sticky="w", pady=(14, 4))
            r += 1
            for name, helptext in shown:
                cur = self.value(name)
                changed = name in self.saved and self.saved[name] != getattr(self.defaults, name)
                tk.Label(self.inner, text=name, bg=BG, fg=AMBER if changed else TEXT, width=28, anchor="w",
                         font=("Consolas", 10)).grid(row=r, column=0, sticky="nw", pady=2)
                pend = getattr(self, "saved_pending", {}).get(name)
                if isinstance(cur, bool):
                    var = tk.BooleanVar(value=cur if pend is None else pend)
                    w = tk.Checkbutton(self.inner, variable=var, bg=BG, selectcolor=PANEL, activebackground=BG)
                    kind = "bool"
                elif isinstance(cur, (list, dict)):
                    var = tk.StringVar(value=json.dumps(cur) if pend is None else pend)
                    w = tk.Entry(self.inner, textvariable=var, width=46, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
                    kind = "json"
                else:
                    var = tk.StringVar(value=str(cur) if pend is None else pend)
                    w = tk.Entry(self.inner, textvariable=var, width=46, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
                    kind = type(cur).__name__
                w.grid(row=r, column=1, sticky="w", pady=2, ipady=2)
                tk.Label(self.inner, text=helptext, bg=BG, fg=MUTED, wraplength=520, justify="left", anchor="w"
                         ).grid(row=r, column=2, sticky="w", padx=10)
                self.vars[name] = (kind, var)
                r += 1

    def collect(self):
        out = dict(self.saved)
        for name, (kind, var) in self.vars.items():
            raw = var.get()
            try:
                if kind == "bool":
                    v = bool(raw)
                elif kind == "json":
                    v = json.loads(raw)
                elif kind == "int":
                    v = int(float(raw))
                elif kind == "float":
                    v = float(raw)
                else:
                    v = raw
            except (ValueError, json.JSONDecodeError):
                raise ValueError(f"{name}: '{raw}' is not a valid {kind} value")
            default = getattr(self.defaults, name)
            if isinstance(default, dict) and default and isinstance(next(iter(default)), int) and isinstance(v, dict):
                v = {int(k): x for k, x in v.items()}
            if v == default:
                out.pop(name, None)
            else:
                out[name] = v
        return out

    def save(self):
        try:
            out = self.collect()
        except ValueError as e:
            messagebox.showerror("Settings", str(e))
            return
        with open(SETTINGS_FILE, "w") as f:
            json.dump(out, f, indent=1)
        self.saved, self.saved_pending = read_json(SETTINGS_FILE, {}), {}
        self.build()
        messagebox.showinfo("Settings", f"Saved ({len(out)} changed from default). Restart the bot to use them.")

    def reset(self):
        if messagebox.askyesno("Settings", "Put every setting back to its default?"):
            if os.path.exists(SETTINGS_FILE):
                os.remove(SETTINGS_FILE)
            self.saved, self.saved_pending = {}, {}
            self.build()


# --------------------------------------------------------------------------
# Dashboard tab
# --------------------------------------------------------------------------
class Gauge(tk.Frame):
    """One symbol: big number, a -100..+100 bar, recent history, and what drives it."""
    W, H = 330, 70

    def __init__(self, parent, symbol):
        super().__init__(parent, bg=PANEL, padx=14, pady=10)
        self.symbol = symbol
        head = tk.Frame(self, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text=symbol, font=("Segoe UI", 13, "bold"), bg=PANEL, fg=TEXT).pack(side="left")
        self.price = tk.Label(head, text="", bg=PANEL, fg=MUTED)
        self.price.pack(side="left", padx=8)
        self.word = tk.Label(head, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 10, "bold"))
        self.word.pack(side="right")
        self.num = tk.Label(self, text="--", font=("Segoe UI", 30, "bold"), bg=PANEL, fg=MUTED)
        self.num.pack(anchor="w")
        self.bar = tk.Canvas(self, width=self.W, height=14, bg=PANEL, highlightthickness=0)
        self.bar.pack(pady=(0, 6))
        self.chart = tk.Canvas(self, width=self.W, height=self.H, bg=BG, highlightthickness=0)
        self.chart.pack()
        self.drivers = tk.Label(self, text="", bg=PANEL, fg=MUTED, wraplength=self.W, justify="left", anchor="w")
        self.drivers.pack(fill="x", pady=(6, 0))
        self.flow = tk.Label(self, text="", bg=PANEL, fg=MUTED, wraplength=self.W, justify="left", anchor="w", font=("Segoe UI", 9))
        self.flow.pack(fill="x")

    def update(self, d):
        v = d.get("number") if d else None
        c = number_colour(v)
        self.num.configure(text="--" if v is None else f"{v:+.0f}", fg=c)
        self.word.configure(text="" if v is None else "BULLISH" if v >= 25 else "BEARISH" if v <= -25 else "NEUTRAL", fg=c)
        self.price.configure(text="" if not d or d.get("price") is None else f"{d['price']:.2f}   RSI {d.get('rsi') or 0:.0f}")
        W = self.W
        self.bar.delete("all")
        self.bar.create_rectangle(0, 4, W, 10, fill=LINE, outline="")
        for lvl in (-25, 25):
            x = W / 2 + lvl / 100 * W / 2
            self.bar.create_line(x, 0, x, 14, fill=MUTED)
        self.bar.create_line(W / 2, 0, W / 2, 14, fill=TEXT)
        if v is not None:
            x = W / 2 + v / 100 * W / 2
            self.bar.create_rectangle(min(x, W / 2), 4, max(x, W / 2), 10, fill=c, outline="")
        self.chart.delete("all")
        H = self.H
        for lvl in (25, 0, -25):
            y = H / 2 - lvl / 100 * H / 2
            self.chart.create_line(0, y, W, y, fill=LINE, dash=(2, 3) if lvl else ())
        hist = [h[1] for h in (d or {}).get("history", [])][-120:]
        if len(hist) > 1:
            pts = []
            for i, h in enumerate(hist):
                pts += [i * W / (len(hist) - 1), H / 2 - h / 100 * H / 2]
            self.chart.create_line(*pts, fill=c, width=2, smooth=True)
        self.drivers.configure(text=("Pushing it: " + ", ".join(d.get("drivers") or [])) if d else "")
        f = (d or {}).get("flow") or {}
        bits = []
        for k, label in (("flow_5m", "flow 5m"), ("flow_book", "book"), ("fut_15m", "futures 15m"), ("fut_flow_5m", "futures flow")):
            if f.get(k) is not None:
                bits.append(f"{label} {f[k]:+.2f}")
        self.flow.configure(text=("   ".join(bits) + (f"   ({f.get('flow_source')})" if f.get("flow_source") else "")) if bits else "")


class Dashboard(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.app = app
        # ---- status and controls
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 8))
        self.state = tk.Label(top, text="Bot: not running", font=("Segoe UI", 13, "bold"), bg=BG, fg=MUTED)
        self.state.pack(side="left")
        self.sub = tk.Label(top, text="", bg=BG, fg=MUTED)
        self.sub.pack(side="left", padx=12)
        right = tk.Frame(top, bg=BG)
        right.pack(side="right")
        self.mode = tk.StringVar(value="paper")
        self.mode_box = ttk.Combobox(right, textvariable=self.mode, values=["paper", "dry run (no orders)", "LIVE (real money)"],
                                     width=18, state="readonly")
        self.mode_box.pack(side="left", padx=4)
        self.start_btn = ttk.Button(right, text="Start", command=app.start_bot)
        self.start_btn.pack(side="left", padx=2)
        ttk.Button(right, text="Stop", command=app.stop_bot).pack(side="left", padx=2)
        self.pause_btn = ttk.Button(right, text="Pause", command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=2)
        ttk.Button(right, text="Close all", command=self.close_all).pack(side="left", padx=2)
        # ---- symbols: add / remove
        symrow = tk.Frame(self, bg=BG)
        symrow.pack(fill="x", padx=16, pady=(0, 8))
        tk.Label(symrow, text="Symbols:", bg=BG, fg=MUTED).pack(side="left")
        self.sym_list = tk.Frame(symrow, bg=BG)
        self.sym_list.pack(side="left", padx=6)
        self.new_sym = tk.StringVar()
        e = tk.Entry(symrow, textvariable=self.new_sym, width=8, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
        e.pack(side="left", padx=(12, 4), ipady=3)
        e.bind("<Return>", lambda _e: self.add_symbol())
        ttk.Button(symrow, text="Add", command=self.add_symbol).pack(side="left")
        self.sym_note = tk.Label(symrow, text="", bg=BG, fg=AMBER)
        self.sym_note.pack(side="left", padx=10)
        self.draw_symbols()
        # ---- gauges
        self.gauge_row = tk.Frame(self, bg=BG)
        self.gauge_row.pack(fill="x", padx=16)
        self.gauges = {}
        # ---- tables
        mid = tk.Frame(self, bg=BG)
        mid.pack(fill="both", expand=True, padx=16, pady=(10, 0))
        tk.Label(mid, text="Open trades", font=("Segoe UI", 11, "bold"), bg=BG, fg=TEXT).pack(anchor="w")
        cols = ("symbol", "contract", "side", "qty", "entry", "best", "type", "number", "target", "stop", "opened")
        self.open_tv = self._table(mid, cols, 4)
        self.open_tv.bind("<Double-1>", self.close_selected)
        tk.Label(mid, text="Double-click an open trade to sell it now.", bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        head = tk.Frame(mid, bg=BG)
        head.pack(fill="x", pady=(10, 0))
        tk.Label(head, text="Closed trades", font=("Segoe UI", 11, "bold"), bg=BG, fg=TEXT).pack(side="left")
        self.summary = tk.Label(head, text="", bg=BG, fg=MUTED)
        self.summary.pack(side="left", padx=12)
        self.only_today = tk.BooleanVar(value=True)
        tk.Checkbutton(head, text="today only", variable=self.only_today, bg=BG, fg=MUTED, selectcolor=PANEL,
                       activebackground=BG, command=self.refresh_trades).pack(side="right")
        cols = ("closed", "symbol", "contract", "qty", "entry", "exit", "P/L $", "P/L %", "minutes", "type", "reason")
        self.trades_tv = self._table(mid, cols, 8)
        # ---- log
        tk.Label(self, text="Bot log", font=("Segoe UI", 11, "bold"), bg=BG, fg=TEXT).pack(anchor="w", padx=16, pady=(8, 0))
        self.log = tk.Text(self, height=8, bg=PANEL, fg=MUTED, relief="flat", font=("Consolas", 9), wrap="none")
        self.log.pack(fill="x", padx=16, pady=(0, 12))
        self.trades_seen = None

    def _table(self, parent, cols, rows):
        tv = ttk.Treeview(parent, columns=cols, show="headings", height=rows)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=150 if c in ("contract", "reason", "opened", "closed") else 70, anchor="w")
        tv.tag_configure("win", foreground=GREEN)
        tv.tag_configure("loss", foreground=RED)
        tv.pack(fill="x")
        return tv

    def draw_symbols(self):
        for w in self.sym_list.winfo_children():
            w.destroy()
        for s in self.app.symbols():
            chip = tk.Frame(self.sym_list, bg=PANEL)
            chip.pack(side="left", padx=3)
            tk.Label(chip, text=s, bg=PANEL, fg=TEXT, padx=6).pack(side="left")
            x = tk.Label(chip, text="✕", bg=PANEL, fg=MUTED, padx=4, cursor="hand2")
            x.pack(side="left")
            x.bind("<Button-1>", lambda _e, s=s: self.remove_symbol(s))

    def _save_symbols(self, syms):
        saved = read_json(SETTINGS_FILE, {}) or {}
        if syms == Config().symbols:
            saved.pop("symbols", None)
        else:
            saved["symbols"] = syms
        with open(SETTINGS_FILE, "w") as f:
            json.dump(saved, f, indent=1)
        self.app.settings.saved = saved
        self.app.settings.build()
        self.draw_symbols()
        for s in list(self.gauges):
            if s not in syms:
                self.gauges.pop(s).destroy()
        self.sym_note.configure(text="Saved. Restart the bot (Stop, then Start) to use the new list." if self.app.bot_running() else "Saved.")

    def add_symbol(self):
        s = self.new_sym.get().strip().upper()
        if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s):
            messagebox.showwarning("Symbols", "Type a stock or ETF ticker, for example AAPL or IWM.")
            return
        syms = self.app.symbols()
        if s in syms:
            return
        if s not in ("SPY", "QQQ", "SPX", "XSP", "IWM", "DIA") and not messagebox.askyesno("Add " + s, (
                f"Add {s}?\n\nThe trade number was fitted on SPY and QQQ only, so for {s} it is untested and may be "
                "less reliable. Single stocks also jump on earnings, which the event calendar does not cover. "
                "The bot needs the stock to have options with tight prices.")):
            return
        self.new_sym.set("")
        self._save_symbols(syms + [s])

    def remove_symbol(self, s):
        syms = self.app.symbols()
        if len(syms) <= 1:
            messagebox.showwarning("Symbols", "Keep at least one symbol.")
            return
        if messagebox.askyesno("Remove " + s, f"Stop trading {s}? An open {s} trade is still managed until it is sold."):
            self._save_symbols([x for x in syms if x != s])

    def toggle_pause(self):
        c = read_control()
        c["paused"] = not c["paused"]
        write_control(c)

    def close_all(self):
        if messagebox.askyesno("Close all", "Sell every open trade now?"):
            c = read_control()
            c["close"] = ["ALL"]
            write_control(c)

    def close_selected(self, _e):
        sel = self.open_tv.selection()
        if not sel:
            return
        sym = self.open_tv.item(sel[0], "values")[0]
        if messagebox.askyesno("Sell", f"Sell the open {sym} trade now?"):
            c = read_control()
            c["close"] = sorted(set(c["close"]) | {sym})
            write_control(c)

    def refresh(self):
        st = read_json(STATUS_FILE, {}) or {}
        running = self.app.bot_running()
        fresh = False
        try:
            import pandas as pd
            fresh = st and (pd.Timestamp.now(tz="America/New_York").tz_localize(None) - pd.Timestamp(st["time"])).total_seconds() < 120
        except Exception:
            pass
        paused = read_control().get("paused")
        if running or fresh:
            label = {"running": "running", "market closed": "waiting for the market to open"}.get(st.get("state"), st.get("state", "starting"))
            live = st.get("mode") == "LIVE"
            self.state.configure(text=f"{'LIVE - REAL MONEY' if live else 'Bot (' + st.get('mode', 'paper') + ')'}: {label}"
                                      f"{'  (PAUSED)' if paused else ''}", fg=RED if live else AMBER if paused else GREEN)
        else:
            self.state.configure(text="Bot: not running", fg=MUTED)
        bits = []
        if st.get("equity"):
            bits.append(f"account ${st['equity']:,.0f}")
        if st.get("time"):
            bits.append(f"updated {str(st['time'])[11:19]}")
        bits.append("Schwab data " + ("ON" if st.get("schwab") == "on" else "off"))
        if st.get("schwab_days_left") is not None:
            bits.append(f"Schwab sign-in {st['schwab_days_left']:.1f} days left")
        self.sub.configure(text="   ".join(bits))
        self.pause_btn.configure(text="Resume" if paused else "Pause")
        # gauges
        syms = st.get("symbols") or {}
        names = list(syms) or [s for s in self.app.symbols()]
        for s in names:
            if s not in self.gauges:
                g = Gauge(self.gauge_row, s)
                g.pack(side="left", padx=(0, 12), anchor="n")
                self.gauges[s] = g
        for s, g in self.gauges.items():
            g.update(syms.get(s) if fresh else None)
        # open trades
        self.open_tv.delete(*self.open_tv.get_children())
        for p in (st.get("positions") or []) if fresh else []:
            self.open_tv.insert("", "end", values=(p["symbol"], p["contract"], p["right"], p["qty"], p["entry"], p["peak"],
                                                   p["mode"], "" if p.get("number") is None else f"{p['number']:+.0f}",
                                                   p["target"], p["stop"], str(p["opened"])[5:16]))
        self.refresh_trades()
        lines = tail(LOG_FILE, 120)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("end", "\n".join(lines))
        self.log.see("end")
        self.log.configure(state="disabled")

    def refresh_trades(self):
        trades = read_trades()
        import datetime
        today = str(datetime.date.today())
        shown = [t for t in trades if not self.only_today.get() or str(t.get("exit_time", ""))[:10] == today]
        key = (len(trades), self.only_today.get())
        if key == self.trades_seen:
            return
        self.trades_seen = key
        self.trades_tv.delete(*self.trades_tv.get_children())
        for t in reversed(shown[-300:]):
            pnl = float(t.get("pnl", 0))
            self.trades_tv.insert("", "end", tags=("win" if pnl > 0 else "loss",), values=(
                str(t.get("exit_time", ""))[5:16], t.get("underlying"), t.get("contract"), t.get("qty"), t.get("entry"),
                t.get("exit"), f"{pnl:+.0f}", f"{float(t.get('ret_pct', 0)):+.1f}", t.get("minutes"), t.get("mode"), t.get("reason")))
        if shown:
            tot = sum(float(t.get("pnl", 0)) for t in shown)
            won = sum(1 for t in shown if float(t.get("pnl", 0)) > 0)
            self.summary.configure(text=f"{len(shown)} trades   {100 * won / len(shown):.0f}% won   "
                                        f"{'+' if tot >= 0 else '-'}${abs(tot):,.0f} after fees", fg=GREEN if tot >= 0 else RED)
        else:
            self.summary.configure(text="none yet", fg=MUTED)


# --------------------------------------------------------------------------
# main window
# --------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Options Bot")
        self.configure(bg=BG)
        self.geometry("1280x900")
        self.minsize(1000, 700)
        try:
            self.iconbitmap(os.path.join(HERE, "app.ico"))
        except tk.TclError:
            pass
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 6))
        style.map("TNotebook.Tab", background=[("selected", BG)], foreground=[("selected", TEXT)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=22, borderwidth=0)
        style.configure("Treeview.Heading", background=BG, foreground=MUTED, relief="flat")
        style.configure("TButton", padding=(10, 4))
        self.proc = None
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=16, pady=(8, 0))
        ttk.Button(bar, text="Keys", command=self.keys_window).pack(side="right")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.dash = Dashboard(nb, self)
        self.settings = SettingsTab(nb)
        nb.add(self.dash, text="Dashboard")
        nb.add(self.settings, text="Settings")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(200, self.tick)
        if not (keys.read().get("APCA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")):
            self.after(400, lambda: KeysWindow(self, first_time=True))

    def keys_window(self):
        for w in self.winfo_children():
            if isinstance(w, KeysWindow):
                w.lift()
                return
        KeysWindow(self)

    def symbols(self):
        saved = read_json(SETTINGS_FILE, {}) or {}
        return saved.get("symbols", Config().symbols)

    def bot_running(self):
        return self.proc is not None and self.proc.poll() is None

    def start_bot(self):
        if self.bot_running():
            messagebox.showinfo("Bot", "The bot is already running.")
            return
        saved = {**keys.read()}
        live = self.dash.mode.get().startswith("LIVE")
        need = ("APCA_LIVE_KEY_ID", "APCA_LIVE_SECRET_KEY") if live else ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")
        if not all(saved.get(k) or (not live and os.environ.get(k)) for k in need):
            messagebox.showwarning("Bot", f"Enter your Alpaca {'LIVE' if live else 'paper'} keys first (Keys button, top right).")
            self.keys_window()
            return
        if live and not self.confirm_live():
            return
        env = dict(os.environ, **saved)
        if live:                                             # the bot reads these names; point them at the live account
            env["APCA_API_KEY_ID"], env["APCA_API_SECRET_KEY"] = saved["APCA_LIVE_KEY_ID"], saved["APCA_LIVE_SECRET_KEY"]
            env["ALLOW_LIVE_TRADING"] = "yes"
        else:
            env.pop("ALLOW_LIVE_TRADING", None)
        c = read_control()
        c["stop"] = False
        write_control(c)
        args = [sys.executable, "bot.py"] + (["--dry-run"] if self.dash.mode.get().startswith("dry") else
                                             ["--live"] if live else [])
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(args, cwd=HERE, env=env, creationflags=flags,
                                     stdout=subprocess.DEVNULL, stderr=open("bot_errors.log", "a"))

    def confirm_live(self):
        """Real money: the user has to type LIVE."""
        win = tk.Toplevel(self)
        win.title("Start with REAL money")
        win.configure(bg=BG, padx=24, pady=20)
        win.transient(self)
        win.grab_set()
        tk.Label(win, text="You are about to trade with REAL money", font=("Segoe UI", 14, "bold"), bg=BG, fg=RED).pack(anchor="w")
        tk.Label(win, bg=BG, fg=TEXT, justify="left", wraplength=460, text=(
            "The bot will place real orders in your Alpaca live account, using the LIVE keys.\n\n"
            "In every historical test this strategy lost money on average after costs. Options can lose "
            "their whole value in minutes. Start small: lower risk_per_trade_pct and max_daily_risk_pct in "
            "Settings first.\n\nType LIVE to continue.")).pack(anchor="w", pady=(8, 10))
        word = tk.StringVar()
        e = tk.Entry(win, textvariable=word, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat", width=20)
        e.pack(anchor="w", ipady=4)
        e.focus_set()
        ok = {"v": False}

        def go():
            if word.get().strip() == "LIVE":
                ok["v"] = True
                win.destroy()
            else:
                messagebox.showwarning("Live", "Type LIVE in capitals to continue, or press Cancel.", parent=win)
        bar = tk.Frame(win, bg=BG)
        bar.pack(anchor="e", pady=(14, 0))
        ttk.Button(bar, text="Cancel", command=win.destroy).pack(side="left", padx=4)
        ttk.Button(bar, text="Start LIVE trading", command=go).pack(side="left", padx=4)
        self.wait_window(win)
        return ok["v"]

    def stop_bot(self):
        c = read_control()
        c["stop"] = True
        write_control(c)
        messagebox.showinfo("Bot", "Stopping (within about 15 seconds). While the market is open, any open trades are "
                            "sold first (setting close_on_stop).")

    def tick(self):
        try:
            self.dash.refresh()
        except Exception as e:                    # keep the window alive whatever a file contains
            self.dash.sub.configure(text=f"display error: {e}")
        self.after(REFRESH_MS, self.tick)

    def on_close(self):
        if self.bot_running():
            choice = messagebox.askyesnocancel("Quit", "The bot is running.\n\nYes = stop the bot and quit\n"
                                               "No = quit this window and leave the bot running\nCancel = stay")
            if choice is None:
                return
            if choice:
                c = read_control()
                c["stop"] = True
                write_control(c)
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
