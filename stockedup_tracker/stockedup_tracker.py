"""
StockedUp call tracker (paper only, places no orders).

Each evening StockedUp posts a "get ready for tomorrow" video. This tool:
  1. update  - finds new videos, downloads the auto-captions, and pulls out every
               concrete call it can find ("SPY bullish above 570, target 577",
               "puts on NVDA under 180", ...) into calls.csv, timestamped BEFORE the
               next session, so nothing is judged with hindsight.
  2. log     - lets you add a call by hand after watching (for calls the parser misses).
  3. score   - checks every call against what the stock actually did the next
               session(s) and writes scores.csv.
  reparse    - re-read saved transcripts after the call reader improves.
  4. report  - hit rate, average move in the called direction, and the same numbers
               for a coin-flip baseline, so you can see if there is an edge.

Run it on your Mac (YouTube and Yahoo are reachable there):
    pip install yt-dlp yfinance pandas youtube-transcript-api
    python stockedup_tracker.py update      # every evening after ~6 pm ET
    python stockedup_tracker.py score       # any time after the next close
    python stockedup_tracker.py report
"""
import argparse, csv, datetime as dt, json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHANNEL = "https://www.youtube.com/@StockedUp/videos"
VIDEOS_CSV, CALLS_CSV, SCORES_CSV = DATA / "videos.csv", DATA / "calls.csv", DATA / "scores.csv"
TRANSCRIPTS = DATA / "transcripts"

CALL_FIELDS = ["video_id", "video_date", "ticker", "direction", "trigger", "level", "target", "stop", "source", "quote"]

# Spoken company names -> ticker (captions say "Nvidia", not "NVDA")
NAMES = {
    "s&p": "SPY", "s and p": "SPY", "spy": "SPY", "spx": "SPY", "the spy": "SPY", "qqq": "QQQ", "triple q": "QQQ",
    "nasdaq": "QQQ", "iwm": "IWM", "russell": "IWM", "dow": "DIA", "nvidia": "NVDA", "apple": "AAPL",
    "microsoft": "MSFT", "tesla": "TSLA", "amazon": "AMZN", "google": "GOOGL", "alphabet": "GOOGL", "meta": "META",
    "palantir": "PLTR", "palunteer": "PLTR", "amd": "AMD", "broadcom": "AVGO", "netflix": "NFLX", "boeing": "BA",
    "coinbase": "COIN", "microstrategy": "MSTR", "strategy": "MSTR", "micron": "MU", "oracle": "ORCL",
    "coreweave": "CRWV", "nebius": "NBIS", "crowdstrike": "CRWD", "palo alto": "PANW", "cloudflare": "NET",
    "costco": "COST", "adobe": "ADBE", "eli lilly": "LLY", "lilly": "LLY", "novo": "NVO", "hims": "HIMS",
    "super micro": "SMCI", "intel": "INTC", "salesforce": "CRM", "snowflake": "SNOW", "jpmorgan": "JPM",
    "bitcoin": "BTC-USD", "gold": "GLD", "oil": "USO", "crude": "USO", "vix": "^VIX", "moderna": "MRNA",
}
NOT_TICKERS = {"I", "A", "THE", "AND", "CEO", "CPI", "PPI", "FED", "FOMC", "GDP", "PCE", "AI", "US", "USA", "IPO", "ETF",
               "OK", "SO", "AT", "ON", "TO", "IN", "OF", "IS", "IT", "BE", "OR", "BY", "IF", "AM", "PM", "ET", "EST",
               "DTE", "ATH", "EPS", "YOY", "QOQ", "SEC", "DOJ", "FBI", "NSA", "CIA", "UK", "EU", "NFP", "VWAP", "RSI",
               "MACD", "EMA", "SMA", "DMA", "ANT", "TV", "YT", "LOL", "WE", "MY", "HE", "NO", "UP", "GO", "DO",
               "COVID", "OPEC", "GDP", "WSJ", "CNBC", "NYSE", "LG", "JP", "CEO", "CFO", "DC", "AH", "UM", "UH"}

BULL = r"(bullish|long|calls?|buy(?:ing)?|break(?:s|ing)? (?:out )?above|reclaim(?:s|ing)?|hold(?:s|ing)? above|over|above|upside|bounce)"
BEAR = r"(bearish|short|puts?|sell(?:ing)?|break(?:s|ing)? (?:down )?below|lose[s]?|losing|under|below|downside|rejection|reject(?:s|ed)?)"
NUM = r"\$?(\d{1,6}(?:[.,]\d{1,2})?)"


# ---------------------------------------------------------------- helpers
def read_csv(p):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []

def write_csv(p, rows, fields):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def to_float(s):
    try: return float(str(s).replace(",", ""))
    except (TypeError, ValueError): return None


# ---------------------------------------------------------------- 1. fetch
def list_new_videos(limit):
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--playlist-end", str(limit),
                          "--print", "%(id)s\t%(title)s", CHANNEL], capture_output=True, text=True, timeout=300)
    if out.returncode:
        sys.exit("yt-dlp failed:\n" + out.stderr[-1500:])
    return [l.split("\t", 1) for l in out.stdout.strip().splitlines() if "\t" in l]

def video_date(vid):
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--skip-download", "--print", "%(timestamp)s|%(upload_date)s",
                          f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, timeout=120)
    ts, ud = (out.stdout.strip().split("|") + ["", ""])[:2]
    if ts.isdigit():  # publish time in US/Eastern decides which session is "tomorrow"
        return dt.datetime.fromtimestamp(int(ts), dt.timezone(dt.timedelta(hours=-5))).isoformat(timespec="minutes")
    return f"{ud[:4]}-{ud[4:6]}-{ud[6:]}T18:00" if len(ud) == 8 else dt.datetime.now().isoformat(timespec="minutes")

def fetch_transcript(vid):
    """Auto-captions as plain text. Tries youtube-transcript-api, then yt-dlp."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        api = YouTubeTranscriptApi()
        fetched = api.fetch(vid, languages=["en"]) if hasattr(api, "fetch") else YouTubeTranscriptApi.get_transcript(vid, ["en"])
        return " ".join((s.text if hasattr(s, "text") else s["text"]) for s in fetched)
    except Exception as e:
        print(f"   transcript-api failed ({type(e).__name__}), trying yt-dlp")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "yt_dlp", "--skip-download", "--write-auto-subs", "--write-subs",
                        "--sub-langs", "en.*,en", "--sub-format", "json3", "-o", f"{d}/%(id)s",
                        f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, timeout=300)
        for f in Path(d).glob("*.json3"):
            j = json.load(open(f))
            return " ".join("".join(s.get("utf8", "") for s in e.get("segs", [])) for e in j.get("events", []))
    return ""


# ---------------------------------------------------------------- 2. extract
def find_ticker(text, last=True):
    """Ticker mentioned in text: the LAST mention (closest before a call) or the first one after it."""
    t, hits = text.lower(), []
    hits += [(m.start(), m.group(1).upper()) for m in re.finditer(r"\$([a-z]{1,5})\b", t)]
    for name, tk in NAMES.items():
        hits += [(m.start(), tk) for m in re.finditer(rf"(?<![a-z]){re.escape(name)}(?![a-z])", t)]
    hits += [(m.start(), m.group(1)) for m in re.finditer(r"\b([A-Z]{2,5})\b", text) if m.group(1) not in NOT_TICKERS]
    if not hits: return None
    return (max if last else min)(hits)[1]

NUMX = r"\$?(\d{1,6}(?:\.\d{1,2})?)(?![\d:]|[.,]\d)(?!\s*(?:%|percent|trading days|days|years|strike|billion|million|trillion|k\b|times|day moving|week|month))"
FORWARD = r"\b(if|tomorrow|watch|could|would|look(?:ing)? for|i think|i like|eyeing|next)\b"
TRIG_BULL = [rf"(?:break(?:s|ing)?(?: out)?(?: back)?(?: (?:above|over|past|through))|breakout (?:above|past|over)|reclaim(?:s|ing)?|push(?:es)? (?:above|past|through)|get(?:s)? (?:back )?(?:above|over)|close(?:s)? above|hold(?:s)? above)\s+{NUMX}",
             rf"{NUMX}\s+break(?:s)?(?: out)?\s+(?:to the upside|higher|up)"]
TRIG_BEAR = [rf"(?:break(?:s|ing)?(?: down)? (?:below|under)|fall(?:s|ing)? (?:back )?(?:under|below)|drop(?:s|ping)? (?:under|below)|los(?:e|es|ing)|close(?:s)? below|break(?:s)? down (?:through|below))\s+{NUMX}",
             rf"{NUMX}\s+break(?:s)?\s+(?:down|to the downside|lower)"]
TARGET = rf"(?:towards?|target(?:s)?(?: of)?|up to|down to|watch (?:out )?for|move to)\s+(?:the\s+)?(?:(?:next|main|big|major|huge)\s+)?(?:(?:resistance|support)\s+)?(?:(?:zone|level)\s+)?(?:at\s+|of\s+|around\s+)?{NUMX}"

def normalize(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b(\d):(\d{2})(\.\d+)?\b", lambda m: m.group(1) + m.group(2) + (m.group(3) or ""), text)  # '7:20' -> '720'
    return re.sub(r"(\d),(\d{3})\b", r"\1\2", text)

def extract_calls(text, vid, vdate):
    """Find two kinds of statements in a caption transcript:
      - trigger calls:  'if SPY breaks 741 we could push to 744'  (direction, level, target)
      - levels:         'good support at 719 to 720' / 'resistance around 725'
    The ticker is the one named in the sentence, else the one from the sentence before."""
    sents = re.split(r"(?<=[.?!])\s+|\s*>>\s*", normalize(text))
    calls, seen, ctx_tk = [], set(), None
    def add(**kw):
        if kw["level"] is None or (1990 <= kw["level"] <= 2035 and kw["level"] == int(kw["level"])): return
        key = (kw["ticker"], kw["direction"], kw["trigger"], kw["level"])
        if key not in seen:
            seen.add(key)
            calls.append(dict(video_id=vid, video_date=vdate, source="auto", **kw))
    for i, sent in enumerate(sents):
        low = sent.lower()
        tk = find_ticker(sent) or ctx_tk
        if find_ticker(sent): ctx_tk = tk
        if not tk or not re.search(r"\d", sent) or re.search(r"member of the day|big money trade|strike|shout out", low):
            continue
        tail = low + " " + (sents[i + 1].lower() if i + 1 < len(sents) else "")
        if re.search(FORWARD, low):
            for direction, pats in (("bull", TRIG_BULL), ("bear", TRIG_BEAR)):
                for pat in pats:
                    for m in re.finditer(pat, low):
                        lvl = to_float(m.group(1))
                        t = re.search(TARGET, tail[m.end():])
                        add(ticker=tk, direction=direction, trigger="above" if direction == "bull" else "below",
                            level=lvl, target=to_float(t.group(1)) if t else "", stop="", quote=sent[:300])
        for kind in ("support", "resistance"):
            if kind in low and not re.search(r"\b(in|from|since) (19|20)\d\d\b", low):
                m = re.search(rf"{kind}[^.]{{0,60}}?{NUMX}", low) or re.search(rf"{NUMX}[^.]{{0,25}}?{kind}", low)
                if m:
                    add(ticker=tk, direction="bull" if kind == "support" else "bear", trigger=kind,
                        level=to_float(m.group(1)), target="", stop="", quote=sent[:300])
    return calls


# ---------------------------------------------------------------- 3. score
_px = {}
def prices(ticker, start, end):
    """Daily bars (date, open, high, low, close). Cached per run."""
    if ticker not in _px:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        if hasattr(df.columns, "levels"): df.columns = df.columns.get_level_values(0)
        _px[ticker] = [(d.date(), r.Open, r.High, r.Low, r.Close) for d, r in df.iterrows()]
    return _px[ticker]

def sanity_level(level, last_close):
    """Captions often say '570' for SPY 570 but also '5' for 5%. Ignore levels far from price."""
    return last_close and 0.7 * last_close <= level <= 1.3 * last_close

def score_call(c, bars_fn=prices, horizon=1):
    vdate = dt.datetime.fromisoformat(c["video_date"])
    asof = vdate.date() if vdate.hour >= 16 or vdate.weekday() >= 5 else vdate.date() - dt.timedelta(days=1)
    bars = bars_fn(c["ticker"], (asof - dt.timedelta(days=10)).isoformat(), (asof + dt.timedelta(days=15)).isoformat())
    prior = [b for b in bars if b[0] <= asof]
    after = [b for b in bars if b[0] > asof][:horizon]
    if not prior or len(after) < horizon: return None
    last_close = prior[-1][4]
    sign = 1 if c["direction"] == "bull" else -1
    lvl, tgt, stp = to_float(c["level"]), to_float(c["target"]), to_float(c["stop"])
    tgt = tgt if tgt and sanity_level(tgt, last_close) else None
    stp = stp if stp and sanity_level(stp, last_close) else None
    out = dict(c, session=after[-1][0].isoformat(), prev_close=round(last_close, 2))
    # A: plain next-session direction (close to close)
    move = after[-1][4] / last_close - 1
    out["next_move_pct"] = round(100 * move, 3)
    out["direction_right"] = int(sign * move > 0)
    # B: level call - did it trigger, and what did entering at the level earn by the close?
    if c.get("trigger") in ("support", "resistance"):
        if not (lvl and sanity_level(lvl, last_close)): return None
        b = after[0]
        def test(level, kind):
            if kind == "support" and level >= last_close: return "", ""      # not below price: not a support
            if kind == "resistance" and level <= last_close: return "", ""
            touched = b[3] <= level * 1.001 if kind == "support" else b[2] >= level * 0.999
            held = (b[4] > level) if kind == "support" else (b[4] < level)
            return int(touched), (int(held) if touched else "")
        out["touched"], out["held"] = test(lvl, c["trigger"])
        if out["touched"] == "": return None
        mirror = 2 * last_close - lvl     # same distance on the other side: a level nobody called
        out["placebo_touched"], out["placebo_held"] = test(mirror, "resistance" if c["trigger"] == "support" else "support")
        return out
    if lvl and sanity_level(lvl, last_close):
        hi, lo, op, cl = max(b[2] for b in after), min(b[3] for b in after), after[0][1], after[-1][4]
        trig = hi >= lvl if sign > 0 else lo <= lvl
        out["triggered"] = int(trig)
        if trig:
            entry = max(lvl, op) if sign > 0 else min(lvl, op)   # gap through the level fills at the open
            out["level_trade_pct"] = round(100 * sign * (cl / entry - 1), 3)
            if tgt: out["hit_target"] = int(hi >= tgt if sign > 0 else lo <= tgt)
            if stp: out["hit_stop"] = int(lo <= stp if sign > 0 else hi >= stp)
    else:
        out["triggered"] = ""
    return out

def baseline(rows):
    """What a coin-flip caller would score on the same tickers and days: the share of
    those sessions that went up, and the average absolute move."""
    ups = [r for r in rows if r.get("next_move_pct") not in ("", None)]
    if not ups: return None
    up_share = sum(float(r["next_move_pct"]) > 0 for r in ups) / len(ups)
    return up_share


# ---------------------------------------------------------------- commands
def cmd_update(a):
    DATA.mkdir(exist_ok=True); TRANSCRIPTS.mkdir(exist_ok=True)
    known = {r["video_id"] for r in read_csv(VIDEOS_CSV)}
    videos, calls = read_csv(VIDEOS_CSV), read_csv(CALLS_CSV)
    fails = 0
    for vid, title in list_new_videos(a.limit):
        if vid in known: continue
        vdate = video_date(vid)
        print(f"+ {vdate[:16]}  {title}")
        text = fetch_transcript(vid)
        if not text.strip():
            fails += 1
            print("   no captions yet (or YouTube refused): will retry on the next update")
            if fails >= 3:
                print("YouTube is refusing requests (3 in a row). Stopping. Wait an hour, then run update again "
                      "with a longer --pause, e.g. --pause 20."); break
            continue
        fails = 0
        (TRANSCRIPTS / f"{vid}.txt").write_text(text)
        new = extract_calls(text, vid, vdate) if text else []
        print(f"   transcript {len(text.split())} words, {len(new)} calls found")
        videos.append(dict(video_id=vid, video_date=vdate, title=title, words=len(text.split()), calls=len(new),
                           fetched_at=dt.datetime.now().isoformat(timespec="minutes")))
        calls += new
        write_csv(CALLS_CSV, calls, CALL_FIELDS)          # save as we go, so a long backfill can be stopped and resumed
        write_csv(VIDEOS_CSV, videos, ["video_id", "video_date", "title", "words", "calls", "fetched_at"])
        import time; time.sleep(a.pause)                   # be gentle with YouTube on long backfills
    write_csv(VIDEOS_CSV, videos, ["video_id", "video_date", "title", "words", "calls", "fetched_at"])
    write_csv(CALLS_CSV, calls, CALL_FIELDS)
    print(f"{len(videos)} videos, {len(calls)} calls on file -> {CALLS_CSV}")

def cmd_reparse(a):
    """Re-read every saved transcript with the current call reader (keeps calls you logged by hand)."""
    calls = [c for c in read_csv(CALLS_CSV) if c.get("source") == "manual"]
    for v in read_csv(VIDEOS_CSV):
        f = TRANSCRIPTS / f"{v['video_id']}.txt"
        if f.exists():
            new = extract_calls(f.read_text(), v["video_id"], v["video_date"])
            print(f"{v['video_date'][:10]}  {len(new):2d} calls  {v['title'][:60]}")
            calls += new
    write_csv(CALLS_CSV, calls, CALL_FIELDS)
    print(f"{len(calls)} calls on file -> {CALLS_CSV}")

def cmd_log(a):
    vdate = a.date or dt.datetime.now().isoformat(timespec="minutes")
    row = dict(video_id=a.video or "manual", video_date=vdate, ticker=a.ticker.upper(), direction=a.direction,
               trigger="above" if a.direction == "bull" else "below", level=a.level or "", target=a.target or "",
               stop=a.stop or "", source="manual", quote=a.note or "")
    calls = read_csv(CALLS_CSV) + [row]
    write_csv(CALLS_CSV, calls, CALL_FIELDS)
    print("logged:", row)

def cmd_score(a, bars_fn=prices):
    rows = []
    for c in read_csv(CALLS_CSV):
        try:
            s = score_call(c, bars_fn, a.horizon)
        except Exception as e:
            print(f"  skip {c['ticker']} ({type(e).__name__}: {e})"); continue
        if s: rows.append(s)
    fields = CALL_FIELDS + ["session", "prev_close", "next_move_pct", "direction_right", "triggered",
                            "level_trade_pct", "hit_target", "hit_stop",
                            "touched", "held", "placebo_touched", "placebo_held"]
    write_csv(SCORES_CSV, rows, fields)
    print(f"scored {len(rows)} calls -> {SCORES_CSV}")

def cmd_report(a):
    allrows = read_csv(SCORES_CSV)
    if not allrows: sys.exit("No scores yet: run update, wait for the next close, then score.")
    lv = [r for r in allrows if r.get("trigger") in ("support", "resistance")]
    if lv:
        t = [r for r in lv if r["touched"] == "1"]; pt = [r for r in lv if r["placebo_touched"] == "1"]
        h = sum(r["held"] == "1" for r in t); ph = sum(r["placebo_held"] == "1" for r in pt)
        print(f"Support/resistance levels: {len(lv)} named, {len(t)} touched next session, {h}/{max(1,len(t))} = "
              f"{h / max(1, len(t)):.0%} held at the close.")
        print(f"   Placebo (same distance, other side, nobody called it): {len(pt)} touched, {ph}/{max(1,len(pt))} = "
              f"{ph / max(1, len(pt)):.0%} held.  Their levels only matter if the first number beats the second.\n")
    rows = [r for r in allrows if r.get("trigger") in ("above", "below")]
    if not rows: return
    n = len(rows)
    right = sum(int(r["direction_right"]) for r in rows)
    moves = [float(r["next_move_pct"]) * (1 if r["direction"] == "bull" else -1) for r in rows]
    up = baseline(rows)
    bulls = sum(r["direction"] == "bull" for r in rows)
    coin = (bulls * up + (n - bulls) * (1 - up)) / n          # expected hit rate with no skill
    se = max((coin * (1 - coin) / n) ** 0.5, 1e-9)
    print(f"Calls scored: {n}  ({bulls} bullish, {n - bulls} bearish), videos {len({r['video_id'] for r in rows})}")
    print(f"Direction right by end of hold: {right}/{n} = {right / n:.0%}   (no-skill expectation {coin:.0%}, "
          f"z = {(right / n - coin) / se:+.1f}; |z| < 2 means indistinguishable from luck)")
    print(f"Average move in the called direction: {sum(moves) / n:+.2f}%")
    trig = [r for r in rows if r.get("triggered") == "1"]
    lv = [r for r in rows if r.get("triggered") in ("0", "1")]
    if lv:
        lt = [float(r["level_trade_pct"]) for r in trig if r.get("level_trade_pct")]
        print(f"Level calls: {len(lv)}, triggered {len(trig)} ({len(trig) / len(lv):.0%}); "
              f"entering at the level and exiting at the close averaged {sum(lt) / max(1, len(lt)):+.2f}% "
              f"(win rate {sum(x > 0 for x in lt) / max(1, len(lt)):.0%})")
        tg = [r for r in trig if r.get("hit_target") in ("0", "1")]
        if tg: print(f"Targets reached: {sum(r['hit_target'] == '1' for r in tg)}/{len(tg)}")
    by = {}
    for r, m in zip(rows, moves): by.setdefault(r["ticker"], []).append(m)
    print("By ticker (calls, avg move in called direction):",
          ", ".join(f"{k} {len(v)} {sum(v) / len(v):+.2f}%" for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))[:10]))
    if n < 100:
        print(f"\nOnly {n} calls: keep collecting. Treat anything under ~100 calls as noise.")
    print("Reminder: an options trade also has to beat the bid/ask spread and theta, so a small stock-move edge "
          "is not enough on its own.")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update"); u.add_argument("--limit", type=int, default=10, help="how many recent videos to check (e.g. 210 = back to Feb 2026)")
    u.add_argument("--pause", type=float, default=2.0, help="seconds between videos")
    l = sub.add_parser("log"); l.add_argument("ticker"); l.add_argument("direction", choices=["bull", "bear"])
    l.add_argument("--level", type=float); l.add_argument("--target", type=float); l.add_argument("--stop", type=float)
    l.add_argument("--video"); l.add_argument("--date", help="video time, e.g. 2026-12-08T18:00 (default now)")
    l.add_argument("--note")
    s = sub.add_parser("score"); s.add_argument("--horizon", type=int, default=1, help="sessions to hold (default 1)")
    sub.add_parser("report")
    sub.add_parser("reparse", help="re-read saved transcripts with the current call reader")
    a = p.parse_args(argv)
    {"update": cmd_update, "log": cmd_log, "score": cmd_score, "report": cmd_report, "reparse": cmd_reparse}[a.cmd](a)

if __name__ == "__main__":
    main()
