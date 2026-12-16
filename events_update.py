"""Keeps events.csv up to date from the official calendars. The bot runs this
at start-up and once a day; you can also run it yourself:

    python events_update.py

  * Fed decisions:  federalreserve.gov FOMC calendar (decision at 2:00 PM ET, second day)
  * CPI and jobs:   bls.gov release calendar (8:30 AM ET)

New dates are added; rows you typed in yourself are kept. If a site cannot be
reached, the file is left as it is and the bot says so in the log.
"""
import csv
import datetime as dt
import logging
import os
import re
import urllib.request

log = logging.getLogger("bot")
EVENTS_FILE = "events.csv"
STAMP_FILE = ".events_checked"
FED_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
BLS_URL = "https://www.bls.gov/schedule/news_release/bls.ics"
BLS_WANTED = {"Consumer Price Index": "CPI inflation", "Employment Situation": "Jobs report"}
HEADERS = {"User-Agent": "Mozilla/5.0 (options-bot personal calendar check)", "Accept": "*/*"}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", "replace")


def parse_fed(html: str) -> list:
    """[(date, '14:00', 'Fed decision')] from the FOMC calendar page."""
    out = []
    parts = re.split(r"(\d{4}) FOMC Meetings", html)
    for i in range(1, len(parts) - 1, 2):
        year, block = int(parts[i]), parts[i + 1]
        months = re.findall(r'fomc-meeting__month[^>]*>\s*(?:<[^>]+>\s*)*([A-Za-z/]+)', block)
        days = re.findall(r'fomc-meeting__date[^>]*>\s*(?:<[^>]+>\s*)*([0-9][0-9\-–*() a-zA-Z]*)', block)
        for m, d in zip(months, days):
            if "notation" in d.lower() or "unscheduled" in d.lower():
                continue
            nums = re.findall(r"\d+", d)
            if not nums:
                continue
            last_month = m.split("/")[-1].lower()
            mm = next((v for k, v in MONTHS.items() if k.startswith(last_month[:3])), None)
            if mm is None:
                continue
            try:
                out.append((dt.date(year, mm, int(nums[-1])), "14:00", "Fed decision"))
            except ValueError:
                pass
    return out


def parse_bls(ics: str) -> list:
    """[(date, 'HH:MM', name)] for CPI and jobs-report releases from the BLS calendar feed."""
    out = []
    ics = re.sub(r"\r?\n[ \t]", "", ics)                       # unfold wrapped lines
    for ev in ics.split("BEGIN:VEVENT")[1:]:
        summ = re.search(r"^SUMMARY[^:]*:(.*)$", ev, re.M)
        start = re.search(r"^DTSTART[^:]*:(\d{8})(?:T(\d{2})(\d{2}))?", ev, re.M)
        if not summ or not start:
            continue
        name = next((v for k, v in BLS_WANTED.items() if summ.group(1).strip().startswith(k)), None)
        if not name:
            continue
        d = dt.datetime.strptime(start.group(1), "%Y%m%d").date()
        hh, mm = start.group(2) or "08", start.group(3) or "30"
        line = ev[start.start():].split("\n", 1)[0].strip()
        if line.endswith("Z"):              # given in UTC: convert to New York time
            t = dt.datetime(d.year, d.month, d.day, int(hh), int(mm), tzinfo=dt.timezone.utc)
            try:
                from zoneinfo import ZoneInfo
                t = t.astimezone(ZoneInfo("America/New_York"))
                d, hh, mm = t.date(), f"{t.hour:02d}", f"{t.minute:02d}"
            except Exception:
                hh, mm = "08", "30"
        out.append((d, f"{hh}:{mm}", name))
    return out


def read_file(path: str = EVENTS_FILE) -> list:
    try:
        with open(path, newline="") as f:
            return [(dt.date.fromisoformat(r["date"]), r["time"], r["event"]) for r in csv.DictReader(f)]
    except (OSError, ValueError, KeyError):
        return []


def update(path: str = EVENTS_FILE) -> str:
    rows, found, notes = read_file(path), [], []
    for label, url, parse in (("Fed", FED_URL, parse_fed), ("BLS", BLS_URL, parse_bls)):
        try:
            got = parse(fetch(url))
            found += got
            notes.append(f"{label} {len(got)} dates")
        except Exception as e:
            notes.append(f"{label} unreachable ({str(e)[:60]})")
    today = dt.date.today()
    # an official date for the same event in the same month replaces an older guess (dates do move)
    official = {(d.year, d.month, e): (d, t, e) for d, t, e in found}
    keep = [r for r in rows if (r[0].year, r[0].month, r[2]) not in official]
    merged = sorted(set(keep) | set(official.values()))
    merged = [r for r in merged if r[0] >= today - dt.timedelta(days=7)]
    added = len(set(merged) - set(rows))
    if found:
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "time", "event"])
            w.writerows((d.isoformat(), t, e) for d, t, e in merged)
        os.replace(tmp, path)
    with open(STAMP_FILE, "w") as f:
        f.write(today.isoformat())
    nxt = next((r for r in merged if r[0] >= today), None)
    return (f"Event calendar checked: {', '.join(notes)}; {added} new or changed. "
            + (f"Next: {nxt[2]} on {nxt[0]:%a %d %b} at {nxt[1]}" if nxt else "No upcoming events known"))


def checked_today() -> bool:
    try:
        return open(STAMP_FILE).read().strip() == dt.date.today().isoformat()
    except OSError:
        return False


if __name__ == "__main__":
    print(update())
