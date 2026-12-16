"""Manual controls for the running bot. Run from the bot's folder:

    python control.py pause        # stop opening new trades; alerts keep coming
    python control.py resume
    python control.py close SPY    # sell the open SPY trade now
    python control.py close-all    # sell everything now
    python control.py status

The bot picks changes up within one poll (about 15 seconds). While paused it
still logs every buy alert and still manages/sells positions it already has.
"""
import json
import os
import sys

CONTROL_FILE = "control.json"
DEFAULT = {"paused": False, "close": []}


def read_control() -> dict:
    try:
        with open(CONTROL_FILE) as f:
            return {**DEFAULT, **json.load(f)}
    except (FileNotFoundError, json.JSONDecodeError):
        return dict(DEFAULT)


def write_control(c: dict) -> None:
    tmp = CONTROL_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(c, f)
    os.replace(tmp, CONTROL_FILE)


if __name__ == "__main__":
    args = [a.lower() for a in sys.argv[1:]]
    c = read_control()
    if args[:1] == ["pause"]:
        c["paused"] = True
    elif args[:1] == ["resume"]:
        c["paused"] = False
    elif args[:1] == ["close"] and len(args) == 2:
        c["close"] = sorted(set(c["close"]) | {args[1].upper()})
    elif args[:1] == ["close-all"]:
        c["close"] = ["ALL"]
    elif args[:1] != ["status"]:
        raise SystemExit(__doc__)
    write_control(c)
    print("Trading:", "PAUSED (alerts still on)" if c["paused"] else "active",
          "| pending manual closes:", c["close"] or "none")
    if os.path.exists("state.json"):
        with open("state.json") as f:
            for sym, p in json.load(f).items():
                print(f"  open: {p['qty']} x {p['contract']} entered {p['entry_price']} at {p['entry_time']}")
