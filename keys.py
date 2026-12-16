"""API keys entered in the app's Keys page, stored in keys.json on this computer only.
Values set there take effect the next time the bot starts. Keys already set in
your environment are used when keys.json leaves them blank."""
import json
import os

KEYS_FILE = "keys.json"
FIELDS = {
    "APCA_API_KEY_ID": "Alpaca API key ID",
    "APCA_API_SECRET_KEY": "Alpaca secret key",
    "APCA_LIVE_KEY_ID": "Alpaca LIVE key ID",
    "APCA_LIVE_SECRET_KEY": "Alpaca LIVE secret key",
    "SCHWAB_APP_KEY": "Schwab app key",
    "SCHWAB_APP_SECRET": "Schwab app secret",
}


def read() -> dict:
    try:
        with open(KEYS_FILE) as f:
            return {k: v for k, v in json.load(f).items() if k in FIELDS}
    except (OSError, ValueError):
        return {}


def save(values: dict) -> None:
    cur = read()
    cur.update({k: v.strip() for k, v in values.items() if k in FIELDS and v and v.strip()})
    tmp = KEYS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cur, f, indent=1)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, KEYS_FILE)


def clear(name: str) -> None:
    cur = read()
    cur.pop(name, None)
    with open(KEYS_FILE, "w") as f:
        json.dump(cur, f, indent=1)


def load() -> None:
    """Put the saved keys into this program's environment."""
    for k, v in read().items():
        if v:
            os.environ[k] = v
