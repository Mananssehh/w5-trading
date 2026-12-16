"""Sign in to Schwab so the bot can read its real-time data. Run this once
to start, then again every 7 days (Schwab's rule):

    python schwab_login.py

A browser window opens on Schwab's own sign-in page. Sign in, tick your
account, press Allow. The browser will then warn that the page is "not
private" (it is a page on your own computer): choose Advanced > Proceed.
"""
import schwab_feed

if __name__ == "__main__":
    key, secret = schwab_feed.keys()
    if not key or not secret:
        raise SystemExit("Set SCHWAB_APP_KEY and SCHWAB_APP_SECRET first (see 'Schwab data' in README.md).")
    try:
        from schwab import auth
    except ImportError:
        raise SystemExit('Install the Schwab library first:  pip install "schwab-py<2.0"')
    import os
    if os.path.exists(schwab_feed.TOKEN_FILE):
        os.remove(schwab_feed.TOKEN_FILE)                 # force a fresh sign-in: a full 7 days from now
    client = auth.easy_client(key, secret, schwab_feed.CALLBACK_URL, schwab_feed.TOKEN_FILE)
    r = client.get_quote("SPY")
    print("Signed in. Test quote for SPY:", "OK" if r.status_code == 200 else f"failed ({r.status_code})")
    print("This sign-in lasts 7 days. The bot warns you the day before it runs out.")
