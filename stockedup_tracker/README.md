# StockedUp call tracker (paper only)

Checks whether StockedUp's nightly "get ready for tomorrow" videos predict the next session.
It never places orders.

## Setup (once, in Terminal on your Mac)
    cd ~/Downloads/options_bot
    source .venv/bin/activate
    pip install yt-dlp youtube-transcript-api yfinance pandas

## Every evening (after the video posts, about 6 pm ET)
    python stockedup_tracker/stockedup_tracker.py update

Saves the video, its captions (data/transcripts/) and every "bullish above 725 / puts under 170"
style call it finds (data/calls.csv). Open calls.csv and delete any line the parser got wrong.
If you hear a call it missed, add it yourself:

    python stockedup_tracker/stockedup_tracker.py log NVDA bear --level 170 --target 162 --note "said puts under 170"

## Any time after the next close
    python stockedup_tracker/stockedup_tracker.py score
    python stockedup_tracker/stockedup_tracker.py report

It tests two things: trigger calls ("if SPY breaks 741, push to 744") and the support/resistance
levels they name, each against a placebo level nobody called. After the call reader improves, run
`reparse` to re-read saved transcripts.

The report shows the hit rate next to what a coin flip would get on the same days (z-score; under 2 = luck),
the average move in the called direction, and how level calls (enter at the level, exit at the close) did.
Give it at least ~100 calls (about 2 months) before believing any number.

## Already measured (title_study.py, Feb to Dec 2026, 209 videos)
Video titles carry no next-day signal: "Tomorrow will be crazy" days moved no more than other days,
and bearish titles were right 56% of the time (p = 0.42), mostly describing the day that already happened.
