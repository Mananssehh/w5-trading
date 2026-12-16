"""Score StockedUp video titles against the next S&P 500 (SPY) session.
Videos post ~3 pm Pacific, after the close, so 'tomorrow' = the next trading session.
Usage: python title_study.py [videos.tsv] [spy.csv]"""
import re, sys, numpy as np, pandas as pd
here = __file__.rsplit('/', 1)[0] if '/' in __file__ else '.'
vids = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else f'{here}/data/videos_2026.tsv', sep='\t', parse_dates=['date'])
spy = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else f'{here}/data/spy_daily_2026.csv', parse_dates=['date']).set_index('date')
spy['prev'] = spy.close.shift(1)
spy['ret'] = spy.close / spy.prev - 1                 # close-to-close %
spy['absret'] = spy.ret.abs()
spy['range'] = (spy.high - spy.low) / spy.prev        # intraday range
spy = spy.dropna()

HYPE = r"tomorrow|crazy|insane|explosive|historic|massive|wild|huge|critical|biggest|intense|big|go crazy|explode"
BEAR = r"crash|wiped|trap|panic|bad|worse|meltdown|selloff|drop|melting|popped|problem|fake|tsunami|nothing good|crush|worst|blindside|manipulat|threat|spiral|gone|stretched|reversing|sliding|not right|strange|isn.t adding"
BULL = r"surge|gained|added|through the roof|rally|record high|poured into|erased all losses|explode"

def tag(t):
    t = t.lower()
    bear, bull = bool(re.search(BEAR, t)), bool(re.search(BULL, t))
    return pd.Series({'hype': bool(re.search(HYPE, t)),
                      'tone': 'bear' if bear and not bull else 'bull' if bull and not bear else 'none'})
vids = vids.join(vids.title.apply(tag))

days = spy.index
def next_session(d):
    i = days.searchsorted(d, side='right'); return days[i] if i < len(days) else pd.NaT
def same_or_prev(d):
    i = days.searchsorted(d, side='right') - 1; return days[i] if i >= 0 else pd.NaT
vids['next'] = vids.date.apply(next_session)
vids['today'] = vids.date.apply(same_or_prev)
vids = vids.dropna(subset=['next'])
vids = vids.drop_duplicates('next', keep='first')      # one video per target session
v = vids.join(spy[['ret', 'absret', 'range']], on='next')
v = v.join(spy[['ret']].rename(columns={'ret': 'ret_today'}), on='today')

base = spy.loc[spy.index >= v.next.min()]
pct = lambda x: f"{100*x:+.2f}%"
print(f"Videos scored: {len(v)}  ({v.date.min():%b %d} to {v.date.max():%b %d, %Y}); trading sessions in window: {len(base)}")
print(f"Share of titles that are 'big day tomorrow' hype: {v.hype.mean():.0%}")
print("\n1) Do 'big day tomorrow' titles pick out bigger moves?")
for name, g in [('all sessions (baseline)', base), ('after hype title', v[v.hype]), ('after non-hype title', v[~v.hype]),
                ('sessions with no video the night before', base.loc[~base.index.isin(v.next)])]:
    print(f"   {name:42s} n={len(g):3d}  avg |move| {100*g.absret.mean():.2f}%  avg range {100*g.range.mean():.2f}%  big days (>1%) {np.mean(g.absret>0.01):.0%}")
rng = np.random.default_rng(0)
obs = v[v.hype].absret.mean() - v[~v.hype].absret.mean()
perm = [ (lambda s: v.absret[s].mean() - v.absret[~s].mean())(rng.permutation(v.hype.values)) for _ in range(20000)]
print(f"   hype minus non-hype avg |move|: {100*obs:+.2f} pts, permutation p = {np.mean(np.abs(perm) >= abs(obs)):.2f}")

print("\n2) Does the title's tone call the next day's direction?")
for tone in ['bear', 'bull', 'none']:
    g = v[v.tone == tone]
    if len(g) == 0: continue
    right = (g.ret < 0).mean() if tone == 'bear' else (g.ret > 0).mean() if tone == 'bull' else np.nan
    print(f"   {tone:5s} titles n={len(g):3d}  next-day avg {pct(g.ret.mean())}  up-day share {np.mean(g.ret>0):.0%}" + (f"  'right' {right:.0%}" if tone != 'none' else '')
          + f"   | same-day (already happened) avg {pct(g.ret_today.mean())}")
print(f"   baseline up-day share in window: {np.mean(base.ret>0):.0%}")
b = v[v.tone == 'bear']
obs = b.ret.mean() - v.ret.mean()
perm = [v.ret.values[rng.choice(len(v), len(b), replace=False)].mean() - v.ret.mean() for _ in range(20000)]
print(f"   bear-title next-day vs all video days: {pct(obs)}, p = {np.mean(np.abs(perm) >= abs(obs)):.2f}")

print("\n3) Paper P&L of trading SPY the next session on title tone (short bear, long bull, open-to-close not available -> close-to-close):")
sig = v.tone.map({'bear': -1, 'bull': 1, 'none': 0})
pnl = sig * v.ret
print(f"   trades {int((sig!=0).sum())}, total {pct(pnl.sum())}, win rate {np.mean(pnl[sig!=0] > 0):.0%}; buy-and-hold SPY same window {pct(base.close.iloc[-1]/base.prev.iloc[0]-1)}")
v.to_csv(f'{here}/data/title_scores.csv', index=False)
