# College basketball forecasting model

Every Division I men's game today and tomorrow, sorted by tip-off in **Pacific
time**, with a projected score, win probability, and the model's spread and
total next to the market's. It is built the way the NFL, NBA and NHL pages
are: measured walk-forward, every piece made to earn its place, and no claim
about the line that the record has not earned.

**The page:** `docs/index.html` (GitHub Pages from `/docs`), with team
ratings at `docs/ratings.html` and every number behind the page in
`docs/cbb.json`.

---

## The sources: no keys, nothing secret in this repo

| | |
|---|---|
| **sportsdataverse** (hoopR-mbb-data) | ESPN team and player box scores and schedules, every season since 2002, republished daily as parquet on GitHub releases. Possessions need offensive rebounds and turnovers, which ESPN's scoreboard does not carry, so history comes from here. |
| **ESPN site API** | today's and tomorrow's slate: start times, rankings, records, neutral sites, TV, and the line ESPN shows. The per-game summary fills finished games sportsdataverse has not published yet (it runs about a day behind). |
| **sportslines** (`willyjo423/sportslines`) | the Odds API collector: per NCAAB game, the median spread and total across 7-9 books, the first number seen, steam flags, and a log of every change since Nov 1, which is how this season's closing lines were rebuilt for grading. |

Every run also appends a line snapshot to `data/lines/<date>.csv`; a game's
closing line is its last snapshot before tip-off. That record is what grades
the model and decides whether anything gets flagged.

---

## Quick start

1. Create the repository, push, and turn on **Settings → Pages → Deploy from
   branch → `main` / `docs`**.
2. **Settings → Actions → General → Workflow permissions → Read and write**
   (the jobs commit the page back).
3. **Actions → Probe → Run workflow.** It prints what ESPN, sportsdataverse and
   the feed return, including a check of ESPN's spread sign convention. This
   sandbox could not reach ESPN, so that parser was built against ESPN's
   documented shape and is confirmed here.
4. **Actions → Daily → Run workflow.** After that it runs itself four times a day
   (about 7:17am, 11:47am, 3:37pm and 6:07pm PT).

Locally:

```
pip install -r requirements.txt
python tests/test_offline.py     # 37 offline checks, no network, ~5 s
python probe.py                  # what the live sources contain
python run.py                    # forecast and write the page (~2 min)
python build.py                  # what each piece is worth (~15 min)
```

---

## What the model is made of

**1. Tempo-free ratings, solved every game day.** Offence and defence in
points per 100 possessions, and tempo in possessions, solved by weighted ridge
least squares on that season's earlier games:

```
100 x points / possessions = mu + home/2 + Off(team) + Def(opponent)
possessions                = tempo_mu + Tempo(home) + Tempo(away)
```

Games are weighted by possessions and a 90-day half-life. The ridge pulls each
team toward its **preseason prior**, not toward zero, so the prior fades as
games accumulate instead of being switched off on a date. A forecast is the
two expected efficiencies times the expected possessions. Every non-Division I
opponent shares one rating.

**2. Three-point luck removed.** Before solving, 30% of each side's made threes
above the league rate is treated as luck. Opponent three-point percentage is
mostly noise, the best-known finding in college basketball analytics. Full
removal (pure expected threes) measured worse than none.

**3. A roster-aware preseason prior.** Last season's rating (×0.70), two
seasons ago (×0.25), then moved by roster continuity: the share of last
season's minutes that came back, and the minutes transferred in, weighted by
how good the player's old team was. In the portal era about 24% of minutes
return (it was ~40% before 2021), which is why last season alone misleads in
November. Fit on 2017-21 and tested on 2022-27 (and the reverse), it cut the
prior's error from 4.65 to 4.38 and from 4.31 to 4.10 points per 100.

**4. A separate solve for the total.** Same structure, more shrinkage (ridge 10)
and less carry-over (×0.50). Scoring environments reset each year, and one
setting for both targets suited neither. The NBA tab found the same.

**5. Stage two.** A small linear model over the ratings, refit each season on
the five before it: rating margin and total, early-season versions of each,
rest difference, pace versus league, non-D1 opponent, neutral site, conference
game, postseason.

**6. The market layer.** A per-team ridge solve on *(closing line − our
forecast)* over this season's earlier games: what the market keeps telling us
our ratings miss (injuries, lineup changes, everything a box score cannot
see). On this season's games it cut margin MAE from 9.57 to 9.38, and its gap
to the opening number correlated +0.14 with where the line closed. The page's
**fair** spread is the model plus this correction; *ratings alone* is shown
beneath it whenever the two differ.

---

## What it actually does

Walk-forward, 44,881 Division I games, 2019-2027 (every game forecast from
ratings solved only on earlier games, stage two fitted on earlier seasons):

```
Margin MAE                    :  8.98 pts   (8.73 January-March)
Total MAE                     : 13.22 pts
Winners picked                : 72.5%
```

Against this season's closing lines (726 games, Nov 1 - Dec 11, median of 7-9
books):

```
                       model     closing line
Spread MAE (fair)      9.16      8.79
Spread MAE (ratings)   9.31      8.79
Total MAE             13.30     12.76
Fair line's side ATS  51.0%     (365-350; break-even 52.4%)
Ratings' side ATS     49.5%     (354-361)
Total, model's side   49.6%     (357-363)
```

Read this the way the NFL README asks you to. **The market is better than the
model,** by about 0.4 points on the spread and 0.5 on the total, and that is
in November-December, the model's weakest window. Disagreeing with a better
number is not an opportunity. No gap range has beaten break-even by more than
chance, and the page says so in plain words instead of showing an empty list.

That is why the "has won X% at this gap" figure on every card is **not** the
model's own probability. A Student-t on the model's margin would say a
2-point disagreement covers 56%, which assumes the model is as good as the
market. Instead a logistic fit of *did the model's side win* on the gap, over
every graded game and pulled toward 50%, gives the chance that side has
actually had. Right now it reads about 50%. It rises only as fast as the
record earns it.

### Flags have to beat chance, not just break-even

A gap range is flagged only when the lower end of a one-sided Wilson interval
on its hit rate clears 52.4%, with 5% split across every range and side tested
(Bonferroni), over at least 100 graded games. This is the NBA/NHL pages' rule.
`tests/test_offline.py` simulates 400 nights of a coin-flip model and requires
it to flag on under 5% of them, and checks that a real edge does get flagged.

---

## Research log: what was tested, what was kept

Walk-forward, Division I games, paired against the alternative.

| idea | result | kept |
|---|---|---|
| ridge 30 (first guess) | margins under-dispersed (slope 1.35); home court absorbed "good teams host buy games", home sides over-projected 1.7 pts; MAE 10.58 | no → ridge 4 (9.62) |
| ridge 2 / 8 | +0.03 / +0.15 worse than 4 | no |
| half-life 30 / 60 / 150 days | 30 and 60 worse; 150 no better than 90 | 90 |
| prior carry-over 0.4 / 0.6 / 0.8 / 0.95 | more carry-over steadily better | 0.70 + 0.25 two seasons back |
| halve blowout margins past 20 (helped the NBA) | worse in college (+0.09) | no |
| 30% three-point luck removal | margin −0.066, total −0.07 | yes |
| 60% / 100% luck removal | 60% ≈ 30%; 100% worse than none | 30% |
| roster prior (returning + transfer minutes) | prior error −6%; game margin MAE −0.059 (t = 11.7) on the full data | yes |
| separate total solve (ridge 10, carry 0.5) | calibration slope 0.86 → 0.98, total MAE −0.03 | yes |
| tempo ridge 2 / 12 | no better / worse | 4 |
| stage two over the ratings | margin −0.02, total −0.12 | yes |
| market layer (learned correction from closing lines) | spread MAE 9.57 → 9.38 on 626 games | yes |
| blend model with the closing line (20-50%) | every blend worse than the line alone | no |
| market-rating gap vs opener as a bet | 53.1% vs the opener over 388 games: not significant | not a flag |

Data problems found and fixed on the way: halftime-only scores (24-47 in 53
possessions) and duplicated box scores (149-144) in the archive, each the
largest residual of its season, now filtered by points-per-possession and
pace sanity bounds. Overtime (5.5% of games, +18 points over the projected
total on average) is left in: the market prices it too.

`python build.py` re-measures each piece on the full data, paired game by
game, and writes `data/build_report.json`:

```
production: margin MAE 8.975, total MAE 13.216, 44,881 Division I games 2019-2027
variant                             margin d      t   total d      t   (d > 0: the variant is worse)
no three-point luck adjustment        +0.041  +11.4    +0.007   +2.4
no roster prior                       +0.059  +11.7    +0.000   +0.8
total from the margin solve           +0.000      -    +0.019   +3.3
ridge 30 (the first guess)            +0.319  +22.5    +0.000      -
no prior carry-over                   +0.631  +35.6    +0.142  +12.6
```

Every piece is worth more than chance on the full data. The roster prior is
worth more here (0.059, t = 11.7) than the smaller research sample suggested,
and nothing for the total, which it was not built for.

## The line model: team style against the closing line

The ratings lose to the closing line on raw accuracy, so the second question
is narrower: **given the line, where does it miss?** The ESPN backfill
(`backfill_lines.py`, 48,567 games, 2016-2027) gives a closing line for nearly
every game; for 2026-27 it equals the explicit close on every game and sits
0.5 points from the 7-9 book sportslines consensus. Each team's style comes
from its earlier games that season only (`cbb/style.py`): four factors for and
against, three- and two-point shooting, three-point rate, free-throw rate,
pace, offensive and defensive rating, last-four-game form, recent three-point
luck and rest.

Single factors against the closing-line residual, 2018-2026, about 39,600
games. With 46 tests, |t| > 3.5 is the bar:

```
factor                              t     seasons same sign (of 9)
offensive rebounding (difference)  +5.3   8    market underrates it
3PT% allowed (sum, totals)         -5.1        totals too high on "bad" 3PT defence
3PT% (difference)                  -4.8   9    market overrates hot shooting
opp. free-throw rate (sum, totals) -4.6
eFG% (sum, totals)                 -3.7
opp. offensive rebounding (diff.)  -3.5
offensive rating (sum, totals)     -3.5
pace (difference / sum)            -3.0 / -1.3   nothing: the market prices tempo
```

The line model is a ridge (alpha 50, features centred on their season's
mean) on the model's gap to the line plus every style difference, predicting
y - line. It is refitted for each season on the seasons before it. As
graded by `run.py`:

```
spread edge     2020-2026 W-L     hit     2026-27 so far
0-1             11,907-11,560    50.7%    318-309
1-1.5            2,442-2,217     52.4%     79-66
1.5-2            1,032-867       54.3%     21-28
2-3                475-401       54.2%     11-6
3+                  72-40        64.3%      0-1
edges of 2+ by season: 2020 50%, 2021 53%, 2022 58%, 2023 59%, 2024 61%, 2025 59%, 2026 67%
```

What the evidence supports, and what it does not:

- **Edges of 2+ have won 55% over seven seasons** and improved over time,
  above the 52.4% break-even. Under the page's flag rule (Wilson lower bound
  with Bonferroni over every range) even the 2-3 range, 54.2% over 876
  games, does not clear it: its lower bound is 50.1%. So nothing is flagged, and the cards show the
  edge, its range's past record, and a WON/LOST grade.
- **2026-27 has not confirmed it yet:** 32-35 at edges of 1.5+ through
  mid-December, too few games to tell a decline from noise. Its early-season
  inputs (five-game style samples) are the weakest of the year.
- **Totals** reached 54% at edges of 2+ through 2024 but fell to 52%, then
  under 50% this season. They are shown, labelled "shown only", and never
  flagged.

The page also keeps a **take-or-fade table**: every lean this season taken
and faded at -110, for both the model and the line model. Fading pays the
vig too: at a 50% hit rate both columns lose.

---

## Leakage

Every rating answers "as of this day" from games finished before it.
`tests/test_offline.py` builds a synthetic league with planted offence,
defence and tempo, deletes every result from a cut day onward, re-solves, and
requires the cut day's forecasts to be identical. It also requires the
planted strengths to be recovered (correlation > 0.85), opening-day forecasts
to carry last season's ratings, and a team that returns no minutes to open
weaker.

---

## Files

| file | what it does |
|---|---|
| `config.py` | every tunable, with the measurement that set it |
| `cbb/data.py` | sportsdataverse loaders, ESPN scoreboard / summary parsing, possessions, sanity filter, caching |
| `cbb/ratings.py` | the walk-forward tempo-free solve and the roster-aware prior |
| `cbb/model.py` | stage two, the market layer, cover probabilities and their calibration |
| `cbb/lines.py` | ESPN and sportslines lines, name matching, the snapshot archive, closing lines from the moves log |
| `cbb/vs_line.py` | the record against the closing line by gap, the flag rule, take-or-fade units |
| `cbb/style.py` | season-to-date team style and the line model (ridge on gap + style, walk-forward) |
| `cbb/render.py` | the page (sorted by Pacific tip-off) and the ratings page |
| `run.py` | the daily job |
| `build.py` | the ablation report |
| `probe.py` | the live probe |
| `tests/test_offline.py` | 47 offline checks: parsing, line orientation, leakage (ratings and style), recovery, the line model on planted and null edges, flag false-positive rate, Pacific ordering |
| `data/cache/` | compact per-season game tables and player minutes (finished seasons never refetched) |
| `data/lines/` | line snapshots, this season's closing lines rebuilt from the sportslines moves log, and `espn_{season}.csv.gz` closing lines per book back to 2016 |

Forecasts, not betting advice.
