"""Every tunable in one place, with the measurement that set it.

Research runs (walk-forward: every game predicted from ratings solved only on
games before that day, 2017-2027, about 55,000 games) are summarised in the
README. Numbers here are the settings those runs chose.
"""
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")       # the page's clock: Pacific time
ET = ZoneInfo("America/New_York")          # ESPN's and sportsdataverse's game dates

FIRST_SEASON = 2016        # season = the spring year (2026-27 is 2027), sportsdataverse's convention
EVAL_FROM = 2019           # first season scored in the walk-forward reports

# ---------------------------------------------------------------- ratings
# Opponent-adjusted offence and defence in points per 100 possessions, plus
# tempo, solved by weighted ridge least squares every game day on that
# season's earlier games. The ridge pulls each team toward its PRESEASON PRIOR,
# not toward zero, so the prior fades as games accumulate.
#
# ridge: the first try was 30 and it was badly wrong - projected margins were
#   under-dispersed (actual-vs-projected slope 1.35) and home court soaked up
#   the fact that good teams host buy games, so home sides were over-projected
#   by 1.7 pts. The right size is roughly per-game noise variance over team
#   quality variance in these units, about 3-4. 4 was best: 2 was worse
#   (MAE +0.03), 8 was worse (+0.15).
# halflife: 90 days. 30 and 60 were worse, 150 no better; within one season a
#   long memory is right - college teams change less in-season than they look.
# luck3: 30% of each side's made-threes above the league rate is treated as
#   luck and removed before solving. Opponent 3P% is mostly noise. 0.3 cut
#   margin MAE by 0.066 and total MAE by 0.07; 1.0 (pure expected threes)
#   was worse than none.
# damp (halving blowout margins past 20): worse in college (+0.09). Off.
MARGIN_RATING = dict(ridge=4.0, halflife=90.0, prior_shrink=0.70, prior2=0.25,
                     tempo_ridge=4.0, luck3=0.30)
# The total gets its own solve (as the NBA tab found): more shrinkage and less
# carry-over from last season, because scoring environments reset each year.
# Calibration slope on the raw total 0.86 -> 0.98 with these.
TOTAL_RATING = dict(ridge=10.0, halflife=90.0, prior_shrink=0.50, prior2=0.20,
                    tempo_ridge=4.0, luck3=0.30)
MIN_GAMES_TO_SOLVE = 50    # league games before the first in-season solve

# ----------------------------------------------------------- preseason prior
# Last season's final rating (x prior_shrink) plus two seasons ago (x prior2),
# then moved by roster continuity: the share of last season's minutes that
# returned, and the minutes transferred in, weighted by how good the old team
# was. Fitted on end-of-season ratings; fit on 2017-21 and tested on 2022-27
# (and the reverse) it cut the prior's error 4.65 -> 4.38 and 4.31 -> 4.10
# pts/100. In the walk-forward game forecasts (build.py, 44,881 D1 games
# 2019-27) it is worth 0.059 pts of margin MAE, t = 11.7; nothing for totals.
# Coefficients: the average of the two half-sample fits.
ROSTER_PRIOR = dict(n1=0.530, n2=0.163, n1ret=0.338, xv=0.611, ret=10.72, xfer=11.85, c=-6.45)
UNKNOWN_TRANSFER_NET = -15.0   # a transfer from outside D1, in pts/100 vs average
ROSTER_GAMES = 3               # a team's roster = who played in its first 3 games

# ------------------------------------------------------------- stage two
STAGE2_YEARS = 5           # each season's linear layer is fitted on the 5 before it
STAGE2_RIDGE = 1.0

# ------------------------------------------------------------ uncertainty
# Residual spread of (actual - forecast), measured walk-forward on D1 games.
# Cover and over probabilities use a Student-t with these scales, not a
# normal: college margins have fat tails (blowouts, overtime adds ~18 to a
# total in 5.5% of games).
MARGIN_SD = 11.4
TOTAL_SD = 16.0
T_DOF = 7

# -------------------------------------------------------------- the line
# Break-even at -110 is 52.38%. A gap range is flagged only when the lower
# end of a one-sided Wilson interval on its hit rate clears that, with 5%
# split across every range and side tested (Bonferroni): the rule the NBA
# and NHL pages use, under which a no-edge model flags on <5% of nights.
BREAK_EVEN = 0.5238
FLAG_ALPHA = 0.05
FLAG_MIN_GAMES = 100
SPREAD_GAPS = [(0, 1.5), (1.5, 3), (3, 5), (5, 8), (8, 99)]
TOTAL_GAPS = [(0, 2), (2, 4), (4, 7), (7, 11), (11, 99)]

# Where lines come from, in order of preference for the page:
#   1. ESPN's scoreboard odds (DraftKings / ESPN BET) on the day
#   2. the sportslines collector's NCAAB feed (median across books)
SPORTSLINES_FEED = "https://willyjo423.github.io/sportslines/data/basketball_ncaab.json"
SPORTSLINES_RAW = "https://raw.githubusercontent.com/willyjo423/sportslines/main/"

OTHER_PAGES = [("NFL", "https://willyjo423.github.io/nfl-forecast/index.html"),
               ("NBA", "https://willyjo423.github.io/nfl-forecast/nba.html"),
               ("NHL", "https://willyjo423.github.io/nfl-forecast/nhl.html")]

# The line model (cbb/style.py): its edge is its predicted miss of the line, in points.
LINE_MODEL_FROM = 2020         # first season it is graded on (fitted on the seasons before)
LINE_GAPS = [(0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 99)]
LINE_TOTAL_GAPS = [(0, 1), (1, 2), (2, 3), (3, 99)]
