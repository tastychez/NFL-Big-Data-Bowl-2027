# Does the NFL Put Too Much Weight on Athleticism?
Dhvan Shah, Hong Zhang

December 10, 2026

## Contents
Introduction
- Background
- Question
- Data
- Sources of Uncertainty

Importing Data and Libraries

EDA and Basic Checks

Analysis
- Draft Slot and Playing Time
- College Production and Athleticism Beyond Draft Slot
  - Is It Fair to Compare the Two Gaps?

Conclusion and Remaining Questions
- Conclusion
- Remaining Questions
- Project Planning
- References

# Introduction
## Background
Every year, the top college prospects go to the NFL Scouting Combine, where all 32 teams watch them run, jump, and lift before the draft. Teams have leaned on stopwatch drills like the 40-yard dash for decades, even though the evidence that those drills predict NFL success is thin (Kuzmits and Adams 2008).
Our data comes from the NFL Big Data Bowl 2027 on Kaggle (Lopez et al. 2026).
- Who: 510 players who entered the NFL from 2023 to 2025, from five position groups: wide receivers, tight ends, defensive backs, offensive linemen, and defensive linemen.
- What: Combine results, two Next Gen Stats (NGS) draft scores, tracking from 6,310 Combine drill attempts (chips recording position and speed 10 times a second), and NFL career totals like games started.
- License: CC BY-NC 4.0. The competition rules allow academic use but not redistribution, so our repository has our code and results but not the raw data. To reproduce our results you need to join the competition and download it yourself.

## Question
Teams judge prospects on two broad things: how athletic they are and how well they played in college.

Do NFL teams put too much weight on athleticism compared with college production?

If they do, athletic players should get drafted earlier than they deserve and then play no more than anyone else picked in the same slot. So we ask which score, the NGS athleticism score or the NGS college production score, better predicts games started *once draft position is accounted for*.

## Data
We use six of the nine competition files.

| File | What we use from it |
|---|---|
| players.csv | Position, draft class, and draft pick |
| combine_results.csv | Both NGS scores |
| player_career_successes.csv | Career games started |
| combine_tracking.csv | EDA data-quality checks only |
| player_play.csv | EDA data-quality checks only |
| games.csv | EDA data-quality checks only |

Key terms
- NGS scores. Both run from about 50 to 99. Athleticism rates Combine and pro-day testing. College production rates a player's college stats, and it's our stand-in for football ability.
- Within position. A fast lineman and a fast defensive back aren't comparable, so every ranking and z-score is computed within NFL position group. Thirty Combine defensive linemen now play outside linebacker, which gives us a 33-player linebacker group, plus 2 running backs and fullbacks.
- Draft slot. The overall pick number. 127 players went undrafted.
- Games started per season. Our outcome: regular-season starts divided by seasons in the league (3 for the 2023 class, 2 for 2024, 1 for 2025).

## Sources of Uncertainty
- The source. The data comes straight from the NFL, so we trust it more than scraped stats. The documentation is weaker. The data page says what each column is but not how it was measured, and Next Gen Stats doesn't publish the formulas behind its two scores. The page also has mistakes. It says the games file only has regular-season and playoff games (each season also has 49 preseason games), and it calls the Combine tracking optical when the NFL says players wore chips (National Football League 2026).
- Measurement errors. Over a 40-yard dash, the tracking's distance column only adds up to a median of 36.7 yards while the x positions cover 40.4, so we don't use it. Top speed does match official 40 times closely (shown in the EDA), so the speed column looks fine.
- Missing data. Players can skip any drill without a reason given. 86 of the 510 have no official 40 and 330 have no 3-cone. We use the NGS scores instead, which every player has except one, so missing drills don't touch our main result.
- Not a random sample. The data page doesn't say how these 510 rookies were chosen. Everyone here entered the NFL, so the range of talent is narrower than among all prospects, which tends to weaken relationships. The 2025 class also has only one season of games.
- Opportunity. Teams may give high picks more chances, so games started reflect coaching decisions as well as ability. Controlling for draft slot handles part of this, not all of it.
- Our intervals. Every estimate has a 95% bootstrap confidence interval (CI). We resample whole players 1,000 times, refit the model and every comparison each time, and take the 2.5% and 97.5% quantiles. Counts like the 510 players are exact. The intervals don't capture team strategy, opponents, or errors in how NGS builds its scores.

# Importing Data and Libraries
- Setup cell. Downloads the data with kagglehub, builds one row per player, and computes every estimate in the report. Its table lists each estimate with its 95% CI (`lo`, `hi`). `price_*` is how much more often top-third players go in rounds 1 to 3, `pay_prod` and `pay_ath` are the two gaps, and `delta` is Δ. The other rows are extra checks we explored in the project notebook.
- Theme cell. Ports the course's `theme_common()` to matplotlib. Every graph uses it.
- EDA cell. Loads the files used only for the data-quality checks.

Our full exploratory work is in `nfl-big-bowl-2027.ipynb`, included in the repository as a supplement.


```python
# Setup: load the data, build one row per player, compute every estimate
import os
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import statsmodels.api as sm

try:
    from google.colab import userdata

    _k = userdata.get("KAGGLE_KEY").strip()
    os.environ["KAGGLE_API_TOKEN" if _k.startswith("KGAT_") else "KAGGLE_KEY"] = _k
    del _k
except ImportError:
    pass
download_dir = Path(kagglehub.competition_download("nfl-big-data-bowl-2027"))
DATA = sorted(download_dir.rglob("players.csv"))[0].parent

# One row per player
rep = (
    pd.read_csv(DATA / "players.csv")
    .merge(
        pd.read_csv(DATA / "combine_results.csv").drop(columns="draft_year"),
        on="nfl_id",
        how="left",
    )
    .merge(pd.read_csv(DATA / "player_career_successes.csv"), on="nfl_id", how="left")
)
POS = {
    "WR": "WR",
    "TE": "TE",
    "RB": "RB/FB",
    "FB": "RB/FB",
    "T": "OL",
    "G": "OL",
    "C": "OL",
    "DE": "DL",
    "DT": "DL",
    "NT": "DL",
    "OLB": "LB",
    "ILB": "LB",
    "MLB": "LB",
    "CB": "DB",
    "SS": "DB",
    "FS": "DB",
    "DB": "DB",
}
rep["pos_group"] = rep["nfl_position"].map(POS)
rep["seasons"] = 2026 - rep["draft_year"]
rep["gs_per_season"] = rep["career_games_started"] / rep["seasons"]
scrimmage_snaps = rep["career_offensive_snaps"] + rep["career_defensive_snaps"]
rep["snaps_per_season"] = scrimmage_snaps / rep["seasons"]
rep["undrafted"] = rep["draft_overall_pick"].isna()
rep["pick"] = rep["draft_overall_pick"].fillna(263)
rep["log_pick"] = np.log(rep["pick"])
rep["early"] = ~rep["undrafted"] & (rep["draft_round"] <= 3)
rep = rep.dropna(subset=["ngs_college_production_score"]).reset_index(drop=True)


# Thirds and z-scores, always within position group
def ntile3(s):
    r = s.rank(method="first")
    return (np.floor(3 * (r - 1) / s.notna().sum()) + 1).where(s.notna())


def zpos(col):
    return rep.groupby("pos_group")[col].transform(lambda s: (s - s.mean()) / s.std())


rep["ath_third"] = rep.groupby("pos_group")["ngs_athleticism_score"].transform(ntile3)
rep["prod_third"] = rep.groupby("pos_group")["ngs_college_production_score"].transform(ntile3)
rep["z_ath"], rep["z_prod"] = zpos("ngs_athleticism_score"), zpos("ngs_college_production_score")
stopwatch_z = pd.concat([-zpos("forty"), zpos("vertical"), zpos("broad_jump")], axis=1)
rep["stopwatch"] = stopwatch_z.mean(axis=1)  # faster 40 counts as better
rep["sw_third"] = rep.groupby("pos_group")["stopwatch"].transform(ntile3)
rep["bust"] = rep["early"] & (rep["gs_per_season"] < 4)
rep["starter"] = (rep["gs_per_season"] >= 8).astype(float)


# Draft-slot model
def slot_X(d, extra=()):
    X = pd.concat(
        [
            d[["log_pick"]],
            d["undrafted"].astype(float),
            pd.get_dummies(d["pos_group"], prefix="pos", drop_first=True, dtype=float),
            pd.get_dummies(d["draft_year"].astype(str), prefix="cls", drop_first=True, dtype=float),
            d[list(extra)],
        ],
        axis=1,
    )
    return sm.add_constant(X, has_constant="add")


def resid(d, y):
    X = slot_X(d).to_numpy()
    yv = d[y].to_numpy()
    return yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]


def coef_diff(d, y):
    X = slot_X(d, ["z_ath", "z_prod"])
    b = np.linalg.lstsq(X.to_numpy(), d[y].to_numpy(), rcond=None)[0]
    return b[list(X.columns).index("z_prod")] - b[list(X.columns).index("z_ath")]


def gap(v, third):
    return np.nanmean(v[third == 3]) - np.nanmean(v[third == 1])


def all_stats(d):
    out = {}
    r_gs, r_sn = resid(d, "gs_per_season"), resid(d, "snaps_per_season")
    pt, at = d["prod_third"].to_numpy(), d["ath_third"].to_numpy()
    ep = d["early"].to_numpy(float)
    out["price_ath"], out["price_prod"] = gap(ep, at), gap(ep, pt)
    out["pay_ath"], out["pay_prod"] = gap(r_gs, at), gap(r_gs, pt)
    out["delta"] = out["pay_prod"] - out["pay_ath"]
    out["rob_thirds_snaps"] = gap(r_sn, pt) - gap(r_sn, at)
    out["rob_cont_starts"] = coef_diff(d, "gs_per_season")
    out["rob_cont_snaps"] = coef_diff(d, "snaps_per_season")
    sw = d.dropna(subset=["sw_third"])
    r_sw = resid(sw, "gs_per_season")
    out["dir_stopwatch"] = gap(r_sw, sw["prod_third"].to_numpy()) - gap(
        r_sw, sw["sw_third"].to_numpy()
    )
    try:
        lg = sm.GLM(
            d["starter"], slot_X(d, ["z_ath", "z_prod"]), family=sm.families.Binomial()
        ).fit()
        out["dir_logistic"] = lg.params["z_prod"] - lg.params["z_ath"]
    except Exception:
        out["dir_logistic"] = np.nan
    e = d[d["early"]]
    b = e["bust"].to_numpy()
    out["dir_busts"] = (e["z_ath"][b].mean() - e["z_ath"][~b].mean()) - (
        e["z_prod"][b].mean() - e["z_prod"][~b].mean()
    )
    out["bust_ath_gap"] = e["z_ath"][b].mean() - e["z_ath"][~b].mean()
    out["bust_prod_gap"] = e["z_prod"][b].mean() - e["z_prod"][~b].mean()
    return out


# Matched pairs
pairs = []
for _, g in rep[~rep["undrafted"]].sort_values("pick").groupby(["pos_group", "draft_year"]):
    g = g.reset_index(drop=True)
    for i in range(0, len(g) - 1, 2):
        a = g.iloc[i : i + 2]
        if a["pick"].max() - a["pick"].min() <= 10:
            ip, ia = a["z_prod"].values.argmax(), a["z_ath"].values.argmax()
            if ip != ia:
                pairs.append(a["gs_per_season"].values[ip] - a["gs_per_season"].values[ia])
pairs = np.array(pairs)

# Bootstrap
rng = np.random.default_rng(2027)
point = all_stats(rep)
boots = pd.DataFrame(
    [
        all_stats(rep.iloc[rng.integers(0, len(rep), len(rep))].reset_index(drop=True))
        for _ in range(1000)
    ]
)
boots["dir_pairs"] = [rng.choice(pairs, len(pairs)).mean() for _ in range(1000)]
point["dir_pairs"] = pairs.mean()

R = pd.DataFrame(
    {
        "estimate": pd.Series(point),
        "lo": boots.quantile(0.025),
        "hi": boots.quantile(0.975),
        "pct_le0": (boots <= 0).mean(),
    }
)
R["excludes_0"] = (R["lo"] > 0) | (R["hi"] < 0)
print(
    f"n = {len(rep)} players | early picks = {rep['early'].sum()} | busts = {rep['bust'].sum()} | "
    f"split pairs = {len(pairs)} | stopwatch n = {rep['sw_third'].notna().sum()}"
)
print(R.round(4).to_string())
```

    ## n = 509 players | early picks = 156 | busts = 41 | split pairs = 72 | stopwatch n = 472
    ##                   estimate       lo        hi  pct_le0  excludes_0
    ## price_ath           0.2990   0.2053    0.3952    0.000        True
    ## price_prod          0.5061   0.4283    0.5863    0.000        True
    ## pay_ath            -0.4997  -1.1997    0.1697    0.925       False
    ## pay_prod            0.6514   0.0361    1.2279    0.017        True
    ## delta               1.1511   0.1525    2.1218    0.012        True
    ## rob_thirds_snaps   72.8530  13.7997  128.5054    0.006        True
    ## rob_cont_starts     0.5125   0.0250    1.0244    0.020        True
    ## rob_cont_snaps     27.4627  -0.8548   56.4161    0.030       False
    ## dir_stopwatch       1.0575   0.0749    2.0722    0.019        True
    ## dir_logistic        0.3196  -0.1505    0.8316    0.071       False
    ## dir_busts           0.7228   0.2922    1.2048    0.002        True
    ## bust_ath_gap        0.2068  -0.1148    0.5184    0.093       False
    ## bust_prod_gap      -0.5160  -0.8308   -0.2378    1.000        True
    ## dir_pairs           0.4213  -0.8357    1.7386    0.266       False



```python
# Course theme_common() in matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcdefaults()
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.9,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.color": "#4d4d4d",
        "ytick.color": "#4d4d4d",
        "axes.labelsize": 16,
        "axes.labelpad": 6,
        "axes.titlesize": 18,
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "legend.fontsize": 12,
        "legend.frameon": False,
    }
)
CI_RED = "#F8766D"
```


```python
# Files used only for the EDA checks
from IPython.display import display


def read_table(name):
    try:
        return pd.read_csv(DATA / f"{name}.csv", engine="pyarrow")
    except Exception:
        return pd.read_csv(DATA / f"{name}.csv")


dfs = {
    name: read_table(name)
    for name in [
        "players",
        "combine_results",
        "player_career_successes",
        "games",
        "player_play",
        "combine_tracking",
    ]
}
player_df = (
    dfs["players"]
    .merge(dfs["combine_results"].drop(columns="draft_year"), on="nfl_id", how="left")
    .merge(dfs["player_career_successes"], on="nfl_id", how="left")
)
print({name: len(df) for name, df in dfs.items()})
```

    ## {'players': 510, 'combine_results': 510, 'player_career_successes': 510, 'games': 1002, 'player_play': 314197, 'combine_tracking': 463189}


# EDA and Basic Checks
First, who's in the data. A quick guide to the positions: offensive linemen block, receivers and tight ends catch passes, defensive linemen and linebackers chase the run and the quarterback, and defensive backs cover receivers. The graphs count the 509 players we analyze, which is all 510 minus the one with no production score.


```python
# Players by position group and draft round
GROUP_NAMES = {
    "OL": "Offensive linemen",
    "DB": "Defensive backs",
    "WR": "Wide receivers",
    "DL": "Defensive linemen",
    "TE": "Tight ends",
    "LB": "Linebackers",
    "RB/FB": "Running backs and fullbacks",
}
by_group = rep["pos_group"].map(GROUP_NAMES).value_counts().sort_values()
round_order = [f"Round {i}" for i in range(1, 8)] + ["Undrafted"]
by_round = (
    rep["draft_round"]
    .map(lambda r: "Undrafted" if pd.isna(r) else f"Round {int(r)}")
    .value_counts()
    .reindex(round_order)
)

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.barh(by_group.index, by_group.values, color="#7f7f7f")
for y, v in enumerate(by_group.values):
    ax.text(v + 1.5, y, str(v), va="center", fontsize=12)
ax.set_xlim(0, by_group.max() * 1.1)
ax.set_xlabel("Players")
fig.suptitle(
    "Most players are linemen, defensive backs, or wide receivers", fontsize=18, x=0.01, ha="left"
)
ax.grid(axis="y", visible=False)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.bar(
    [r.replace("Round ", "") for r in round_order],
    by_round.values,
    color=["#7f7f7f"] * 7 + ["#bdbdbd"],
)
for x, v in enumerate(by_round.values):
    ax.text(x, v + 2, str(v), ha="center", fontsize=12)
ax.set_ylim(0, by_round.max() * 1.12)
ax.set(
    title="About a quarter of the players went undrafted", xlabel="Draft round", ylabel="Players"
)
ax.grid(axis="x", visible=False)
fig.tight_layout()
plt.show()
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_10_0.png)<!-- -->
    



    
![](c13-nfl-final-report_files/c13-nfl-final-report_10_1.png)<!-- -->
    


- Offensive linemen (121), defensive backs (118), and wide receivers (106) make up most of the data. The 33 linebackers and 2 running backs and fullbacks are players who switched positions after the Combine.
- About a quarter of the players (127) went undrafted. They have no pick number, so the draft-slot model gives them their own term.
- The three classes are about the same size (159, 177, and 173 players).

Next we checked the data problems from the introduction.


```python
# Data-quality checks
players = dfs["players"]
cr = dfs["combine_results"]
ct = dfs["combine_tracking"]
pp = dfs["player_play"]

forty = ct[(ct["drill_name"] == "FORTY_YARD_DASH") & (ct["entity_type"] == "PLAYER")]
forty_runs = forty.groupby("event_id")
forty_check = pd.DataFrame(
    {
        "dis_total": forty_runs["dis"].sum(),
        "x_covered": forty_runs["x"].max() - forty_runs["x"].min(),
    }
)

checks = pd.DataFrame(
    {
        "value": [
            len(players),
            players["draft_round"].isna().sum(),
            cr["ngs_college_production_score"].isna().sum(),
            ct["event_id"].nunique(),
            cr["forty"].isna().sum(),
            cr["three_cone"].isna().sum(),
            len(players) - pp["nfl_id"].nunique(),
            round(forty_check["dis_total"].median(), 1),
            round(forty_check["x_covered"].median(), 1),
            (rep["draft_year"] == 2023).sum(),
            (rep["draft_year"] == 2024).sum(),
            (rep["draft_year"] == 2025).sum(),
            rep["draft_overall_pick"].max(),
            ((rep["combine_position"] == "DL") & (rep["nfl_position"] == "OLB")).sum(),
        ]
    },
    index=[
        "Players",
        "Undrafted players",
        "Players with no NGS production score",
        "Combine drill attempts tracked",
        "Players with no official 40 time",
        "Players with no 3-cone time",
        "Players who never appear in the play-by-play data",
        "Median dis column total over a 40-yard dash (yards)",
        "Median x distance covered over a 40-yard dash (yards)",
        "Draft-analysis players from the 2023 class",
        "Draft-analysis players from the 2024 class",
        "Draft-analysis players from the 2025 class",
        "Latest real pick in the draft analysis",
        "Combine defensive linemen who play outside linebacker",
    ],
)
checks["value"] = checks["value"].map(lambda v: f"{v:g}")
display(checks)
display(dfs["games"].groupby(["season", "season_type"]).size().unstack())
display(
    cr[["ngs_athleticism_score", "ngs_college_production_score"]].describe().loc[["min", "max"]]
)

top40 = forty.groupby("nfl_id")["s"].max().rename("top_speed")
speed_check = cr.set_index("nfl_id")[["forty"]].join(top40, how="inner").dropna()
rng_eda = np.random.default_rng(2027)
speed_boots = [
    speed_check.iloc[rng_eda.integers(0, len(speed_check), len(speed_check))].corr().iloc[0, 1]
    for _ in range(2000)
]
display(
    pd.DataFrame(
        {
            "players": [len(speed_check)],
            "correlation": [speed_check.corr().iloc[0, 1]],
            "lo": [np.percentile(speed_boots, 2.5)],
            "hi": [np.percentile(speed_boots, 97.5)],
        }
    ).round(3)
)
```


    ##                                                    value
    ## Players                                              510
    ## Undrafted players                                    127
    ## Players with no NGS production score                   1
    ## Combine drill attempts tracked                      6310
    ## Players with no official 40 time                      86
    ## Players with no 3-cone time                          330
    ## Players who never appear in the play-by-play data     13
    ## Median dis column total over a 40-yard dash (ya...  36.7
    ## Median x distance covered over a 40-yard dash (...  40.4
    ## Draft-analysis players from the 2023 class           159
    ## Draft-analysis players from the 2024 class           177
    ## Draft-analysis players from the 2025 class           173
    ## Latest real pick in the draft analysis               257
    ## Combine defensive linemen who play outside line...    30



    ## season_type  POST  PRE  REG
    ## season                     
    ## 2023           13   49  272
    ## 2024           13   49  272
    ## 2025           13   49  272



    ##      ngs_athleticism_score  ngs_college_production_score
    ## min                   51.0                          50.0
    ## max                   99.0                          99.0



    ##    players  correlation     lo     hi
    ## 0      418       -0.978 -0.982 -0.974


- The documentation problems are real. The distance column adds up to a median of 36.7 yards over a 40-yard dash, and every season has 49 preseason games the data page never mentions.
- The tracking speed is trustworthy. Top speed lines up almost perfectly with official 40 times across the 418 players who have both (correlation −0.98, 95% CI −0.98 to −0.97). It's negative because faster players have lower times. So the speed column works even though the distance column doesn't.
- Both scores use the whole scale. Athleticism runs from 51 to 99 and production from 50 to 99, so neither score is bunched into a corner.
- 13 players never show up in a game, and the latest real pick is 257.

# Analysis
## Draft Slot and Playing Time
Draft slot drives almost everything. First-round picks start about 12 games a season, while seventh-rounders and undrafted players start fewer than 1 (graph below). Teams also already draft both traits early. Top-third athletes based on the NGS athleticism score are 29.9 percentage points more likely to go in rounds 1 to 3 than bottom-third athletes (95% CI 20.5 to 39.5), and for college production based on the NGS college production score it's 50.6 points (95% CI 42.8 to 58.6).

So comparing athletic and productive players head to head would mostly tell us where they were drafted. To understand more, we fit one linear model:

`games started per season ~ log(pick) + undrafted + position group + draft class`

- log(pick), because going from pick 1 to pick 10 matters a lot more than going from 200 to 210.
- undrafted gets its own term. We fill in their pick as 263, after the last real pick (257), and the separate term means that filler value doesn't change the predictions.
- Each player's residual (actual minus predicted starts) is how many more games he started than his draft slot predicts. We call this extra starts beyond draft slot.


```python
# Games started per season by draft round
rounds = [f"Round {i}" for i in range(1, 8)] + ["Undrafted"]
rep["round_lbl"] = np.where(
    rep["undrafted"],
    "Undrafted",
    "Round " + rep["draft_round"].fillna(0).astype(int).astype(str),
)
rng_rounds = np.random.default_rng(2027)
round_rows = []
for r in rounds:
    v = rep.loc[rep["round_lbl"] == r, "gs_per_season"].to_numpy()
    b = [rng_rounds.choice(v, len(v)).mean() for _ in range(1000)]
    round_rows.append((r, v.mean(), *np.quantile(b, [0.025, 0.975])))
by_round_gs = pd.DataFrame(round_rows, columns=["round", "mean", "lo", "hi"])

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.errorbar(
    by_round_gs["round"].str.replace("Round ", ""),
    by_round_gs["mean"],
    yerr=[by_round_gs["mean"] - by_round_gs["lo"], by_round_gs["hi"] - by_round_gs["mean"]],
    fmt="o",
    ms=8,
    color="black",
    elinewidth=1.5,
    capsize=5,
)
ax.set(
    title="Games started per season by draft round",
    xlabel="Draft round",
    ylabel="Games started per season (95% CI)",
)
ax.grid(axis="x", visible=False)
fig.tight_layout()
plt.show()
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_15_0.png)<!-- -->
    


## College Production and Athleticism Beyond Draft Slot
For each score, we split the players at each position into thirds and compare the average extra starts of the top third with the bottom third. That difference is the gap, and a positive gap means the trait pays off beyond draft slot. Our test is the difference between the two gaps:

Δ = production gap − athleticism gap

### Is It Fair to Compare the Two Gaps?
Before subtracting, we need to know the two gaps are the same kind of thing. Both are in the same units (extra starts per season) for the same 509 players. What's left is the scores. If the top third were much further from the bottom third on one score, that gap could look bigger for that reason alone. So we check that the thirds are similarly spread on both scores, measured in standard deviations (SD) from the position average, also called z-scores.


```python
# Every player's within-position z-scores, shaded by third
THIRD_COLORS = {1: "#bdbdbd", 2: "#7f7f7f", 3: "black"}
THIRD_NAMES = {1: "Bottom third", 2: "Middle third", 3: "Top third"}
DOT_ROWS = {"College production": ("z_prod", "prod_third"), "Athleticism": ("z_ath", "ath_third")}

rng_dots = np.random.default_rng(2027)
fig, ax = plt.subplots(figsize=(10, 4.6))
for row, (name, (z, third)) in enumerate(DOT_ROWS.items()):
    y_row = len(DOT_ROWS) - 1 - row
    for t in (1, 2, 3):
        v = rep.loc[rep[third] == t, z]
        ax.scatter(
            v,
            y_row + rng_dots.uniform(-0.25, 0.25, len(v)),
            s=14,
            color=THIRD_COLORS[t],
            alpha=0.8,
            label=THIRD_NAMES[t] if row == 0 else None,
        )
ax.set_yticks(range(len(DOT_ROWS))[::-1], list(DOT_ROWS))
ax.tick_params(axis="y", labelsize=14)
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("Score relative to position average (SD)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, markerscale=2)
fig.suptitle("Each player's two scores, split into thirds", fontsize=18, x=0.01, ha="left")
fig.tight_layout()
plt.show()
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_18_0.png)<!-- -->
    


- The two rows look very similar. On both scores, the bottom third sits about 1 SD below the position average and the top third about 1 SD above.
- Each score puts 173 players in its bottom third and 167 in its top third.

To put a number on it, the next graph shows Δ = top-third average minus bottom-third average for each score.


```python
# Top-minus-bottom Δ on each score
def separation(d, z, third):
    means = d.groupby(third)[z].mean()
    return means[3] - means[1]


rng_sep = np.random.default_rng(2027)
sep_boots = {name: [] for name in DOT_ROWS}
for _ in range(1000):
    b = rep.iloc[rng_sep.integers(0, len(rep), len(rep))]
    for name, (z, third) in DOT_ROWS.items():
        sep_boots[name].append(separation(b, z, third))
sep = pd.DataFrame(
    {
        "delta": [separation(rep, z, third) for z, third in DOT_ROWS.values()],
        "lo": [np.percentile(sep_boots[name], 2.5) for name in DOT_ROWS],
        "hi": [np.percentile(sep_boots[name], 97.5) for name in DOT_ROWS],
    },
    index=list(DOT_ROWS),
)
sep_diff_boots = np.subtract(sep_boots["College production"], sep_boots["Athleticism"])
sep_diff = sep.loc["College production", "delta"] - sep.loc["Athleticism", "delta"]
sep_lo, sep_hi = np.percentile(sep_diff_boots, [2.5, 97.5])

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.bar(sep.index, sep["delta"], color="#7f7f7f", width=0.55)
ax.errorbar(
    sep.index,
    sep["delta"],
    yerr=[sep["delta"] - sep["lo"], sep["hi"] - sep["delta"]],
    fmt="none",
    color="black",
    capsize=6,
    lw=1.6,
)
ax.set_ylabel("Δ = top third − bottom third\n(SD, 95% CI)")
ax.set_ylim(0, 2.6)
ax.tick_params(axis="x", labelsize=14)
ax.grid(axis="x", visible=False)
fig.suptitle("Top-minus-bottom Δ on each score", fontsize=18, x=0.01, ha="left")
fig.tight_layout()
plt.show()

print(sep.round(2).to_string())
print(f"Production Δ − athleticism Δ: {sep_diff:+.2f} SD (95% CI {sep_lo:+.2f} to {sep_hi:+.2f})")
print(
    "Raw scores: production mean "
    f"{rep['ngs_college_production_score'].mean():.1f} (SD "
    f"{rep['ngs_college_production_score'].std():.1f}), athleticism mean "
    f"{rep['ngs_athleticism_score'].mean():.1f} (SD {rep['ngs_athleticism_score'].std():.1f})"
)
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_20_0.png)<!-- -->
    


    ##                     delta    lo    hi
    ## College production   2.15  2.04  2.26
    ## Athleticism          2.18  2.07  2.29
    ## Production Δ − athleticism Δ: -0.02 SD (95% CI -0.18 to +0.14)
    ## Raw scores: production mean 67.5 (SD 8.3), athleticism mean 72.5 (SD 10.6)


- The bars are nearly the same height. Δ = 2.15 SD for production (95% CI 2.04 to 2.26) and 2.18 SD for athleticism (95% CI 2.07 to 2.29).
- The difference is −0.02 SD (95% CI −0.18 to +0.14). For once, a CI that includes 0 is what we want. It means we can't find any difference in how strongly the two scores split players.
- Raw points wouldn't work. Production averages 67.5 (SD 8.3) and athleticism 72.5 (SD 10.6), which is why we never subtract raw scores. Ranked within position, a top-versus-bottom gap means the same thing on both, so the two gaps can be fairly subtracted.


```python
# Production gap and athleticism gap (extra starts = draft-slot model residuals)
def third_means(d):
    r = resid(d, "gs_per_season")
    pt, at = d["prod_third"].to_numpy(), d["ath_third"].to_numpy()
    return [r[pt == 1].mean(), r[pt == 3].mean(), r[at == 1].mean(), r[at == 3].mean()]


rng_thirds_ci = np.random.default_rng(2027)
means = third_means(rep)
third_boots = np.array(
    [
        third_means(rep.iloc[rng_thirds_ci.integers(0, len(rep), len(rep))].reset_index(drop=True))
        for _ in range(1000)
    ]
)
lo, hi = np.percentile(third_boots, [2.5, 97.5], axis=0)
g = pd.DataFrame(
    {
        "trait": ["College production", "College production", "Athleticism", "Athleticism"],
        "third": ["Bottom third", "Top third", "Bottom third", "Top third"],
        "mean": means,
        "lo": lo,
        "hi": hi,
    }
)
gaps = pd.DataFrame(
    {
        "bottom": [means[0], means[2]],
        "top": [means[1], means[3]],
        "gap": [R.loc["pay_prod", "estimate"], R.loc["pay_ath", "estimate"]],
    },
    index=["College production", "Athleticism"],
)

fig, ax = plt.subplots(figsize=(10, 4.6))
y = np.arange(len(gaps))[::-1]
ax.axvline(0, ls="--", color="black", lw=1)
ax.hlines(y, gaps["bottom"], gaps["top"], color="#7f7f7f", lw=3, zorder=1)
ax.scatter(
    gaps["bottom"],
    y,
    s=110,
    facecolor="white",
    edgecolor="black",
    lw=1.8,
    zorder=2,
    label="Bottom third",
)
ax.scatter(gaps["top"], y, s=110, color="black", zorder=3, label="Top third")
ax.set_yticks(y, [f"{name}\n(gap = {gap:+.2f})".replace("-", "−") for name, gap in zip(gaps.index, gaps["gap"])])
ax.tick_params(axis="y", labelsize=14)
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(-0.6, 0.4)
ax.set_xlabel("Extra games started per season beyond draft slot")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
fig.suptitle("Production gap and athleticism gap", fontsize=18, x=0.01, ha="left")
fig.tight_layout()
plt.show()
print(g.round(2).to_string(index=False))
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_22_0.png)<!-- -->
    


    ##              trait        third  mean    lo    hi
    ## College production Bottom third -0.45 -0.78 -0.12
    ## College production    Top third  0.20 -0.23  0.61
    ##        Athleticism Bottom third  0.21 -0.12  0.58
    ##        Athleticism    Top third -0.29 -0.73  0.15


This is our main graph. The open circle is the bottom third, the filled circle is the top third, and the line between them is the gap.
- Production pays off. Bottom-third producers start about 0.45 fewer games per season than their draft slot predicts (95% CI −0.78 to −0.12) while top-third producers start about 0.20 more (95% CI −0.23 to +0.61). Gap = +0.65 (95% CI +0.04 to +1.23).
- Athleticism runs backwards. Top-third athletes start about 0.29 fewer games than predicted (95% CI −0.73 to +0.15) while bottom-third athletes start about 0.21 more (95% CI −0.12 to +0.58). Gap = −0.50 (95% CI −1.20 to +0.17).
- We left CIs off the circles to keep the graph readable. They are in the table under the graph and in the bullets above. Three of the four include 0 and the two gaps' CIs overlap a bit, so this graph alone can't settle anything. What settles it is Δ = +0.65 − (−0.50) = +1.15, which we test next.


```python
# Bootstrap distribution of Δ
d = R.loc["delta"]
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.hist(boots["delta"], bins=30, color="#7f7f7f", edgecolor="white")
ax.axvline(0, ls="--", color="black", lw=1.2)
for v in (d.lo, d.hi):
    ax.axvline(v, color=CI_RED, lw=2)
ax.set(
    title="Bootstrap distribution of Δ (1,000 resamples)",
    xlabel="Δ = production gap − athleticism gap (starts per season)",
    ylabel="Count",
)
ax.legend(
    handles=[
        Line2D([], [], color=CI_RED, lw=2, label="95% CI"),
        Line2D([], [], color="black", ls="--", lw=1.2, label="Δ = 0"),
    ],
    loc="upper right",
)
ax.grid(axis="x", visible=False)
fig.tight_layout()
plt.show()
```


    
![](c13-nfl-final-report_files/c13-nfl-final-report_24_0.png)<!-- -->
    


- Δ = +1.15 starts per season (95% CI +0.15 to +2.12). The whole interval is above 0, so we reject the null hypothesis that both traits pay off equally once draft slot is known (Δ = 0). Only 1.2% of resamples gave Δ ≤ 0.
- In plain terms, moving from the bottom to the top third in college production is worth about one more start a season beyond draft slot than the same move in athleticism.
- Why test Δ directly? The two gaps' CIs overlap, so comparing them side by side can't tell them apart. Each resample computes both gaps on the same players, so Δ gets its own interval, and that interval clears 0.

# Conclusion and Remaining Questions
## Conclusion
Yes. For these 509 rookies, teams put too much weight on athleticism compared with college production.
- Teams already draft both traits early. Beyond draft slot, college production pays off and athleticism doesn't: Δ = +1.15 starts per season (95% CI +0.15 to +2.12).
- The comparison is fair, since both scores split players about equally (difference −0.02 SD, 95% CI −0.18 to +0.14).

How sure are we? Moderately.
- The effect is modest, and the lower end of the interval (+0.15) is close to 0.
- It shows up between clearly productive and clearly unproductive players more than as a smooth trend. In our project notebook, every version that compared thirds held, but most versions that fit a straight line through all players didn't.
- Nothing we tried narrowed the interval much, so we think the fix is more data. Each draft class adds 159 to 177 players, and adding the 2026 and 2027 classes would show whether Δ still clears 0.
- This is observational data. College production also reflects a player's role, team strategy, and teammates, and extra starts depend on what we put in the draft-slot model.

## Remaining Questions
- What is the athleticism score actually measuring? NGS doesn't publish its formula. If we knew how much each test counts, we could see which parts teams overvalue.
- Do specific tracked movements matter more than one overall score? Our project notebook pokes at this for linemen, but a real test would pick one tracking measure in advance and try it on a new draft class.
- Do productive players play better, or just more? Games started depend partly on coaches. A per-play measure, like how often a defensive back allows a catch as the closest defender, would answer this.

## Project Planning
We set out to test whether the NFL overweights athleticism using the player, Combine, and career files. Going in, we expected draft slot to drive almost everything, playing time to be noisy with lots of zeros, careers to have uneven lengths, and the sample not to be random. Our plan was a linear model with residuals and bootstrap CIs on differences. The figures we planned were draft slot against playing time, a check that the two scores are comparable, the two gaps, and the Δ test.

## References
Kuzmits, F. E., & Adams, A. J. (2008). The NFL Combine: Does it predict performance in the National Football League? Journal of Strength and Conditioning Research, 22(6), 1721–1727.

Lopez, M., Blake, A., Bliss, T., Howard, A., & Mooney, P. (2026). NFL Big Data Bowl 2027. Kaggle. https://www.kaggle.com/competitions/nfl-big-data-bowl-2027

National Football League. (2026, October 7). National Football League announces ninth-annual Big Data Bowl powered by AWS [Press release]. https://media.nfl.com/news-and-releases/consumer-products/national-football-league-announces-ninth-annual-big-data-bowl-po
