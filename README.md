# Esports Performance Predictor

Four tabs, covering four different jobs (in the site the order is Personal Zone, Population Explorer, Network Analysis, Key Findings):

- **Personal Zone** (default tab): centers the analysis on a single individual.
  Enter your age, energy drinks consumed, and game genre, and see your
  estimated heart rate and which "zone" it falls in, compared to real players
  your age in the dataset. Answers questions like the course feedback's
  example: *"I'm 45, I play MOBA, how many energy drinks before I enter the
  Challenge Zone?"* (see "Playful out-of-range easter eggs" below for what
  actually happens at age 45, since it's a bit more interesting than a
  straight answer). Sleep_Hours is deliberately excluded here: it was tested
  and has essentially zero relationship with Heart_Rate_BPM in this dataset
  (correlation -0.0004, flat ~84 bpm average across every sleep-hour group),
  so a sleep slider would move but have no real effect on the output, which
  would be misleading in a tool framed around one person's real risk.
- **Population Explorer**: the original exploratory view, predicting **APM**
  and **Reaction Time** as population-average relationships across all 250,000
  players. Useful for showing the aggregate patterns, but intentionally kept
  separate from the individual-centered Personal Zone tab.
- **Key Findings**: a summary of the most interesting patterns (and
  non-patterns) in the dataset: the strongest correlations, the model R²
  scores, and why Win/Loss isn't modeled at all. Every number on this tab is
  computed live by `analysis.py` and read from `model.json`, not hand-typed,
  so re-running the analysis script reproduces it.

- **Network Analysis**: interactive networks read straight from `.gexf`
  files in `networks/` (the format Gephi uses), drawn on a canvas with the
  positions and colours stored in the file. Scroll to zoom, drag to move,
  hover a node for its details, click a big node to highlight its links and
  see where they lead (e.g. click "4 energy drinks" to see the share of those
  players in each heart-rate zone). Three networks: *Heart rate x Energy
  drinks* (built by `network_heartrate.py`), *Genre x APM* (built by
  `network_genre_apm.py`) and *Genre x Energy drinks* (built by
  `network_genre_energy.py`, and showing no pattern: every genre drinks about
  the same). No external
  libraries are used, so it works offline.

The first three are powered by linear regressions (and plain correlations, for the
Key Findings tab) fit on `esports_gaming_biometrics_250k.csv` in `analysis.py`.

## Playful out-of-range easter eggs (Personal Zone tab)

The Age slider actually goes from 10 to 46, and Energy Drinks from 0 to 6,
wider than the dataset's real range (16-40 years, 0-4 drinks). The extra
range is **not** extrapolated from the model (fitting a straight line on
ages 16-40 and then trusting it at age 10 or age 46 is a textbook way to get
a confidently wrong answer). Instead, whenever the sliders go outside the
dataset's real coverage, the heart-rate display and zone gauge are replaced
entirely with a short comment, and no number is shown:

- **Age below 16** + energy drinks > 0: *"Somebody needs to call your
  parents."* (If energy drinks = 0: a friendlier note that there's no data
  for that age, but good job skipping the energy drinks.)
- **Age above 40**: *"At this age, you should watch out for your heart."*
  (With 3+ energy drinks, it adds a nudge to ease up on those too.)
- **More than 4 energy drinks** (at any in-range age): a comment about that
  being a lot of caffeine and maybe grabbing a water instead.
- **Age 40 or above, combined with the slider's max of 6 energy drinks**:
  the most extreme combination the sliders allow gets its own, more
  alarming message instead, with a skull emoji: *"Somebody call an
  ambulance."* This check runs first and overrides the two messages above
  for exactly that combination.

This is handled by `out_of_range_comment()` in `app.py`, and visually, the
age slider's "no data" brackets (10-15 and 41-46) are shown with a striped
pattern instead of a solid fill, and the energy-drink ticks 5-6 are shown
italicized/muted, so it's visually obvious before you even drag there that
you're leaving the real data behind. When one of these comments is shown,
it's followed immediately by a short "no real prediction here" disclaimer
(in that order: joke first, disclaimer after), and the normal percentile
comparison text is hidden rather than shown twice.

## Course feedback that shaped this design

Initial feedback was that an exploratory, population-level analysis (e.g. "on
average, more energy drinks -> higher APM") doesn't center the data around an
individual, which this course is about: the datafication of an individual's
own actions, not aggregate statistics. The Personal Zone tab is the response
to that: the model's prediction is anchored to one person's age/sleep/genre,
and framed against where that prediction falls relative to other players their
age (age-bucketed percentiles: p50/p75/p90/p95 of Heart_Rate_BPM), rather than
reporting an average effect across everyone.

This also surfaces, directly in the UI, the observed-vs-not-observed point
from the feedback: the model only knows age, energy drinks and genre. It has
no idea about this specific person's caffeine tolerance, actual resting heart
rate, medication, anxiety, sleep, or prior habits, so "your zone" really means
"someone with your observed traits", not a personalized medical reading. That
gap is stated explicitly in the Personal Zone tab, not just in this README.

## Why we checked and removed Sleep_Hours from the Personal Zone model

We asked the same "does this seem realistic" question of our own feature
choices. Sleep_Hours is a strong predictor of Reaction_Time_ms (correlation
-0.39) but its correlation with Heart_Rate_BPM is -0.0004, essentially zero,
confirmed by grouping average heart rate by rounded sleep hours (flat at
~84 bpm from 2 to 11 hours of sleep) and by its regression coefficient
(-0.007 bpm/hour, Heart_Rate_BPM model R² unchanged with or without it:
0.2898 vs 0.2911). We also checked PlayTime_Hours, Screen_Brightness,
Blue_Light_Filter and HRV_Score as possible additions to the Heart_Rate_BPM
model: all showed negligible or near-zero relationships (|correlation| <
0.12, R² gains under 0.002). Age, Energy_Drinks and Game_Genre remain the
only three variables in this dataset with a real, usable relationship to
heart rate, so the Personal Zone tab is built on exactly those three.

## Why APM / Reaction Time instead of Win/Loss (Population Explorer tab)

Match_Outcome (Win/Loss) is essentially unpredictable from these inputs: a
logistic regression combining Age, Sleep_Hours, Energy_Drinks and Game_Genre
only reaches an AUC of ~0.53 (0.50 = random chance). This matches how
competitive matchmaking is designed to push win rates toward 50% regardless
of a single player's biometrics.

APM and Reaction_Time_ms, in contrast, have real, explainable relationships
with these inputs:

- **APM**: test R² = 0.68. Driven mainly by Game_Genre (Fighting/MOBA much
  higher than Battle Royale) and Energy_Drinks (+10 APM per drink).
- **Reaction_Time_ms**: test R² = 0.25. Driven mainly by Sleep_Hours
  (less sleep = slower reactions) and Age (older = slightly slower).

See `analysis.py` for the full model-fitting code and coefficients.

## How to run

```bash
pip install -r requirements.txt
python3 analysis.py   # trains the model, writes model.json
python3 app.py         # starts the web app
```

Then open http://127.0.0.1:5000 in a browser. Move the sliders / change the
genre to see predicted APM and reaction time update live.

## Files

- `analysis.py`: loads the dataset, fits the regression models (train/test
  split, R², residual std) for APM, Reaction_Time_ms and Heart_Rate_BPM,
  computes the age-bucketed percentile tables used by the Personal Zone tab,
  and computes the headline correlations + genre win rates used by the Key
  Findings tab. Writes `model.json`.
- `app.py`: Flask backend exposing `/api/predict` (Population Explorer),
  `/api/personal-zone` (Personal Zone, including the out-of-range playful
  comments), `/api/key-findings` (Key Findings tab), `/api/model-info`, and
  serving the frontend.
- `index.html`: tabbed frontend: Personal Zone, Population Explorer, and
  Key Findings.
- `network_heartrate.py`: builds the Heart rate x Energy drinks network
  (1,500 sampled players linked to energy-drink and heart-rate-zone nodes)
  and saves `networks/heart_rate_energy_drinks.gexf`.
- `network_genre_apm.py`: builds the Genre x APM network (10,000 players,
  2,500 per genre, linked to genre and APM-level nodes) and saves
  `networks/genre_apm.gexf`.
- `network_genre_energy.py`: builds the Genre x Energy drinks network
  (10,000 players, 2,500 per genre) and saves
  `networks/genre_energy_drinks.gexf`.
- `networks/`: the `.gexf` network files shown in the Network Analysis tab.
- `model.json`: generated by `analysis.py` (coefficients, R², age-bucket
  percentiles, feature ranges, key findings).
- `data/esports_gaming_biometrics_250k.csv`: source dataset.

## Known limitations (worth mentioning in the report)

- Reaction_Time_ms R² (0.25) is moderate, not strong: the Population
  Explorer tab shows a shaded uncertainty range (±1 residual std) rather than
  a single confident number.
- Heart_Rate_BPM R² (0.29) is also moderate; the Personal Zone tab's "zone"
  should be read as an estimate for someone with these observed traits, not a
  precise individual prediction (see the in-app disclaimer).
- The 36-40 age bucket (the oldest IN-RANGE bucket) has only 127 players in
  the dataset (vs 50,000+ for the younger buckets), so its percentile
  thresholds are noisier than the others. Worth a mention if your demo
  dwells on ages close to 40.
- Ages 10-15 and 41-46, and energy drink counts above 4, are intentionally
  NOT modeled (see "Playful out-of-range easter eggs" above). This is a
  deliberate choice to avoid extrapolating a linear model beyond the data it
  was trained on, which is a good talking point for the exam (the difference
  between interpolation, which this app does, and extrapolation, which it
  explicitly refuses to do).
- The dataset is synthetic (confirmed with the course lecturer), so absolute
  coefficient values should be discussed as patterns in this dataset, not
  claims about real human physiology.
- The model is a simple linear regression with no interaction terms (e.g.
  Energy_Drinks × Game_Genre); that's a natural "future work" extension.
