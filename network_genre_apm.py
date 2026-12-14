"""
network_genre_apm.py
--------------------
Builds the "Genre x APM" network and saves it as a .gexf file that can be
opened in Gephi and is shown in the website's Network Analysis tab.

APM = Actions Per Minute (how many clicks/keypresses a player makes).

The idea in plain words:
  * We take 10,000 players: 2,500 from each of the 4 game genres.
  * Every player becomes a small dot.
  * There are 4 big "genre" nodes and 5 big "APM level" nodes
    (Very low / Low / Medium / High / Very high).
  * Each player is linked to TWO big nodes: the genre they play and the
    APM level they reached.
  * If genre and APM were unrelated, every genre would spread evenly over all
    APM levels. Instead each genre pulls towards "its" APM levels:
    Battle Royale towards Very low, Fighting towards Very high.

APM levels are quintiles of the FULL dataset: each level holds 20% of all
250,000 players, so "Very high" simply means "top 20% of APM".

Run:  python3 network_genre_apm.py   (takes about two minutes)
Output: networks/genre_apm.gexf
"""
import math
import random
import pandas as pd
import networkx as nx

SAMPLE_PER_GENRE = 2500   # 4 genres x 2,500 = 10,000 players

df = pd.read_csv("data/esports_gaming_biometrics_250k.csv")

LEVELS = ["Very low", "Low", "Medium", "High", "Very high"]
# Cut points (20%, 40%, 60%, 80%) calculated on all 250,000 players.
cuts = df.APM.quantile([0.2, 0.4, 0.6, 0.8]).tolist()
df["APM_Level"] = pd.cut(df.APM, [-math.inf] + cuts + [math.inf], labels=LEVELS, right=False)

# Same colours as the heart rate network, so the two pictures read the same way:
# APM levels use the heart-rate zone colours (blue = lowest ... red = highest),
# genres use the energy-drink purples (light = lowest APM genre ... dark = highest).
LEVEL_COLORS = {
    "Very low": (59, 130, 246), "Low": (34, 197, 94), "Medium": (234, 179, 8),
    "High": (249, 115, 22), "Very high": (220, 38, 38)}
GENRE_COLORS = {"Battle Royale": (199, 210, 254), "FPS": (165, 180, 252),
                "MOBA": (99, 102, 241), "Fighting": (67, 56, 202)}

# 1. Stratified sample: the same number of players from each genre.
sample = df.groupby("Game_Genre").sample(SAMPLE_PER_GENRE, random_state=42).copy()
sample["APM_Level"] = sample["APM_Level"].astype(str)

# 2. Build the graph.
G = nx.Graph()
lo_hi = [round(v) for v in cuts]
ranges = [f"under {lo_hi[0]}", f"{lo_hi[0]}-{lo_hi[1]}", f"{lo_hi[1]}-{lo_hi[2]}",
          f"{lo_hi[2]}-{lo_hi[3]}", f"{lo_hi[3]}+"]
for genre in sorted(sample.Game_Genre.unique()):
    r, g, b = GENRE_COLORS[genre]
    G.add_node(f"genre_{genre}", label=genre, node_type="Game genre", genre=genre, apm_level="",
               viz={"color": {"r": r, "g": g, "b": b, "a": 1.0}, "size": 40})
for level, rng_txt in zip(LEVELS, ranges):
    r, g, b = LEVEL_COLORS[level]
    G.add_node(f"apm_{level}", label=f"{level} APM", node_type="APM level", genre="",
               apm_level=level, apm_range=rng_txt,
               viz={"color": {"r": r, "g": g, "b": b, "a": 1.0}, "size": 40})

for p in sample.itertuples():
    r, g, b = LEVEL_COLORS[p.APM_Level]   # player dots are coloured by APM level
    G.add_node(p.Player_ID, label=p.Player_ID, node_type="Player", age=int(p.Age),
               genre=p.Game_Genre, apm=int(p.APM), apm_level=p.APM_Level,
               energy_drinks=int(p.Energy_Drinks),
               viz={"color": {"r": r, "g": g, "b": b, "a": 0.85}, "size": 2})
    G.add_edge(p.Player_ID, f"genre_{p.Game_Genre}")
    G.add_edge(p.Player_ID, f"apm_{p.APM_Level}")

# 3. Layout: same two-step method as network_heartrate.py (see the longer
#    explanation there): first a quick rough picture, then a short force
#    layout to polish it (step 4).
#    Players with the same (genre, APM level) are linked identically, so we
#    lay out one "group" node per combination, pulled harder the more players
#    it holds, and then spread each group's players in a round cloud.
groups = sample.groupby(["Game_Genre", "APM_Level"]).size()
# Some combinations hold only a handful of players (e.g. 2 Battle Royale
# players with High APM). Left in the layout, their weak pull lets them drift
# far out and squash the picture, so they are left out here and placed
# halfway between their two big nodes afterwards.
MIN_GROUP = 0.01 * SAMPLE_PER_GENRE
small = nx.Graph()
for (genre, level), count in groups.items():
    if count < MIN_GROUP:
        continue
    w = count / len(sample) * 25
    small.add_edge(f"group_{genre}_{level}", f"genre_{genre}", weight=w)
    small.add_edge(f"group_{genre}_{level}", f"apm_{level}", weight=w)
for level in LEVELS:                      # make sure every APM node exists
    small.add_node(f"apm_{level}")
small_pos = nx.spring_layout(small, k=0.5, iterations=1000, seed=42, weight="weight")
for (genre, level), count in groups.items():
    if count < MIN_GROUP:
        (x1, y1), (x2, y2) = small_pos[f"genre_{genre}"], small_pos[f"apm_{level}"]
        small_pos[f"group_{genre}_{level}"] = ((x1 + x2) / 2, (y1 + y2) / 2)

xs = [x for x, _ in small_pos.values()]; ys = [y for _, y in small_pos.values()]
def scale(v, lo, hi):
    return (v - lo) / (hi - lo) * 2000 - 1000
small_pos = {n: (scale(x, min(xs), max(xs)), scale(y, min(ys), max(ys)))
             for n, (x, y) in small_pos.items()}
for n in G.nodes:
    if n.startswith("genre_") or n.startswith("apm_"):
        x, y = small_pos[n]
        G.nodes[n]["viz"]["position"] = {"x": x, "y": y, "z": 0.0}

MAX_RADIUS = 170
biggest = groups.max()
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
rng = random.Random(42)
for (genre, level), members in sample.groupby(["Game_Genre", "APM_Level"]):
    cx, cy = small_pos[f"group_{genre}_{level}"]
    radius = MAX_RADIUS * math.sqrt(len(members) / biggest)
    for i, pid in enumerate(members.Player_ID):
        r = radius * math.sqrt((i + 0.5) / len(members))
        a = i * GOLDEN_ANGLE
        G.nodes[pid]["viz"]["position"] = {
            "x": cx + r * math.cos(a) + rng.uniform(-4, 4),
            "y": cy + r * math.sin(a) + rng.uniform(-4, 4), "z": 0.0}

# 4. Polish with a real force layout. Starting from the rough picture above,
#    40 rounds of networkx's spring layout let the players push each other
#    apart and get pulled towards their two big nodes, which turns each round
#    cloud into the stretched "fan" shapes typical of Gephi pictures.
#    (Takes about two minutes for 10,000 players.)
start = {n: (d["viz"]["position"]["x"] / 1000, d["viz"]["position"]["y"] / 1000)
         for n, d in G.nodes(data=True)}
pos = nx.spring_layout(G, pos=start, iterations=40, k=0.03, seed=42)
xs = [x for x, _ in pos.values()]; ys = [y for _, y in pos.values()]
for n, (x, y) in pos.items():
    G.nodes[n]["viz"]["position"] = {"x": scale(x, min(xs), max(xs)),
                                     "y": scale(y, min(ys), max(ys)), "z": 0.0}

nx.write_gexf(G, "networks/genre_apm.gexf")

# 5. The numbers behind the picture.
tab = pd.crosstab(sample.Game_Genre, sample.APM_Level, normalize="index")[LEVELS]
print("APM level cut points:", ranges)
print("Share of players at each APM level, per genre (sample):")
print((tab * 100).round(1).to_string())
print(f"\nNodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
