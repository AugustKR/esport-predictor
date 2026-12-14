"""
network_heartrate.py
--------------------
Builds the "Heart rate x Energy drinks" network and saves it as a .gexf file
that can be opened in Gephi (and later shown on the website).

The idea in plain words:
  * We take 10,000 players: 2,000 from each energy drink level (0-4).
  * Every player becomes a small node (dot).
  * There are 5 big "energy drink" nodes (0, 1, 2, 3, 4 drinks) and
    5 big "heart rate zone" nodes (the same zones the Personal Zone tab uses).
  * Each player is connected to TWO big nodes: how many energy drinks they
    had, and which heart rate zone they ended up in.
  * When the layout pulls connected nodes together, players sit between
    "their" drink node and "their" zone node. So if energy drinks and heart
    rate were unrelated, everything would be one big mixed blob. If they ARE
    related, the 0-drink players drift towards the low zones and the 4-drink
    players drift towards the high zones - which is exactly what we see.

Heart rate zones are decided PER PLAYER, against the percentiles of players
in their own age group (same rule as classify_zone() in app.py). That keeps
the individual perspective: "high" means high for someone your age.

Run:  python3 network_heartrate.py   (takes about two minutes)
Output: networks/heart_rate_energy_drinks.gexf
"""
import json
import random
import pandas as pd
import networkx as nx

random.seed(42)
SAMPLE_PER_DRINK_LEVEL = 2000  # same number of players from each drink level
                               # (5 levels x 2,000 = 10,000 players)

df = pd.read_csv("data/esports_gaming_biometrics_250k.csv")
model = json.load(open("model.json"))
buckets = model["heart_rate_age_buckets"]

ZONES = ["Below Average", "Normal", "Elevated", "Challenge Zone", "High Intensity Zone"]
ZONE_COLORS = {  # cool -> hot, matches the idea of the app's zone colours
    "Below Average": (59, 130, 246), "Normal": (34, 197, 94), "Elevated": (234, 179, 8),
    "Challenge Zone": (249, 115, 22), "High Intensity Zone": (220, 38, 38)}
DRINK_COLORS = {0: (199, 210, 254), 1: (165, 180, 252), 2: (129, 140, 248),
                3: (99, 102, 241), 4: (67, 56, 202)}  # light -> dark purple


def zone_for(age, hr):
    """Same rule as classify_zone() in app.py: compare to the player's age group."""
    b = next((b for b in buckets if b["age_min"] <= age <= b["age_max"]), buckets[-1])
    if hr < b["p50"]: return "Below Average"
    if hr < b["p75"]: return "Normal"
    if hr < b["p90"]: return "Elevated"
    if hr < b["p95"]: return "Challenge Zone"
    return "High Intensity Zone"


# 1. Stratified sample: 2,000 players from each energy drink level (0-4).
#    Without this, the 4-drink group (only 2% of players) would be almost invisible.
sample = df.groupby("Energy_Drinks").sample(SAMPLE_PER_DRINK_LEVEL, random_state=42).copy()
sample["Zone"] = [zone_for(a, h) for a, h in zip(sample.Age, sample.Heart_Rate_BPM)]

# 2. Build the graph.
G = nx.Graph()
for d in range(5):
    r, g, b = DRINK_COLORS[d]
    G.add_node(f"drinks_{d}", label=f"{d} energy drink{'s' if d != 1 else ''}",
               node_type="Energy drinks", energy_drinks=d, zone="",
               viz={"color": {"r": r, "g": g, "b": b, "a": 1.0}, "size": 40})
for z in ZONES:
    r, g, b = ZONE_COLORS[z]
    G.add_node(f"zone_{z}", label=z, node_type="Heart rate zone", energy_drinks=-1, zone=z,
               viz={"color": {"r": r, "g": g, "b": b, "a": 1.0}, "size": 40})

for _, p in sample.iterrows():
    r, g, b = ZONE_COLORS[p.Zone]   # player dots are coloured by their heart rate zone
    G.add_node(p.Player_ID, label=p.Player_ID, node_type="Player",
               age=int(p.Age), genre=p.Game_Genre, heart_rate=int(p.Heart_Rate_BPM),
               energy_drinks=int(p.Energy_Drinks), zone=p.Zone,
               viz={"color": {"r": r, "g": g, "b": b, "a": 0.85}, "size": 2})
    G.add_edge(p.Player_ID, f"drinks_{int(p.Energy_Drinks)}")
    G.add_edge(p.Player_ID, f"zone_{p.Zone}")

# 3. Layout (positions are saved in the .gexf, so Gephi and the website
#    open with the same picture).
#
#    A force layout (spring_layout in networkx, ForceAtlas2 in Gephi) works
#    like physics: links act as springs that pull, and every node pushes every
#    other node away. Starting from random positions it needs hundreds of
#    rounds, and each round compares every node with every other node, which
#    is far too slow for 10,000 players. So we first build a rough picture
#    quickly (this step) and then let a short force layout polish it (step 4).
#
#    The shortcut for the rough picture: every player has exactly two links,
#    one drink node and one zone node. So all players with the same
#    (drinks, zone) combination are connected in exactly the same way and
#    will end up in the same cluster anyway. We therefore:
#      a) lay out a SMALL graph: the 10 big nodes plus one "group" node per
#         (drinks, zone) combination, linked with a weight = number of players;
#      b) spread each group's players in a round cloud around its group node,
#         with a bigger cloud for bigger groups.
import math
groups = sample.groupby(["Energy_Drinks", "Zone"]).size()
small = nx.Graph()
for (d, z), count in groups.items():
    gnode = f"group_{d}_{z}"
    w = count / len(sample) * 25          # bigger group = stronger pull
    small.add_edge(gnode, f"drinks_{d}", weight=w)
    small.add_edge(gnode, f"zone_{z}", weight=w)
small_pos = nx.spring_layout(small, k=0.35, iterations=1000, seed=42, weight="weight")

# Stretch both axes to -1000..1000 so the picture fills the screen.
xs = [x for x, _ in small_pos.values()]; ys = [y for _, y in small_pos.values()]
def scale(v, lo, hi):
    return (v - lo) / (hi - lo) * 2000 - 1000
small_pos = {n: (scale(x, min(xs), max(xs)), scale(y, min(ys), max(ys)))
             for n, (x, y) in small_pos.items()}

for n in G.nodes:
    if n.startswith("drinks_") or n.startswith("zone_"):
        x, y = small_pos[n]
        G.nodes[n]["viz"]["position"] = {"x": x, "y": y, "z": 0.0}

MAX_RADIUS = 170                      # cloud radius of the biggest group
biggest = groups.max()
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
rng = random.Random(42)
for (d, z), members in sample.groupby(["Energy_Drinks", "Zone"]):
    cx, cy = small_pos[f"group_{d}_{z}"]
    radius = MAX_RADIUS * math.sqrt(len(members) / biggest)  # area grows with player count
    for i, pid in enumerate(members.Player_ID):
        # "Sunflower" pattern: fills a circle evenly; small jitter so it looks natural.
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

nx.write_gexf(G, "networks/heart_rate_energy_drinks.gexf")

# 5. Print the numbers behind the picture (useful for the slides).
tab = pd.crosstab(sample.Energy_Drinks, sample.Zone, normalize="index")[ZONES]
print("Share of players in each heart rate zone, per energy drink level (sample):")
print((tab * 100).round(1).to_string())
print(f"\nNodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
