"""
network_heartrate.py
--------------------
Builds the "Heart rate x Energy drinks" network and saves it as a .gexf file
that can be opened in Gephi (and later shown on the website).

The idea in plain words:
  * We take a sample of players from the dataset.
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

Run:  python3 network_heartrate.py
Output: networks/heart_rate_energy_drinks.gexf
"""
import json
import random
import pandas as pd
import networkx as nx

random.seed(42)
SAMPLE_PER_DRINK_LEVEL = 300   # same number of players from each drink level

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


# 1. Stratified sample: 300 players from each energy drink level (0-4).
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
               viz={"color": {"r": r, "g": g, "b": b, "a": 0.85}, "size": 4})
    G.add_edge(p.Player_ID, f"drinks_{int(p.Energy_Drinks)}")
    G.add_edge(p.Player_ID, f"zone_{p.Zone}")

# 3. Layout (so the file opens with a sensible picture; you can still
#    re-run ForceAtlas2 in Gephi). Positions are saved inside the .gexf.
pos = nx.spring_layout(G, k=0.08, iterations=200, seed=42)
# Stretch both axes to the same range (-1000..1000) so the picture fills a
# square-ish screen instead of coming out tall and narrow.
xs = [x for x, _ in pos.values()]; ys = [y for _, y in pos.values()]
def scale(v, lo, hi):
    return (v - lo) / (hi - lo) * 2000 - 1000
for n, (x, y) in pos.items():
    G.nodes[n]["viz"]["position"] = {"x": scale(x, min(xs), max(xs)),
                                     "y": scale(y, min(ys), max(ys)), "z": 0.0}

nx.write_gexf(G, "networks/heart_rate_energy_drinks.gexf")

# 4. Print the numbers behind the picture (useful for the slides).
tab = pd.crosstab(sample.Energy_Drinks, sample.Zone, normalize="index")[ZONES]
print("Share of players in each heart rate zone, per energy drink level (sample):")
print((tab * 100).round(1).to_string())
print(f"\nNodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}")
