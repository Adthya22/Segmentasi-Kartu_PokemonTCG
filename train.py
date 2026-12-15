"""Melatih K-Means (K=7) dan menyimpan model ke folder model/.
Pakai: python train.py "data/pokemon-tcg-data-master 1999-2023.csv" """
import ast, json, sys, joblib, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.cluster import KMeans

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/pokemon-tcg-data-master 1999-2023.csv"
K = 7
out = Path("model"); out.mkdir(exist_ok=True)

df = pd.read_csv(CSV)
df = df[df["supertype"] == "Pokémon"].copy()
gen = {"First":1,"Second":2,"Third":3,"Fourth":4,"Fifth":5,"Sixth":6,"Seventh":7,"Eighth":8,"Ninth":9}
df["gen_num"] = df["generation"].str.strip().map(gen)
df["convertedRetreatCost"] = df["convertedRetreatCost"].fillna(0)
df["subtypes"] = df["subtypes"].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else [])
df = df.dropna(subset=["hp", "gen_num"]).drop_duplicates("id").reset_index(drop=True)

mlb = MultiLabelBinarizer()
sub = pd.DataFrame(mlb.fit_transform(df["subtypes"]), columns=mlb.classes_)
sub = sub.loc[:, sub.mean() >= 0.02]
X = pd.concat([df[["hp", "convertedRetreatCost", "gen_num"]], sub], axis=1)

scaler = StandardScaler().fit(X)
km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42).fit(scaler.transform(X))
df["cluster"] = km.labels_

# Penamaan segmen dari profil cluster
rules = [("Kartu GX","GX"),("Kartu V","V"),("Kartu EX","EX"),("Evolusi Stage 2","Stage 2"),("Evolusi Stage 1","Stage 1")]
segments = {}
for c in range(K):
    m = df.cluster == c
    share = sub[m].mean()
    name = next((n for n, col in rules if col in share and share[col] > 0.5), None)
    if name is None:
        name = "Basic ringan" if share.get("Basic", 0) > 0.5 and df.hp[m].mean() < 100 else "VMAX / VSTAR / ex baru"
    segments[str(c)] = {"nama": name, "jumlah": int(m.sum()), "hp_rata": round(float(df.hp[m].mean())),
                        "generasi_rata": round(float(df.gen_num[m].mean()), 1)}

joblib.dump({"scaler": scaler, "kmeans": km, "features": list(X.columns), "subtypes": list(sub.columns)}, out / "kmeans_kartu.joblib")
(out / "segments.json").write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
df[["name", "hp", "gen_num", "cluster"]].to_csv(out / "cards.csv", index=False)
for c, s in segments.items(): print(c, s)
