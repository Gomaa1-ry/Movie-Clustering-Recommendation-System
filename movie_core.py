"""Portable, validated movie clustering artifacts and content search."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
SNAP = ROOT
MODELS = {
    "K-Means": {"labels":"movies_clustered_final.csv", "chart":"KMeans_tSNE.png", "tuning":"kmeans_tuning", "similarity":"kmeans_similarity", "params":"K=30 · seed=123"},
    "DBSCAN": {"labels":"dbscan_optimized_labels.npy", "chart":"DBSCAN_Scatter_Plot.png", "tuning":"dbscan_tuning", "similarity":"dbscan_similarity", "params":"eps=0.245 · min_samples=8"},
    "Hierarchical": {"labels":"hierarchical_final_labels.npy", "chart":"Hierarchical_Scatter_Plot.png", "tuning":"hierarchical_tuning", "similarity":"hierarchical_similarity", "params":"Ward · K=180"},
    "HDBSCAN": {"labels":"hdbscan_final_labels.npy", "chart":"HDBSCAN_Scatter_Plot.png", "tuning":"hdbscan_tuning", "similarity":"hdbscan_similarity", "params":"min_cluster_size=10 · min_samples=5 · eom"},
}
REQUIRED = [DATA/"tmdb_movies_cleaned.csv", ART/"movie_index.csv", ART/"X_svd_100.npy"] + [ART/v["labels"] for v in MODELS.values()]
def file_stamp(paths):
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p),0,0) for p in paths)

def load_movies(data=DATA, art=ART):
    movies=pd.read_csv(data/"tmdb_movies_cleaned.csv",low_memory=False)
    index=pd.read_csv(art/"movie_index.csv")
    for col in ["id","original_title"]:
        if col not in movies or col not in index:
            raise ValueError(f"Missing movie column: {col}")
    if movies["id"].duplicated().any() or not np.array_equal(movies["id"].to_numpy(),index["id"].to_numpy()):
        raise ValueError("Movie IDs/order mismatch. Import all artifacts from the same notebook run.")
    X=np.load(art/"X_svd_100.npy",allow_pickle=False)
    if X.shape!=(len(movies),100) or not np.isfinite(X).all():
        raise ValueError("Expected finite features of shape (movie count, 100).")
    return movies.reset_index(drop=True), X

def load_labels(name,movies,art=ART):
    p=art/MODELS[name]["labels"]
    if p.suffix==".csv":
        tab=pd.read_csv(p,usecols=["id","Cluster"])
        if not np.array_equal(tab["id"].to_numpy(),movies["id"].to_numpy()):
            raise ValueError(f"{name}: label IDs/order mismatch.")
        y=tab["Cluster"].to_numpy()
    else:
        y=np.load(p,allow_pickle=False)
    if y.shape!=(len(movies),) or not np.isfinite(y).all() or not np.all(y==np.floor(y)):
        raise ValueError(f"{name}: invalid cluster labels.")
    return y.astype(int)

def counts(labels):
    return pd.Series(labels[labels>=0],name="Cluster").value_counts().sort_values(ascending=False).rename("Movies")

def similar_movies(movies,X,labels,index,k=10,same_cluster=True):
    if same_cluster and labels[index]<0:
        return pd.DataFrame()
    mask=np.ones(len(movies),dtype=bool)
    if same_cluster: mask=labels==labels[index]
    mask[index]=False
    norms=np.linalg.norm(X,axis=1)
    if norms[index]==0: return pd.DataFrame()
    mask &= norms>0
    ids=np.flatnonzero(mask)
    values=np.clip((X[ids]@X[index])/(norms[ids]*norms[index]),-1,1)
    order=np.argsort(-values,kind="stable")[:k]
    cols=[c for c in ["original_title","release_year","genres","overview","vote_average"] if c in movies]
    result=movies.iloc[ids[order]][cols].copy()
    result["Cluster"]=labels[ids[order]]
    result["Cosine similarity"]=values[order]
    return result.reset_index(drop=True)

def top_genres(movies):
    if "genres" not in movies: return pd.Series(dtype=int)
    return movies["genres"].fillna("").str.split("|",regex=False).explode().str.strip().replace("",np.nan).value_counts()

def report_table(name,art=ART,snap=SNAP,live=True):
    p=art/f"{name}.csv"
    if live and p.is_file(): return pd.read_csv(p), "Imported artifact"
    p=snap/f"{name}.csv"
    if p.is_file(): return pd.read_csv(p), "Saved notebook output"
    return pd.DataFrame(), "Unavailable"

def preview_image(name,live=True):
    f=MODELS[name]["chart"]
    for p in ([ART/f,SNAP/f] if live else [SNAP/f]):
        if p.is_file(): return p
    return None
