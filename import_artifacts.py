"""Copy results from the original notebook's output directory; do not modify source files."""
import argparse, shutil
from pathlib import Path
from movie_core import DATA, ART, REQUIRED, load_movies, load_labels, MODELS
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path.home()/"Downloads")
    p.add_argument("--raw",type=Path)
    args=p.parse_args()
    DATA.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    source=args.source.expanduser().resolve()
    feat=source/"TMDB_Features"
    if not feat.is_dir(): p.error(f"Cannot find {feat}")
    cleaned=source/"tmdb_movies_cleaned.csv"
    if not cleaned.is_file(): p.error(f"Cannot find {cleaned}")
    shutil.copy2(cleaned,DATA/cleaned.name)
    raw=args.raw or source/"tmdb-movies (1).csv"
    if raw.is_file(): shutil.copy2(raw,DATA/"tmdb-movies (1).csv")
    for f in feat.iterdir():
        if f.is_file() and f.suffix.lower() in {".csv",".npy",".npz",".png",".joblib"}:
            shutil.copy2(f,ART/f.name)
    missing=[x for x in REQUIRED if not x.is_file()]
    if missing: p.error("Missing required files: "+", ".join(x.name for x in missing))
    movies,X=load_movies()
    for name in MODELS: load_labels(name,movies)
    print(f"Imported and validated {len(movies):,} movies and four model labels.")
if __name__=="__main__": main()
