"""Execute the unchanged notebook's code in memory, adapting its original absolute paths."""
from pathlib import Path
import json, hashlib, argparse, os
os.environ.setdefault("MPLBACKEND","Agg")
from movie_core import ROOT,DATA,ART
NOTEBOOK=ROOT/"TMDB_Models_With_HDBSCAN.ipynb"
def redirect(source,raw):
    paths={
        r"C:\Users\USER\Downloads\tmdb-movies (1).csv":raw,
        r"C:\Users\USER\Downloads\tmdb_movies_cleaned.csv":DATA/"tmdb_movies_cleaned.csv",
        r"C:\Users\USER\Downloads\TMDB_Features":ART,
        r"C:\Users\USER\Downloads":DATA,
    }
    for old,new in paths.items():
        source=source.replace('r"'+old+'"',repr(str(new.resolve())))
    return source
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",type=Path,default=DATA/"tmdb-movies (1).csv")
    args=p.parse_args()
    raw=args.csv.resolve()
    if not raw.is_file(): p.error(f"Place the original TMDB CSV at {raw}")
    DATA.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    before=NOTEBOOK.read_bytes()
    cells=json.loads(before)["cells"]
    ns={"__name__":"__main__","display":lambda *args: [print(str(a)[:2000]) for a in args]}
    import matplotlib.pyplot as plt
    for i,cell in enumerate(cells,1):
        if cell["cell_type"]!="code": continue
        src=redirect("".join(cell["source"]),raw)
        print(f"Running cell {i}/{len(cells)}",flush=True)
        exec(compile(src,f"notebook-cell-{i}","exec"),ns)
        plt.close("all")
    assert hashlib.sha256(NOTEBOOK.read_bytes()).digest()==hashlib.sha256(before).digest()
    print("Training artifacts saved. Original notebook unchanged.")
if __name__=="__main__": main()
