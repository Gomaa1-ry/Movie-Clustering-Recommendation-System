# Movie Atlas | Movie clustering and recommendations

How do you recommend a similar movie when you have no viewing history? Movie Atlas compares film metadata across **10,865 TMDB titles**. The Streamlit app lets you explore four clustering methods and rank nearby movies by cosine similarity.

![K-Means clusters projected into two dimensions with t-SNE](KMeans_tSNE.png)

## Choosing a model

We selected **K-Means** for browsing the entire catalog. It assigns every movie to one of 30 groups. HDBSCAN produced the strongest separation on the shared evaluation set, but left 2,928 movies unassigned.

| Model | Clusters | Coverage | Silhouette on assigned titles | Silhouette on shared titles |
|---|---:|---:|---:|---:|
| K-Means | 30 | 100% | 0.18996 | 0.26147 |
| DBSCAN | 147 | 75.61% | 0.30955 | 0.32808 |
| Hierarchical (Ward) | 180 | 100% | 0.18915 | 0.29134 |
| HDBSCAN | 147 | 73.05% | 0.33632 | 0.34824 |

The last column uses the same 7,686 movies for all four methods. The modest K-Means silhouette suggests overlapping groups. Clustering scores alone cannot tell us whether viewers will enjoy a recommendation.

[Full results](four_model_comparison.csv) · [Shared subset](four_model_common_comparison.csv) · [Training notebook](TMDB_Models_With_HDBSCAN.ipynb)

## Run the report preview

From the repository root, use Python 3.11 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The included CSV tables and PNG charts support report browsing without training. Select a model to inspect its experiments. Search and personalized film selection require the local files below.

## Enable movie search and recommendations

Use a permitted copy of the TMDB movies CSV with fields including original_title, genres, cast, director, keywords, overview and release_year. The raw catalog and trained artifacts are excluded from this repository.

1. Create a local data directory and save the input as `data/tmdb-movies (1).csv`.
2. Run `python train.py`. The runner translates the notebook's Windows paths, executes its cells in order and writes local outputs to data/ and artifacts/. Hierarchical clustering can require substantial memory.
3. Restart Streamlit. Choose a movie and compare results with the same-cluster filter enabled and disabled.

If you already have the original project, copy its populated data/ and artifacts/ folders into this directory locally to skip training. Keep both folders out of public commits.

## How ranking works

The pipeline combines text features, categorical metadata and numerical attributes. Truncated SVD reduces the feature matrix to 100 dimensions. The app checks movie IDs against the feature index before comparing vectors. It excludes the selected film and ranks candidates by cosine similarity.

## Tests

Run `python -m unittest -v` to check data alignment, missing files, recommendation behavior, label counts and saved report values.
