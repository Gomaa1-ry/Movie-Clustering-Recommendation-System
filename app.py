import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from movie_core import *

st.set_page_config(page_title="Movie Atlas | Movie Clustering", page_icon="🎬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top:2rem; max-width:1300px}
[data-testid="stSidebar"] {border-right:1px solid #283249}
[data-testid="stMetric"] {background:#152138;border:1px solid #293956;border-radius:12px;padding:16px}
h1,h2,h3 {letter-spacing:-0.035em}
[data-testid="stDataFrame"] {border-radius:10px;overflow:hidden}
</style>
""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_movies(stamp):
    return load_movies()
@st.cache_data(show_spinner=False)
def get_labels(name, stamp, movie_ids):
    return load_labels(name,pd.DataFrame({"id":movie_ids}))
@st.cache_data(show_spinner=False)
def projected(X):
    return PCA(n_components=2,random_state=42).fit_transform(X)

st.sidebar.title("Movie Atlas")
st.sidebar.caption("Content-based movie clustering")
page=st.sidebar.radio("Workspace",["Overview","Movie explorer","Cluster explorer","Model comparison","Tuning & similarity","Data setup"])
model=st.sidebar.selectbox("Clustering model",list(MODELS))
st.sidebar.caption("HDBSCAN is the bonus model.")
live=False
error=None
movies=X=None
if all(p.is_file() for p in REQUIRED[:3]):
    try:
        movies,X=get_movies(file_stamp(REQUIRED[:3]))
        live=True
    except Exception as e:
        error=str(e)
labels=None
if live:
    try:
        labels=get_labels(model,file_stamp([ART/MODELS[model]["labels"]]),movies["id"].to_numpy())
    except Exception as e: error=str(e)
if live:
    st.sidebar.success(f"{len(movies):,} movies loaded")
else:
    st.sidebar.info("Report preview · import artifacts for live exploration")
if error: st.warning(error)
comparison,report_source=report_table("four_model_comparison",live=live)
common,common_source=report_table("four_model_common_comparison",live=live)
def header(title,subtitle):
    st.title(title)
    st.caption(subtitle)
def dataframe_download(df,name):
    st.download_button("Download CSV",df.to_csv(index=False).encode("utf-8-sig"),f"{name}.csv","text/csv",key=f"download_{name}")
def model_metrics():
    if comparison.empty: return None
    row=comparison[comparison["Algorithm"]==model]
    return None if row.empty else row.iloc[0]
def show_metrics(row):
    if row is None: return
    cols=st.columns(4)
    cols[0].metric("Clusters",int(row["Clusters"]))
    cols[1].metric("Coverage",f'{row["Full_Model_Coverage_%"]:.2f}%')
    cols[2].metric("Silhouette",f'{row["Silhouette"]:.5f}')
    cols[3].metric("Noise movies",f'{int(row["Full_Model_Noise"]):,}')
def show_chart():
    image=preview_image(model,live=live)
    if image:
        st.image(str(image),use_container_width=True,caption="Saved t-SNE projection" if model=="K-Means" else "Saved PCA projection")
    else: st.info("No saved projection available.")

if page=="Overview":
    header("Movie clustering dashboard","Explore movie content and compare clustering quality across four trained algorithms.")
    col=st.columns(4)
    col[0].metric("Movies",f"{len(movies):,}" if live else "10,865")
    col[1].metric("Original features","46,180")
    col[2].metric("SVD features","100")
    col[3].metric("Algorithms","4")
    st.subheader("Selected model · "+model)
    st.caption(f"Evaluation source: {report_source}")
    show_metrics(model_metrics())
    left,right=st.columns([2,1])
    with left:
        st.subheader("Cluster map")
        show_chart()
    with right:
        st.subheader("Dataset profile")
        if live:
            st.bar_chart(top_genres(movies).head(10),horizontal=True)
            if "release_year" in movies:
                st.line_chart(movies["release_year"].value_counts().sort_index(),x_label="Release year",y_label="Movies")
        else:
            st.write("10,866 raw rows → 10,865 cleaned movies.")
            st.write("21 raw columns · 7 feature blocks")
            st.write("Multi-hot encoding, TF-IDF, RobustScaler, feature weighting and Truncated SVD.")
    if not comparison.empty:
        st.subheader("Model coverage")
        st.bar_chart(comparison.set_index("Algorithm")["Full_Model_Coverage_%"],y_label="Coverage (%)")

elif page=="Movie explorer":
    header("Find similar movies","Search by title and rank films using cosine similarity in the saved 100-dimensional SVD space.")
    if labels is None:
        st.info("Import the cleaned dataset, movie index, feature matrix and labels to use full-catalog search.")
    else:
        query=st.text_input("Search movie title",placeholder="e.g. Jurassic World")
        subset=movies[movies["original_title"].fillna("").str.contains(query,case=False,regex=False)]
        genre_options=["All genres"]+sorted(top_genres(movies).index.tolist())
        genre=st.selectbox("Filter search by genre",genre_options)
        if genre!="All genres": subset=subset[subset["genres"].fillna("").str.split("|",regex=False).apply(lambda g:genre in g)]
        if subset.empty:
            st.warning("No matching movies.")
        else:
            idx=st.selectbox("Select movie",subset.index.tolist(),format_func=lambda i:f'{movies.at[i,"original_title"]} ({movies.at[i,"release_year"] if "release_year" in movies else "N/A"}) · ID {movies.at[i,"id"]}')
            current=movies.loc[idx]
            st.subheader(str(current["original_title"]))
            st.caption(f'{current.get("release_year","")} · {str(current.get("genres","")).replace("|"," · ")}')
            st.write(str(current.get("overview","")) if pd.notna(current.get("overview","")) else "")
            a,b=st.columns(2)
            a.metric("Cluster",int(labels[idx]) if labels[idx]>=0 else "Noise")
            b.metric("Cluster members",int((labels==labels[idx]).sum()) if labels[idx]>=0 else 0)
            if labels[idx]<0: st.warning("This movie is noise in the chosen model; search the entire catalog instead.")
            scope=st.radio("Recommendation scope",["Same cluster","Entire catalog"],horizontal=True,index=1 if labels[idx]<0 else 0)
            k=st.slider("Number of results",5,30,10)
            results=similar_movies(movies,X,labels,idx,k,scope=="Same cluster")
            if results.empty: st.info("No eligible neighbors. Try the entire catalog.")
            else:
                st.dataframe(results,hide_index=True,use_container_width=True,column_config={"Cosine similarity":st.column_config.NumberColumn(format="%.4f")})
                dataframe_download(results,"similar_movies")

elif page=="Cluster explorer":
    header("Cluster explorer","Inspect membership, dominant genres, cluster sizes and density-based noise.")
    if labels is None:
        show_metrics(model_metrics())
        names={"DBSCAN":"dbscan_summary","Hierarchical":"hierarchical_summary","HDBSCAN":"hdbscan_summary"}
        if model in names:
            summary,_=report_table(names[model],live=False)
            st.caption("Preview of the top clusters displayed in the notebook, not the full movie catalog.")
            st.dataframe(summary,hide_index=True,use_container_width=True)
        show_chart()
        st.info("Import movie-level artifacts for interactive cluster selection.")
    else:
        sizes=counts(labels)
        left,right=st.columns([1,2])
        with left:
            st.metric("Clusters",len(sizes));st.metric("Noise",int((labels<0).sum()))
            st.bar_chart(sizes.head(20),x_label="Cluster",y_label="Movies")
            options=list(sizes.index)
            if (labels<0).any(): options.append(-1)
            cid=st.selectbox("Cluster",options,format_func=lambda c:"Noise / unassigned" if c==-1 else f"Cluster {c} ({sizes[c]:,} movies)")
        with right:
            pts=projected(X)
            plot=pd.DataFrame({"PC1":pts[:,0],"PC2":pts[:,1],"Group":np.where(labels==cid,"Selected", "Other / noise")})
            st.scatter_chart(plot,x="PC1",y="PC2",color="Group",use_container_width=True)
        group=movies.loc[labels==cid].copy()
        st.subheader(f"{len(group):,} movies in "+("noise" if cid<0 else f"cluster {cid}"))
        st.bar_chart(top_genres(group).head(10),horizontal=True)
        if "keywords" in group:
            kw=group["keywords"].fillna("").str.split("|",regex=False).explode().str.strip().replace("",np.nan).value_counts().head(10)
            st.caption("Most frequent keywords"); st.bar_chart(kw,horizontal=True)
        q=st.text_input("Filter cluster movies")
        if q: group=group[group["original_title"].str.contains(q,case=False,regex=False,na=False)]
        cols=[c for c in ["original_title","genres","release_year","overview","vote_average"] if c in group]
        st.dataframe(group[cols],hide_index=True,use_container_width=True)
        dataframe_download(group[cols],"cluster_movies")

elif page=="Model comparison":
    header("Compare all four algorithms","Compare each model's covered movies and the common subset for a fairer evaluation.")
    mode=st.radio("Evaluation population",["Same covered movies","Model-specific covered movies"],horizontal=True)
    selected=common if mode.startswith("Same") else comparison
    source=common_source if mode.startswith("Same") else report_source
    st.caption(f"Source: {source}")
    if not selected.empty:
        st.dataframe(selected,hide_index=True,use_container_width=True)
        metric=st.selectbox("Metric",["Silhouette","Davies_Bouldin","Calinski_Harabasz","Full_Model_Coverage_%","Full_Model_Noise"])
        st.bar_chart(selected.set_index("Algorithm")[metric],y_label=metric)
        dataframe_download(selected,"comparison")
        st.markdown("**Interpretation**")
        st.write("Silhouette and Calinski–Harabasz: higher is better. Davies–Bouldin: lower is better. Coverage measures assigned movies; noise is excluded from internal clustering scores.")
        if not common.empty and common["Silhouette"].notna().any():
            best=common.loc[common["Silhouette"].idxmax()]
            st.write(f"On the common covered subset, {best['Algorithm']} has the highest silhouette ({best['Silhouette']:.5f}).")
        st.write("Choose based on complete coverage versus separation; do not rank models by silhouette alone.")

elif page=="Tuning & similarity":
    header("Experiments and content similarity","Inspect hyperparameter trials and within-cluster textual similarity.")
    st.subheader(model)
    st.caption("Final notebook settings: "+MODELS[model]["params"])
    t,src=report_table(MODELS[model]["tuning"],live=live)
    st.caption("Tuning source: "+src)
    st.dataframe(t,hide_index=True,use_container_width=True)
    if not t.empty: dataframe_download(t,"tuning")
    s,src=report_table(MODELS[model]["similarity"],live=live)
    st.subheader("Within-cluster content similarity")
    st.caption("Similarity source: "+src)
    st.dataframe(s,hide_index=True,use_container_width=True)
    if "Similarity_Ratio" in s:
        chartdata=s.copy()
        if "K" in chartdata: chartdata["Feature"]=chartdata["Feature"]+" · K="+chartdata["K"].astype(str)
        st.bar_chart(chartdata.set_index("Feature")["Similarity_Ratio"],y_label="Within / global ratio")
    st.caption("A ratio above one means content is more similar within clusters than in its comparison population. Density-based models evaluate assigned movies only.")

else:
    header("Connect project files","Reuse existing notebook results without changing the original notebook.")
    status=pd.DataFrame([{"File":str(p.relative_to(ROOT)),"Status":"Ready" if p.is_file() else "Missing"} for p in REQUIRED])
    st.dataframe(status,hide_index=True,use_container_width=True)
    st.subheader("Import the artifacts saved by your notebook")
    st.code(r'python import_artifacts.py --source "C:\Users\USER\Downloads"',language="powershell")
    st.write("Or copy the original raw CSV into data/ and run python train.py. The runner redirects only file paths at runtime and leaves the supplied notebook byte-for-byte unchanged.")
    st.info("Reload this page after importing. The report preview contains actual notebook outputs, not synthetic data.")
