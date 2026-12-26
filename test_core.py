import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd
from movie_core import load_movies,load_labels,similar_movies,counts,report_table,MODELS
from train import redirect
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.data=self.root/"data";self.art=self.root/"artifacts";self.data.mkdir();self.art.mkdir()
        self.movies=pd.DataFrame({"id":[11,12,13,14],"original_title":["A","B","C","D"],"release_year":[2000,2001,2002,2003],"genres":["Drama","Drama","Action","Comedy"]})
        self.movies.to_csv(self.data/"tmdb_movies_cleaned.csv",index=False)
        self.movies[["id","original_title"]].to_csv(self.art/"movie_index.csv",index=False)
        self.X=np.zeros((4,100));self.X[:,:2]=[[1,0],[.9,.1],[0,1],[-1,0]]
        np.save(self.art/"X_svd_100.npy",self.X)
        self.y=np.array([0,0,1,-1])
        for model,val in MODELS.items():
            p=self.art/val["labels"]
            if p.suffix==".csv": self.movies.assign(Cluster=self.y).to_csv(p,index=False)
            else: np.save(p,self.y)
    def tearDown(self): self.tmp.cleanup()
    def test_load_and_all_labels(self):
        movies,X=load_movies(self.data,self.art)
        self.assertEqual(X.shape,(4,100))
        for model in MODELS: np.testing.assert_array_equal(load_labels(model,movies,self.art),self.y)
    def test_cosine(self):
        result=similar_movies(self.movies,self.X,self.y,0,10,True)
        self.assertEqual(result.original_title.tolist(),["B"])
        self.assertGreater(result["Cosine similarity"].iloc[0],.98)
        result=similar_movies(self.movies,self.X,self.y,0,10,False)
        self.assertEqual(result.original_title.tolist(),["B","C","D"])
        self.assertTrue(similar_movies(self.movies,self.X,self.y,3,10,True).empty)
    def test_order_guard(self):
        self.movies.iloc[::-1].to_csv(self.data/"tmdb_movies_cleaned.csv",index=False)
        with self.assertRaises(ValueError): load_movies(self.data,self.art)
    def test_missing_artifact(self):
        with self.assertRaises(FileNotFoundError): load_labels("K-Means",self.movies,self.root)
    def test_snapshot(self):
        a,_=report_table("four_model_comparison",live=False)
        b,_=report_table("four_model_common_comparison",live=False)
        self.assertEqual(len(a),4); self.assertEqual(len(b),4)
        self.assertEqual(int(a.loc[a.Algorithm=="HDBSCAN","Full_Model_Noise"].iloc[0]),2928)
        self.assertTrue((b.Evaluated_Movies==7686).all())
    def test_counts(self): self.assertEqual(counts(self.y).to_dict(),{0:2,1:1})
if __name__=="__main__":unittest.main()
