"""Original two-argument HW4 interface, using the saved unlabeled pipeline."""
from pathlib import Path
import argparse,time,json
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import joblib
ROOT=Path(__file__).resolve().parent
def predict(input_dir,output_file,model_file=None):
    start=time.perf_counter()
    src=Path(input_dir);dest=Path(output_file)
    bundle=joblib.load(model_file or ROOT/'submission-model.joblib')
    titles=(src/'title_StackOverflow.txt').read_text(encoding='utf-8').splitlines()
    with threadpool_limits(limits=2):
        count=bundle['vectorizer'].transform(titles)
        weighted=bundle['tfidf'].transform(count)
        features=normalize(bundle['svd'].transform(weighted))
        labels=bundle['kmeans'].predict(features)
    dest.parent.mkdir(parents=True,exist_ok=True)
    rows=positive=0
    with dest.open('w',encoding='utf-8',newline='') as f:
        f.write('ID,Ans\n')
        for part in pd.read_csv(src/'check_index.csv',dtype={'ID':'str','x_ID':'int64','y_ID':'int64'},chunksize=250000):
            x=part['x_ID'].to_numpy();y=part['y_ID'].to_numpy()
            ans=(labels[x]==labels[y]).astype(np.uint8)
            out=pd.DataFrame({'ID':part['ID'],'Ans':ans})
            out.to_csv(f,index=False,header=False)
            rows+=len(part);positive+=int(ans.sum())
    result={'rows':rows,'positive':positive,'negative':rows-positive,'titles':len(titles),'feature_shape':list(features.shape),'seconds':time.perf_counter()-start,'input_directory':str(src),'output':str(dest)}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input_directory');p.add_argument('output_csv');p.add_argument('--model',default=None)
    a=p.parse_args();print(json.dumps(predict(a.input_directory,a.output_csv,a.model),ensure_ascii=False,indent=2))
