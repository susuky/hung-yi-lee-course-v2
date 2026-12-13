from pathlib import Path
import urllib.request,zipfile
ROOT=Path(__file__).resolve().parent
URL='https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip'
dest=ROOT/'data/cornell_movie_dialogs_corpus.zip'
dest.parent.mkdir(parents=True,exist_ok=True)
print('Downloading Cornell Movie-Dialogs Corpus...')
urllib.request.urlretrieve(URL,dest)
with zipfile.ZipFile(dest) as z:
    z.extractall(ROOT/'data/raw')
print('Saved raw data. Run: python prepare.py')
