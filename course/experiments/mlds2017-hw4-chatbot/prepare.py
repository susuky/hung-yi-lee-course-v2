"""Build a small, movie-disjoint Cornell dialogue experiment."""
import ast, collections, json, random, re, unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SPECIAL=['<pad>','<bos>','<eos>','<unk>']
def tokens(text):
    text=re.sub(r'<[^>]*>', ' ', text)
    text=unicodedata.normalize('NFKD',text).encode('ascii','ignore').decode().lower()
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[.!?,]",text)
def main():
    raw=ROOT/'data/raw/cornell movie-dialogs corpus'
    lines={}
    for line in (raw/'movie_lines.txt').read_text(encoding='iso-8859-1').splitlines():
        p=line.split(' +++$+++ ',4)
        if len(p)==5: lines[p[0]]={'movie':p[2],'text':p[4],'tokens':tokens(p[4])}
    convs=[]
    all_pairs=0
    for row in (raw/'movie_conversations.txt').read_text(encoding='iso-8859-1').splitlines():
        p=row.split(' +++$+++ ')
        if len(p)!=4: continue
        seq=ast.literal_eval(p[3])
        for a,b in zip(seq,seq[1:]):
            if a not in lines or b not in lines: continue
            all_pairs+=1
            src,tgt=lines[a],lines[b]
            if not (2<=len(src['tokens'])<=12 and 2<=len(tgt['tokens'])<=12): continue
            if not any(t[0].isalpha() for t in src['tokens']+tgt['tokens']): continue
            convs.append({'movie':p[2],'input_id':a,'reply_id':b,'input':src['text'],'reply':tgt['text'],'input_tokens':src['tokens'],'reply_tokens':tgt['tokens']})
    movies=sorted({p['movie'] for p in convs},key=lambda x:int(x[1:]))
    rng=random.Random(20170519)
    rng.shuffle(movies)
    groups={'dev':set(movies[:60]),'test':set(movies[60:120]),'train':set(movies[120:])}
    limits={'train':4096,'dev':128,'test':128}
    splits={}
    for name,group in groups.items():
        candidates=[p for p in convs if p['movie'] in group]
        rng.shuffle(candidates)
        splits[name]=candidates[:limits[name]]
    freq=collections.Counter(t for p in splits['train'] for t in p['input_tokens']+p['reply_tokens'])
    vocab=SPECIAL+[w for w,c in freq.most_common(2000) if c>=2]
    data={'source':{'name':'Cornell Movie-Dialogs Corpus','url':'https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html','download':'https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip'},'settings':{'seed':20170519,'min_tokens':2,'max_tokens':12,'max_vocab_words':2000,'min_count':2,'split_unit':'movie','movie_splits':{k:sorted(v,key=lambda x:int(x[1:])) for k,v in groups.items()}},'vocab':vocab,'splits':splits,'counts':{'lines':len(lines),'all_adjacent_pairs':all_pairs,'length_filtered_pairs':len(convs),'eligible_movies':len(movies),'selected_pairs':{k:len(v) for k,v in splits.items()},'vocab':len(vocab)}}
    vocab_set=set(vocab)
    data['counts']['unknown_fraction']={name:{side:sum(t not in vocab_set for p in pairs for t in p[side])/sum(len(p[side]) for p in pairs) for side in ['input_tokens','reply_tokens']} for name,pairs in splits.items()}
    (ROOT/'data/data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(data['counts'],ensure_ascii=False))
if __name__=='__main__': main()
