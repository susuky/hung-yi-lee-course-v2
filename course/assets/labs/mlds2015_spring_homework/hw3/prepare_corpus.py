"""Prepare the public MSR corpus and the five-option task used by Spring 2015 HW3."""
from pathlib import Path
import argparse, collections, csv, json, re, unicodedata
import numpy as np
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>", "<num>"]
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*|\d+(?:[.,]\d+)*|[.,!?;:]")
def tokens(text):
    text = text.replace("\x91", "'").replace("\x92", "'").replace("’", "'")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return ["<num>" if s[0].isdigit() else s for s in TOKEN.findall(text)]
def body_text(path):
    text = path.read_bytes().decode("latin-1")
    start = re.search(r"(?im)^\**END\**THE SMALL PRINT![^\n]*$", text)
    if start is None:
        start = re.search(r"(?im)^.*\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*$", text)
    if start is None:
        raise ValueError("No observed Gutenberg body marker: "+path.name)
    ends = list(re.finditer(r"(?im)^[ \t*]*(?:end\s+of\s+(?:(?:the|this)\s+)?)?(?:the\s+)?project\s+gutenberg\s+(?:e[- ]?text|ebook)\b", text))
    end = next((m.start() for m in ends if m.start() > max(start.end(), int(len(text)*.7))), len(text))
    return text[start.end():end], {"start":start.end(), "end":end, "file_bytes":len(text), "marker":start.group(0).strip()}
def sentences(text):
    current=[]
    for word in tokens(text):
        if word in ".!?":
            if current: yield current
            current=[]
        else:
            current.append(word)
    if current: yield current
def parse_questions(path):
    groups={}
    for line in path.read_text(encoding="utf-8").splitlines():
        m=re.fullmatch(r"(\d+)([a-e])\)\s*(.*?)\s*\[(.*?)\](.*)", line)
        if m is None: raise ValueError(line)
        i,opt,left,word,right=m.groups()
        seq=tokens(left+" "+word+" "+right)
        if seq and seq[-1] in ".!?": seq=seq[:-1]
        groups.setdefault(int(i),[]).append({"option":opt,"prefix":left,"word":word,"suffix":right,"tokens":seq})
    return [{"id":i,"candidates":groups[i]} for i in sorted(groups)]
def prepare(source,out,vocab_size=10000,seed=2015,valid_books=52,max_length=80):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    books=sorted((source/"Holmes_Training_Data").glob("*.TXT"))
    rng=np.random.default_rng(seed)
    valid=set(int(i) for i in rng.permutation(len(books))[:valid_books])
    counts=collections.Counter(); manifest=[]
    for i,p in enumerate(books):
        body,bounds=body_text(p); lens=collections.Counter()
        used=0;words=0
        for sent in sentences(body):
            lens[len(sent)]+=1
            if 2<=len(sent)<=max_length:
                used+=1;words+=len(sent)+1
                if i not in valid: counts.update(sent)
        manifest.append({"file":p.name,"split":"validation" if i in valid else "train","sentences":sum(lens.values()),"used_sentences":used,"target_tokens":words,"lengths":dict(sorted(lens.items())),"bounds":bounds})
    ranked=sorted(((w,n) for w,n in counts.items() if w not in SPECIAL),key=lambda z:(-z[1],z[0]))
    vocab=SPECIAL+[w for w,n in ranked[:vocab_size-len(SPECIAL)]]
    word_to_id={w:i for i,w in enumerate(vocab)}
    unknown={"train":0,"validation":0}; total={"train":0,"validation":0}
    streams={"train":[],"validation":[]}; offsets={"train":[0],"validation":[0]}; doc_ids={"train":[],"validation":[]}
    for i,p in enumerate(books):
        split="validation" if i in valid else "train";body,_=body_text(p)
        for sent in sentences(body):
            if not 2<=len(sent)<=max_length: continue
            ids=[word_to_id.get(w,3) for w in sent]
            unknown[split]+=ids.count(3);total[split]+=len(ids)
            seq=np.asarray([1]+ids+[2],dtype=np.uint16)
            streams[split].append(seq);offsets[split].append(offsets[split][-1]+len(seq));doc_ids[split].append(i)
    saved={}
    for split in streams:
        ids=np.concatenate(streams[split])
        np.save(out/(split+"-tokens.npy"),ids)
        np.save(out/(split+"-offsets.npy"),np.asarray(offsets[split],dtype=np.int64))
        np.save(out/(split+"-book-index.npy"),np.asarray(doc_ids[split],dtype=np.uint16))
        saved[split]={"books":sum(r["split"]==split for r in manifest),"sentences":len(doc_ids[split]),"tokens_with_markers":len(ids),"target_tokens":len(ids)-len(doc_ids[split]),"word_tokens":total[split],"unknown_words":unknown[split],"unknown_fraction":unknown[split]/total[split]}
    qfile=source/"MSR_Sentence_Completion_Challenge_V1/Data/Holmes.machine_format.questions.txt"
    q=parse_questions(qfile)
    for g in q:
        for c in g["candidates"]:c["ids"]=[1]+[word_to_id.get(w,3) for w in c["tokens"]]+[2]
    (out/"questions.json").write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"vocabulary.json").write_text(json.dumps({"tokens":vocab,"counts":[counts.get(w,0) for w in vocab],"built_from":"train books only"},ensure_ascii=False,indent=2),encoding="utf-8")
    cfg={"vocab_size":len(vocab),"split_seed":seed,"validation_books":valid_books,"min_sentence_words":2,"max_sentence_words":max_length,"lowercase":True,"body_markers":"Gutenberg small-print end / START marker; trailing Gutenberg footer after 70%","segmentation":"period/exclamation/question mark; commas, semicolons and colons are tokens; final stop becomes EOS","numbers":"<num>","encoding":"source bytes latin-1; ASCII transliteration for tokenization"}
    report={"config":cfg,"source":source.as_posix(),"books":manifest,"splits":saved,"questions":{"count":len(q),"candidate_rows":sum(len(x["candidates"]) for x in q),"development_ids":[1,520],"test_ids":[521,1040],"answers_used_during_preparation":False}}
    (out/"corpus-manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"config":cfg,"splits":saved,"questions":report["questions"]},ensure_ascii=False),flush=True)
    return report
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",default="sources/data/ml2015-spring-hw3/original");ap.add_argument("--out",default="assets/labs/mlds2015_spring_homework/hw3/data");ap.add_argument("--vocab-size",type=int,default=10000);ap.add_argument("--seed",type=int,default=2015);ap.add_argument("--validation-books",type=int,default=52);ap.add_argument("--max-length",type=int,default=80);a=ap.parse_args()
    prepare(a.source,a.out,a.vocab_size,a.seed,a.validation_books,a.max_length)
