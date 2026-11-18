"""MLDS 2017 language model: public MSR mirror, book-level split, reproducible subset."""
import csv,json,re,time,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT/'datasets/language-modeling-2017/original'
OUT=ROOT/'experiments/output/language-modeling-2017'
OUT.mkdir(parents=True,exist_ok=True)
SEED=1701
TOKEN=re.compile(r"[a-z]+(?:['-][a-z]+)*|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[.,!?;:]")
def tokenize(text):
    text=text.lower().replace('\u2019',"'").replace('\u2018',"'").replace('\u2014',' ').replace('\u2013',' ')
    return ['<num>' if t[0].isdigit() else t for t in TOKEN.findall(text)]
def body_of(raw):
    start=0;end=len(raw);method='fixed_margin'
    modern=list(re.finditer(r'(?im)^.{0,8}START OF (?:THIS |THE )?PROJECT GUTENBERG.{0,300}$',raw[:40000]))
    small=list(re.finditer(r'(?is)\*END\*THE SMALL PRINT!.{0,250}?\*END\*',raw[:40000]))
    if modern:
        start=modern[-1].end();method='gutenberg_start'
    elif small:
        start=small[-1].end();method='small_print_end'
    else:
        start=min(20000,len(raw)//10)
    endings=list(re.finditer(r"(?im)^(?:\*{0,8}\s*END OF (?:THE |THIS )?PROJECT GUTENBERG|END OF PROJECT GUTENBERG'S).{0,300}$",raw))
    endings=[m for m in endings if m.start()>start+10000]
    if endings:end=endings[-1].start()
    else:end=max(start,len(raw)-min(10000,len(raw)//20))
    return raw[start:end],{'start':start,'end':end,'original_characters':len(raw),'header_rule':method,'end_marker':bool(endings)}
def main():
    start=time.perf_counter()
    files=sorted((ORIG/'Holmes_Training_Data').glob('*.TXT'))
    rng=np.random.default_rng(SEED);perm=rng.permutation(len(files))
    split_ids={'train':perm[:400],'validation':perm[400:461],'test':perm[461:]}
    records={};books=[];seen=set()
    for split,ids in split_ids.items():
        selected=[]
        for index in ids:
            path=files[int(index)];data=path.read_bytes()
            try:raw=data.decode('utf-8');encoding='utf-8'
            except UnicodeDecodeError:raw=data.decode('cp1252',errors='replace');encoding='cp1252'
            body,trim=body_of(raw)
            body=body.replace('"',' ').replace('\u201c',' ').replace('\u201d',' ')
            candidates=[]
            for piece in re.split(r'(?<=[.!?])\s+',re.sub(r'\s+',' ',body)):
                tokens=tokenize(piece)
                if 5<=len(tokens)<=30 and sum(t[0].isalpha() for t in tokens)>=3 and not any(s in tokens for s in ['gutenberg','etext','copyright','www','http']):
                    candidates.append(tokens)
            want=30 if split=='train' else 10
            take=[]
            for ci in rng.permutation(len(candidates)):
                words=candidates[int(ci)];key=' '.join(words)
                if key in seen:continue
                seen.add(key)
                take.append({'book':path.name,'candidate_index':int(ci),'words':words})
                if len(take)>=want:break
            selected.extend(take)
            books.append({'book':path.name,'split':split,'encoding':encoding,'candidate_sentences':len(candidates),'selected_sentences':len(take),**trim})
        records[split]=selected
    counts=collections.Counter(w for row in records['train'] for w in row['words'])
    vocab=['<unk>','<eos>']+[w for w,n in sorted(counts.items(),key=lambda z:(-z[1],z[0]))[:11998]]
    index={w:i for i,w in enumerate(vocab)}
    V=len(vocab);PAD=V;BOS=V+1
    arrays={};stats={}
    for split,rows in records.items():
        a=np.full((len(rows),31),PAD,np.int32);lengths=[]
        for i,row in enumerate(rows):
            ids=[index.get(w,0) for w in row['words']]+[1]
            a[i,:len(ids)]=ids;lengths.append(len(ids));row['ids']=ids
        arrays[split]=a;arrays[split+'_lengths']=np.array(lengths,np.int32)
        mask=a!=PAD
        stats[split]={'sentences':len(rows),'books':len(split_ids[split]),'target_tokens_including_eos':int(mask.sum()),'unknown_tokens':int((a==0).sum()),'unknown_rate':float((a==0).sum()/mask.sum())}
    q=list(csv.DictReader((ORIG/'testing_data.csv').open(encoding='utf-8-sig')))
    questions=[]
    for row in q:
        before,after=row['question'].split('_____')
        pre=tokenize(before);suffix=tokenize(after)
        choices=[row[chr(97+i)+')'] for i in range(5)]
        option_words=[tokenize(x) for x in choices]
        if any(len(x)!=1 for x in option_words):raise ValueError(('non-single-word option',row['id'],option_words))
        words=[pre+x+suffix for x in option_words]
        questions.append({'id':int(row['id']),'question':row['question'],'choices':choices,'blank_index':len(pre),'words':words,'ids':[[index.get(w,0) for w in z]+[1] for z in words],'choice_ids':[index.get(z[0],0) for z in option_words]})
    payload={'seed':SEED,'vocabulary':vocab,'vocabulary_size':V,'pad_input_id':PAD,'bos_input_id':BOS,'eos_output_id':1,'unknown_id':0,'stats':stats,'books':books,'sentences':records,'questions':questions,'preprocessing':{'tokenization':TOKEN.pattern,'case':'lowercase','numbers':'<num>','sentence_length':'5 to 30 tokens before EOS; longer sentences excluded, not truncated','split':'400 training,61 validation,61 test book files; seed1701 permutation of sorted filenames','selection':'30 train or10 validation/test sentences per book, sampled without replacement; exact sentence strings used once across all selected splits','vocabulary':'most frequent11998 token types from selected training sentences only, plus unk/eos; PAD and BOS input-only','state':'reset at every sentence','full_corpus_used_for_training':False,'training_source':'https://github.com/pochih/Sentence-Completion','test_answers_used_for_fitting':False}}
    np.savez_compressed(OUT/'data.npz',**arrays)
    (OUT/'data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={'stats':stats,'vocabulary_size':V,'training_token_types':len(counts),'header_rules':dict(collections.Counter(b['header_rule'] for b in books)),'short_books':[b for b in books if b['selected_sentences']<(30 if b['split']=='train' else 10)],'questions':len(questions),'all_choices_in_vocabulary':sum(all(v!=0 for v in q['choice_ids']) for q in questions),'unknown_options':sum(v==0 for q in questions for v in q['choice_ids']),'sample_sentences':{s:records[s][:3] for s in records},'seconds':round(time.perf_counter()-start,2)}
    (OUT/'data-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
