"""S2VT and Luong general attention on the original Spring 2017 HW2 features."""
from pathlib import Path
import os,json,re
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
import numpy as np
import tensorflow as tf

ROOT=Path(__file__).resolve().parent
PAD,BOS,EOS,UNK=0,1,2,3

def load_data():
    return json.loads((ROOT/"data/dataset.json").read_text(encoding="utf-8"))

def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.lower())

def encode_caption(text,vocab,max_words=28):
    lookup={w:i for i,w in enumerate(vocab)}
    words=[lookup.get(w,UNK) for w in tokenize(text)[:max_words]]
    previous=np.full(max_words+1,PAD,dtype=np.int32)
    target=previous.copy()
    previous[:len(words)+1]=[BOS]+words
    target[:len(words)+1]=words+[EOS]
    return previous,target

def decode_tokens(ids,vocab):
    words=[]
    for i in ids:
        if int(i)==EOS:break
        if int(i) in (PAD,BOS):continue
        words.append("unk" if int(i)==UNK else vocab[int(i)])
    return " ".join(words)

def load_features(ids,feature_dir=None):
    folder=Path(feature_dir) if feature_dir is not None else ROOT/"data/features"
    return np.stack([np.load(folder/(i+".npy"),allow_pickle=False).astype(np.float32) for i in ids])

class CaptionModel(tf.keras.Model):
    def __init__(self,vocab_size,attention=False,projection=64,hidden=96,embedding=64):
        super().__init__()
        self.vocab_size=vocab_size
        self.use_attention=attention
        self.projection_size=projection
        self.hidden_size=hidden
        self.embedding_size=embedding
        self.project=tf.keras.layers.Dense(projection,name="video_projection")
        self.word=tf.keras.layers.Embedding(vocab_size,embedding,name="word_embedding")
        self.upper=tf.keras.layers.LSTM(hidden,return_sequences=True,return_state=True,name="upper_lstm")
        self.lower=tf.keras.layers.LSTM(hidden,return_sequences=True,return_state=True,name="lower_lstm")
        if attention:
            self.query=tf.keras.layers.Dense(hidden,use_bias=False,name="general_query")
            self.fuse=tf.keras.layers.Dense(hidden,activation="tanh",name="attentional_hidden")
        self.output_layer=tf.keras.layers.Dense(vocab_size,name="vocabulary_logits")

    def project_video(self,features):
        # Per-frame RMS scaling, with no fitted statistics or test-data fitting.
        x=tf.math.l2_normalize(features,axis=-1)*tf.sqrt(tf.cast(tf.shape(features)[-1],tf.float32))
        return self.project(x)

    def read_memory(self,hidden,memory):
        if not self.use_attention:
            shape=tf.concat([tf.shape(hidden)[:2],tf.shape(memory)[1:2]],axis=0)
            return hidden,tf.zeros(shape,dtype=hidden.dtype)
        scores=tf.einsum("bth,bsh->bts",self.query(hidden),memory)
        weights=tf.nn.softmax(scores,axis=-1)
        context=tf.einsum("bts,bsh->bth",weights,memory)
        return self.fuse(tf.concat([hidden,context],axis=-1)),weights

    def call(self,inputs,training=False):
        features,previous=inputs
        n=tf.shape(features)[0]
        frames=tf.shape(features)[1]
        words=tf.shape(previous)[1]
        projected=self.project_video(features)
        # Zero padding is AFTER the learned projection: its bias is not reapplied.
        upper_in=tf.concat([projected,tf.zeros([n,words,self.projection_size])],axis=1)
        upper_out,_,_=self.upper(upper_in,training=training)
        word_in=tf.concat([tf.zeros([n,frames,self.embedding_size]),self.word(previous)],axis=1)
        lower_out,_,_=self.lower(tf.concat([upper_out,word_in],axis=-1),training=training)
        hidden,weights=self.read_memory(lower_out[:,frames:,:],upper_out[:,:frames,:])
        return self.output_layer(hidden),weights

    @tf.function(reduce_retracing=True)
    def encode(self,features):
        memory,upper_h,upper_c=self.upper(self.project_video(features),training=False)
        zeros=tf.zeros([tf.shape(features)[0],tf.shape(features)[1],self.embedding_size])
        _,lower_h,lower_c=self.lower(tf.concat([memory,zeros],axis=-1),training=False)
        return memory,(upper_h,upper_c,lower_h,lower_c)

    @tf.function(reduce_retracing=True)
    def step(self,previous,state,memory):
        upper_h,upper_c,lower_h,lower_c=state
        upper_output,new_upper=self.upper.cell(
            tf.zeros([tf.shape(previous)[0],self.projection_size]),[upper_h,upper_c],training=False)
        lower_output,new_lower=self.lower.cell(
            tf.concat([upper_output,self.word(previous)],axis=-1),[lower_h,lower_c],training=False)
        hidden,weights=self.read_memory(lower_output[:,None,:],memory)
        logits=self.output_layer(hidden[:,0,:])
        return logits,(new_upper[0],new_upper[1],new_lower[0],new_lower[1]),weights[:,0,:]

    @tf.function(reduce_retracing=True)
    def greedy(self,features,max_steps=29):
        memory,state=self.encode(features)
        batch=tf.shape(features)[0]
        previous=tf.fill([batch],BOS)
        ended=tf.zeros([batch],tf.bool)
        ids=tf.TensorArray(tf.int32,size=max_steps)
        alphas=tf.TensorArray(tf.float32,size=max_steps)
        forbid=tf.reduce_sum(tf.one_hot([PAD,BOS],self.vocab_size,on_value=-1e9,off_value=0.0),axis=0)
        for t in tf.range(max_steps):
            logits,state,alpha=self.step(previous,state,memory)
            predicted=tf.argmax(logits+forbid,axis=-1,output_type=tf.int32)
            predicted=tf.where(ended,EOS,predicted)
            ids=ids.write(t,predicted)
            alphas=alphas.write(t,alpha)
            ended=tf.logical_or(ended,predicted==EOS)
            previous=predicted
        return tf.transpose(ids.stack(),[1,0]),tf.transpose(alphas.stack(),[1,0,2])


def build_model(attention,seed=20170324):
    data=load_data()
    tf.keras.utils.set_random_seed(seed)
    model=CaptionModel(len(data["vocab"]),attention=attention)
    model((tf.zeros([1,80,4096]),tf.zeros([1,29],tf.int32)))
    return model

def restored_model(name="attention"):
    model=build_model(name=="attention")
    model.load_weights(ROOT/"weights"/(name+"-best.weights.h5"))
    return model

def token_loss(logits,target):
    losses=tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target,logits=logits)
    mask=tf.cast(target!=PAD,tf.float32)
    numerator=tf.reduce_sum(losses*mask)
    count=tf.reduce_sum(mask)
    return numerator/count,numerator,count

def greedy_captions(model,features,vocab,batch_size=16):
    texts=[];all_ids=[];all_weights=[]
    for start in range(0,len(features),batch_size):
        ids,weights=model.greedy(tf.convert_to_tensor(features[start:start+batch_size]))
        a=ids.numpy()
        texts.extend(decode_tokens(row,vocab) for row in a)
        all_ids.extend(a.tolist());all_weights.extend(weights.numpy().tolist())
    return texts,all_ids,all_weights

def beam_caption(model,features,vocab,width=3,alpha=0.,max_steps=29):
    memory,state=model.encode(tf.convert_to_tensor(features[None,...]))
    # Each beam keeps tokens, recurrent state, accumulated log probability, and EOS status.
    beams=[([],state,0.,False)]
    def rank(item):
        length=max(1,len(item[0]))
        return item[2]/(((5.+length)/6.)**alpha)
    for _ in range(max_steps):
        choices=[]
        for tokens,state,total,finished in beams:
            if finished:
                choices.append((tokens,state,total,True));continue
            previous=tf.constant([tokens[-1] if tokens else BOS],tf.int32)
            logits,next_state,_=model.step(previous,state,memory)
            logp=tf.nn.log_softmax(logits[0]).numpy()
            logp[[PAD,BOS]]=-np.inf
            for index in np.argsort(-logp,kind="stable")[:width]:
                choices.append((tokens+[int(index)],next_state,total+float(logp[index]),int(index)==EOS))
        choices.sort(key=lambda x:(-rank(x),x[0]))
        beams=choices[:width]
        if all(x[3] for x in beams):break
    best=beams[0]
    return {"caption":decode_tokens(best[0],vocab),"tokens":best[0],"log_probability":best[2],
            "ranking_score":rank(best),"beam":width,"alpha":alpha}

def scheduled_inputs(model,features,previous,target,teacher_probability,seed=123):
    """Keep weights fixed and display the input path chosen at each token."""
    memory,state=model.encode(tf.convert_to_tensor(features))
    rng=np.random.default_rng(seed)
    incoming=np.full(len(features),BOS,dtype=np.int32)
    used=[];losses=[];choices=[]
    for t in range(previous.shape[1]):
        used.append(incoming.tolist())
        logits,state,_=model.step(tf.constant(incoming),state,memory)
        losses.append(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target[:,t],logits=logits).numpy())
        logits_np=logits.numpy();logits_np[:,[PAD,BOS]]=-np.inf
        predicted=logits_np.argmax(axis=1).astype(np.int32)
        choose=rng.random(len(features))<teacher_probability
        choices.append(choose.tolist())
        incoming=np.where(choose,target[:,t],predicted).astype(np.int32)
    mask=target!=PAD
    cross_entropy=float((np.array(losses).T*mask).sum()/mask.sum())
    return {"teacher_probability":teacher_probability,"used_inputs":np.array(used).T.tolist(),
            "teacher_choices_for_next_input":np.array(choices).T.tolist(),"token_cross_entropy":cross_entropy}
