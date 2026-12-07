"""Figures derived from each Notebook's current values and training run."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import notebook_tools as nt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"figure.dpi":120,"savefig.dpi":160,"axes.spines.top":False,"axes.spines.right":False})
BLUE="#2563a6";ORANGE="#d86b20";GREEN="#168567";PURPLE="#8253a7"
def heat(ax,x,title,rows=None,columns=None,limits=None,fmt=".3g",cmap="viridis"):
 a=np.asarray(x);im=ax.imshow(a,aspect="auto",cmap=cmap,vmin=None if limits is None else limits[0],vmax=None if limits is None else limits[1])
 ax.set_title(title)
 if rows is not None:ax.set_yticks(range(len(rows)),rows)
 elif len(a)<=12:ax.set_yticks(range(len(a)))
 if columns is not None:ax.set_xticks(range(len(columns)),columns,rotation=0)
 if a.size<=100:
  lo,hi=im.get_clim()
  for (i,j),v in np.ndenumerate(a):
   txt=format(float(v),fmt);ax.text(j,i,txt,ha="center",va="center",color="white" if np.dot(im.cmap(im.norm(v))[:3],[.299,.587,.114])<.48 else "#111111",fontsize=9)
 return im
def writer(out):
 folder=Path(out)/"figures";folder.mkdir(exist_ok=True);items=[]
 def put(fig,id,section,title,alt,caption):
  name=id+".png";fig.savefig(folder/name,bbox_inches="tight",facecolor="white");plt.close(fig);w,h=Image.open(folder/name).size
  items.append({"id":id,"filename":name,"section_id":section,"title":title,"alt":alt,"caption":caption,"width":w,"height":h})
 return put,items
def homework1(r,tr,out):
 put,items=writer(out);q=r["training_statistics"]
 fig,axs=plt.subplots(1,3,figsize=(10.5,4.3),layout="constrained")
 for ax,a,title in zip(axs,[q["inputs"]["train"],q["train_transformed"],q["held_out_transformed"]],["Training input","Training-only standardization","Held-out transformed"]):
  limits=None if title=="Training input" else (min(np.min(q["train_transformed"]),np.min(q["held_out_transformed"])),max(np.max(q["train_transformed"]),np.max(q["held_out_transformed"])))
  im=heat(ax,a,title,columns=["x0","x1","x2"],limits=limits);fig.colorbar(im,ax=ax,shrink=.65)
 put(fig,"hw1-01-standardization","heldout-normalization","訓練統計與保留資料","三格依序顯示訓練輸入、標準化後訓練值與保留資料值","各格列出實際數值；常數座標使用分母1，保留資料沿用訓練平均與尺度。")
 q=r["utterance_context"];a=np.asarray([v["vector"] for v in q["rows"]]);names=[x["utterance"].replace("demo","")+":"+str(x["frame"]) for x in q["rows"]]
 fig,ax=plt.subplots(figsize=(10.5,4.4),layout="constrained");im=heat(ax,a,"Context stays inside each utterance",rows=names);ax.set_xlabel("Concatenated coordinate");fig.colorbar(im,ax=ax,shrink=.8)
 put(fig,"hw1-02-context","context-within-utterance","句內前後文","五個frame的context串接矩陣，列標籤包含句子與frame編號","邊界位置重複該句的第一格或最後一格；更改radius會改變矩陣寬度。")
 q=r["dnn_step"];fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout="constrained")
 for i,ax in enumerate(axs):
  x=np.arange(len(q["before"]["probabilities"][i]));ax.bar(x-.18,q["before"]["probabilities"][i],.36,label="Before",color=BLUE);ax.bar(x+.18,q["after"]["probabilities"][i],.36,label="After",color=ORANGE);ax.set_xticks(x);ax.set_ylim(0,1);ax.set_title(f"Example {i}; target={q['inputs']['target'][i]}");ax.set_xlabel("Class");ax.legend()
 axs[0].set_ylabel("Probability")
 put(fig,"hw1-03-output-update","forward-again-after-update","一次更新前後的輸出","兩個例子的三類機率以共同0到1縱軸比較更新前後","同一批參數一起更新後，兩筆輸入重新計算hidden與Softmax。")
 rows=nt.parameter_rows(q);fig,ax=plt.subplots(figsize=(11,4.8),layout="constrained");xx=np.arange(len(rows));ax.bar(xx,[v["gradient"] for v in rows],color=BLUE);ax.axhline(0,color="#555",lw=.7);ax.set_xticks(xx,[v["parameter"] for v in rows],rotation=70,ha="right");ax.set_ylabel("Gradient of mean loss");ax.set_title("All 17 parameter gradients")
 put(fig,"hw1-04-gradients","mean-of-two-complete-gradients","17個平均梯度","長條逐一顯示兩筆平均loss對17個參數的梯度","正負方向由同一個平均loss決定；完整初值、梯度和更新值列在Notebook表格。")
 q=r["phone_marginal"];fig,axs=plt.subplots(1,2,figsize=(9.5,4),sharey=True,layout="constrained")
 for ax,d,title in zip(axs,[q["probability_48"],q["probability_39"]],["48-phone probabilities","Merged 39-phone probabilities"]):
  d={k:v for k,v in d.items() if v!=0};ax.bar(list(d),list(d.values()),color=BLUE);ax.set_title(title);ax.set_ylim(0,1);ax.bar_label(ax.containers[0],fmt="%.3f",padding=3)
 axs[0].set_ylabel("Probability")
 put(fig,"hw1-05-phone-marginal","argmax-before-or-after-merge","先取最大值與先合併機率","左側列原音素非零機率，右側列映到39類後加總的機率","aa與ao的機率合併後，最大類別可能改變；兩種輸出決策在表格中各自列明。")
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 for name,m in tr["models"].items():
  h=m["history"];line=axs[0].plot([z["epoch"] for z in h],[z["train"]["mean_nll"] for z in h],label=name+" train")[0]
  axs[0].plot([z["epoch"] for z in h],[z["validation"]["mean_nll"] for z in h],ls="--",color=line.get_color(),label=name+" valid")
  axs[1].plot([z["epoch"] for z in h],[z["validation"]["accuracy"] for z in h],label=name)
 for ax in axs:ax.set_xlabel("Epoch");ax.grid(alpha=.2);ax.legend(fontsize=8)
 axs[0].set_ylabel("Mean NLL");axs[0].set_title("Current training run");axs[1].set_ylabel("Validation frame accuracy");axs[1].set_ylim(0,1);axs[1].set_title("Held-out speakers")
 put(fig,"hw1-06-learning","acoustic-learning-curves","三組聲學模型訓練曲線","左圖為三組模型的train與validation NLL，右圖比較validation逐幀正確率","曲線使用這一輪新生成的69維聲學資料，模型只依validation選定epoch。")
 root=Path(out)/"acoustic";data,meta=nt.ac.load_fixture(root/"data");sel=tr["selected"];p=np.load(root/sel/"best.npz");cfg=tr["models"][sel]["config"];phone39,ma,mb=nt.ex.read_maps();phone_idx={z["phone"]:z["index"] for z in mb};phones=meta["phone_inventory"];ids=[phone_idx[z] for z in phones];id_index={v:i for i,v in enumerate(ids)};cm=np.zeros((len(ids),len(ids)+1),int)
 for rec in data["test"]:
  x=nt.ac.context(rec["x"],cfg["radius"]);pred=nt.ac.predict_mlp(p,(x-p["mean"])/p["std"])[-1].argmax(1)
  for y,z in zip(rec["y"],pred):cm[id_index[int(y)],id_index.get(int(z),len(ids))]+=1
 nt.pd.DataFrame(cm,index=phones,columns=phones+["other 40"]).to_csv(Path(out)/"csv"/"selected-confusion.csv",index=True,index_label="true_phone")
 fig,ax=plt.subplots(figsize=(10,6),layout="constrained");im=heat(ax,cm,"Test frames: "+sel,rows=phones,columns=phones+["other"],limits=(0,int(cm.max())),fmt=".0f",cmap="Blues");ax.set_xlabel("Predicted 48-phone class");ax.set_ylabel("True phone");fig.colorbar(im,ax=ax,shrink=.7)
 put(fig,"hw1-07-confusion","acoustic-heldout-results","保留說話者的逐幀混淆","八種實際音素對八種預測音素及其他40類的混淆矩陣","列是真實標籤，欄是選定MLP的48類argmax；其他40個輸出類合成最後一欄。")
 nt.save(Path(out)/"figures/manifest.json",items);return items

def homework2(r,tr,out):
 put,items=writer(out)
 q=r["joint_feature_example"];em=np.asarray(q["emission"]);trans=np.asarray(q["transition"]);active=q["label_indices"];phones=q["inputs"]["phones"]
 fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained",gridspec_kw={"width_ratios":[2,1]})
 im=heat(axs[0],em[active],"Nonzero emission rows",rows=[f"{p} (ID {i})" for p,i in zip(phones,active)]);axs[0].set_xlabel("Feature dimension 0..68");fig.colorbar(im,ax=axs[0],shrink=.8)
 im=heat(axs[1],trans[np.ix_(active,active)],"Transition block",rows=phones,columns=phones,limits=(0,max(1,trans.max())),fmt=".0f");axs[1].set_xlabel("Next phone");axs[1].set_ylabel("Previous phone");fig.colorbar(im,ax=axs[1],shrink=.8)
 put(fig,"hw2-01-joint-feature","flatten-5616-coordinates","5,616維特徵的非零區塊","左圖列三個出現音素的69維emission列，右圖列這三個音素間的transition計數","完整向量依48×69再48×48展平；圖上只抽出非零音素列，所有座標保存在CSV。")
 q=r["viterbi_example"];dp=np.asarray(q["dynamic_program"]["table"]);path=q["dynamic_program"]["best"]["path"]
 fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained");im=heat(ax,dp.T,"Viterbi prefix scores",rows=[f"label {i}" for i in range(dp.shape[1])],columns=[f"t={i}" for i in range(len(dp))]);ax.plot(range(len(path)),np.asarray(path)+.22,"o-",color="#ef633b",lw=2,ms=7,markerfacecolor="#ef633b",label="Best full path");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.08));fig.colorbar(im,ax=ax,shrink=.75)
 put(fig,"hw2-02-viterbi","viterbi-complete-table","完整前綴最優表","三個標籤對四個時間點的DP分數，橘線沿回溯得到最佳路徑","每格分數包含到該時間點的emission與transition；數值表和27個候選前驅都隨本輪設定重算。")
 paths=q["paths"];scores=np.asarray([z["score"] for z in paths]);best=q["enumeration_best"];ix=next(i for i,p in enumerate(paths) if p["path"]==best["path"])
 fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained");ax.plot(np.arange(len(scores)),scores,".",color=BLUE);ax.scatter([ix],[scores[ix]],s=90,color=ORANGE,zorder=3);ax.annotate("Best "+str(best["path"]),(ix,scores[ix]),xytext=(10,-18),textcoords="offset points");ax.set_xlabel("Candidate index (lexicographic order)");ax.set_ylabel("Sequence score");ax.set_title("All "+str(len(scores))+" paths");ax.grid(alpha=.2)
 put(fig,"hw2-03-enumeration","enumerate-four-frame-paths","81條路徑逐一計分","候選依標籤序列字典順序排列，橘點標示最高分路徑","枚舉的勝者與Viterbi回溯對上；同分時使用固定的完整路徑順序。")
 q=r["loss_augmented"];fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout="constrained",gridspec_kw={"width_ratios":[2,1]});g=np.asarray(q["gradient"]);axs[0].bar(range(len(g)),g,color=BLUE);axs[0].axhline(0,lw=.8,color="#333");axs[0].set_xlabel("12 node + 9 transition coordinates");axs[0].set_ylabel("Hinge gradient");axs[0].set_title("Loss-augmented update")
 bars=axs[1].bar(["Before","After"],[q["hinge"],q["after_hinge"]],color=[BLUE,ORANGE]);axs[1].bar_label(bars,fmt="%.4f",padding=4);axs[1].set_ylim(0,max(q["hinge"],q["after_hinge"])*1.2+.1);axs[1].set_title("Recompute max after update");axs[1].set_ylabel("Structured hinge")
 put(fig,"hw2-04-hinge","hinge-one-update","Loss-augmented梯度與新hinge","左圖列21座標梯度，右圖比較更新前後重新推論的hinge","更新後再次搜尋最高的score加Hamming loss，沒有沿用更新前勝者的分數。")
 q=r["perceptron_trace"];a=np.asarray([q["events"][0]["before"]]+[x["after"] for x in q["events"]]);mx=max(abs(a).max(),1e-9)
 fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained");im=heat(ax,a.T,"Weights after every presentation",limits=(-mx,mx),cmap="coolwarm");ax.set_xlabel("Presentation (0 = initialization)");ax.set_ylabel("6 emission + 9 transition coordinates");fig.colorbar(im,ax=ax,shrink=.8)
 put(fig,"hw2-05-perceptron","perceptron-thirty-presentations","逐次呈現的感知機權重","每欄是一筆資料呈現後的15維權重，最左欄是零初始值","預測正確的呈現也計入平均權重分母；完整before、delta、after與running average都列在CSV。")
 q=r["edit_distance"];a=np.asarray(q["table"]);fig,ax=plt.subplots(figsize=(7.5,5),layout="constrained");im=heat(ax,a,"Levenshtein dynamic program",rows=["empty"]+q["inputs"]["reference"],columns=["empty"]+q["inputs"]["prediction"],fmt=".0f",cmap="Blues");ax.set_xlabel("Prediction prefix");ax.set_ylabel("Reference prefix");fig.colorbar(im,ax=ax,shrink=.7)
 put(fig,"hw2-06-edit-distance","edit-distance-dynamic-program","編輯距離前綴表","列為reference前綴，欄為prediction前綴，右下角是最少編輯次數","刪除、插入與替換都以成本1計算，相同音素的對角線移動成本0。")
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 for name,m in tr["models"].items():
  h=m["history"];xx=[z["epoch"] for z in h];axs[0].plot(xx,[z["validation"]["symbol_error_rate"] for z in h],marker=".",label=name);axs[1].plot(xx,[z["validation"]["frame_accuracy"] for z in h],marker=".",label=name)
 for ax in axs:ax.set_xlabel("Epoch");ax.legend();ax.grid(alpha=.2)
 axs[0].set_ylabel("Validation symbol error rate");axs[0].set_ylim(bottom=0);axs[1].set_ylabel("Validation frame accuracy");axs[1].set_ylim(0,1)
 put(fig,"hw2-07-training","structured-learning-history","結構模型的兩種評估曲線","左圖為validation音素字串錯誤率，右圖為逐幀正確率","兩種模型都由同一輪生成的資料訓練；checkpoint按字串錯誤率、再按逐幀正確率選擇。")
 root=Path(out)/"acoustic";data,meta=nt.ac.load_fixture(root/"data");sel=tr["selected"];rows=tr["models"][sel]["results"]["test"]["predictions"];j=max(range(len(rows)),key=lambda i:rows[i]["edit_distance"]);rec=data["test"][j];display_rows=[rec["y"]];names=["Reference"]
 for name in tr["models"]:
  p=np.load(root/name/"best.npz");w=p["weights"];D=len(p["mean"]);x=(rec["x"]-p["mean"])/p["std"];display_rows.append(nt.ac.fast_viterbi(x@w[:48*D].reshape(48,D).T,w[48*D:].reshape(48,48))[0]);names.append(name)
 phones=meta["phone_inventory"];_,ma,mb=nt.ex.read_maps();by={z["phone"]:z["index"] for z in mb};ids=[by[z] for z in phones];conv={v:i for i,v in enumerate(ids)};small=np.asarray([[conv.get(int(v),len(ids)) for v in row] for row in display_rows]);cmap=plt.get_cmap("tab10",len(ids)+1)
 fig,ax=plt.subplots(figsize=(12,3.6),layout="constrained");im=ax.imshow(small,aspect="auto",interpolation="nearest",cmap=cmap,vmin=-.5,vmax=len(ids)+.5);ax.set_yticks(range(len(names)),names);ax.set_xlabel("Frame");ax.set_title("Current test utterance: "+rec["id"]);cb=fig.colorbar(im,ax=ax,ticks=range(len(ids)+1),shrink=.9);cb.ax.set_yticklabels(phones+["other"])
 put(fig,"hw2-08-paths","structured-twenty-predictions","逐幀路徑與音素邊界","同一句的reference、perceptron與hinge預測以相同音素色碼逐幀排列","選取這輪所選模型編輯距離最高的test句；圖上顏色直接顯示邊界提前、延後或標籤改變。")
 nt.save(Path(out)/"figures/manifest.json",items);return items

def homework3(r,tr,out):
 put,items=writer(out);q=r["five_option_bigram"];choices=[x["choice"] for x in q["candidates"]]
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained");a=[x["prefix_only_probability"] for x in q["candidates"]];b=[x["full_log_probability"] for x in q["candidates"]]
 bars=axs[0].bar(choices,a,color=BLUE);axs[0].bar_label(bars,fmt="%.4f",padding=3);axs[0].set_ylim(0,max(a)*1.25);axs[0].set_ylabel("P(choice | prefix)");axs[0].set_title("Blank term")
 bars=axs[1].barh(choices,b,color=ORANGE);axs[1].bar_label(bars,fmt="%.4f",padding=3);axs[1].set_xlim(min(b)*1.25,0);axs[1].invert_yaxis();axs[1].set_xlabel("Sum of log probabilities");axs[1].set_title("Whole sentence (including EOS)")
 put(fig,"hw3-01-bigram","blank-versus-whole-sentence","空格單項與整句排序","左圖為五個候選的prefix條件機率，右圖為包含後文與EOS的整句log分數","兩圖的數值尺度分別是機率與log分數；整句計分把候選之後的條件也加進排序。")
 q=r["class_softmax"];fig,axs=plt.subplots(1,3,figsize=(12,4.3),layout="constrained",gridspec_kw={"width_ratios":[1,1.5,1.5]});cp=q["class_probabilities"]
 axs[0].bar(range(len(cp)),cp,color=BLUE);axs[0].set_xticks(range(len(cp)));axs[0].set_title("Class probability")
 words=q["word_probabilities"];axs[1].bar([x["word"] for x in words],[x["within_probability"] for x in words],color=ORANGE);axs[1].set_title("Within-class probability")
 bars=axs[2].bar([x["word"] for x in words],[x["probability"] for x in words],color=GREEN);axs[2].bar_label(bars,fmt="%.3f",padding=3);axs[2].set_title("Product; target="+q["inputs"]["target"])
 for ax in axs:ax.set_ylim(0,1);ax.set_ylabel("Probability")
 put(fig,"hw3-02-class-softmax","class-factored-softmax","類別機率乘上類內機率","三格依序列class、各詞在自己類內的條件機率，以及相乘後五詞機率","類內機率在各自類別中正規化；最後一格的五個機率加總為1。")
 q=r["rnn_step"];fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
 for j,stage in enumerate(["before","after"]):
  ss=q[stage]["steps"];hh=[x["hidden"] for x in ss];pp=[x["probabilities"] for x in ss]
  im=heat(axs[0,j],hh,stage.title()+" hidden",rows=[f"t={i}" for i in range(len(ss))],columns=["h0","h1"],limits=(-1,1),cmap="coolwarm");fig.colorbar(im,ax=axs[0,j],shrink=.7)
  im=heat(axs[1,j],pp,stage.title()+" output probabilities",rows=[f"t={i}" for i in range(len(ss))],columns=[str(k) for k in range(len(pp[0]))],limits=(0,1));fig.colorbar(im,ax=axs[1,j],shrink=.7)
 put(fig,"hw3-03-rnn-forward","rnn-forward-after-update","三步RNN更新前後","上排比較hidden狀態，下排比較各步五詞機率，前後各自採相同色階","一次BPTT更新所有31參數後，再由同一個初始hidden重算三步。")
 back=q["before"]["backward"];fig,axs=plt.subplots(1,2,figsize=(10.5,4.4),sharey=True,layout="constrained")
 allv=np.asarray([[x["from_output"],x["from_future"]] for x in back]);mx=max(abs(allv).max()*1.25,1e-6)
 for j,ax in enumerate(axs):
  xs=np.arange(len(back));ax.bar(xs-.18,[v["from_output"][j] for v in back],.36,color=BLUE,label="Current output");ax.bar(xs+.18,[v["from_future"][j] for v in back],.36,color=ORANGE,label="Future recurrence");ax.axhline(0,color="#333",lw=.7);ax.set_xticks(xs);ax.set_xlabel("Time");ax.set_ylim(-mx,mx);ax.set_title("Hidden coordinate "+str(j));ax.legend(fontsize=9)
 axs[0].set_ylabel("Gradient before tanh derivative")
 put(fig,"hw3-04-bptt","bptt-current-and-future","當下輸出與未來遞回的梯度","兩個hidden座標分別比較目前輸出與未來遞回帶來的訊號","兩項相加後，再乘1−h²得到hidden logit的梯度；最後一步的未來項為0。")
 saved=nt.load(nt.HERE/"hw3/training/training-results.json");mon=saved["monitors"];fig,ax=plt.subplots(figsize=(11,4.8),layout="constrained");xx=[x["step"] for x in mon];yy=[x["perplexity"] for x in mon];ax.plot(xx,yy,"o-",color=BLUE);ax.set_yscale("log");ax.set_xlabel("Parameter update");ax.set_ylabel("Validation-subset perplexity (log scale)");ax.set_title("Saved full training: 470 books, 2 epochs");best=next(x for x in mon if x["step"]==saved["best_step"]);ax.scatter([best["step"]],[best["perplexity"]],color=ORANGE,s=80,zorder=3);ax.annotate(f"Best step {best['step']}\nPPL {best['perplexity']:.4f}",(best["step"],best["perplexity"]),xytext=(-30,35),textcoords="offset points");ax.axvline(7669,ls="--",lw=.8,color="#777");ax.grid(alpha=.25)
 put(fig,"hw3-05-saved-learning","validation-checkpoint-trajectory","完整兩輪訓練的檢查點","九個時間點的validation子集perplexity，橘點是第11504步","這張圖讀取完整470本訓練的保存曲線；PPL使用對數縱軸，虛線是第一輪結束。")
 live=tr["training"];mon=live["monitors"];fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 axs[0].plot([x["step"] for x in live["history"]],[x["mean_nll"] for x in live["history"]],".-",color=BLUE);axs[0].set_ylabel("Current batch mean NLL");axs[0].set_title("Current short training")
 axs[1].plot([x["step"] for x in mon],[x["perplexity"] for x in mon],"o-",color=ORANGE);axs[1].set_yscale("log");axs[1].set_ylabel("Validation-subset PPL (log scale)");axs[1].set_title("Best step = "+str(live["best_step"]))
 for ax in axs:ax.set_xlabel("Update");ax.grid(alpha=.25)
 put(fig,"hw3-06-current-learning","train-language-model-from-files","本次短訓練的實際曲線","左圖列本次每批loss，右圖列同一次run的validation檢查點","修改參數後，這張圖會使用新的資料順序、模型大小與更新結果。")
 sf=tr["surface_evaluation"];first=sf["worked_first_five"][0];names=[x["option"]+": "+x["word"] for x in first];old=[float(x["rnn_whole"]) for x in first];new=[x["surface_rnn_whole"] for x in first];lims=(min(old+new)*1.23,0)
 fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharex=True,sharey=True,layout="constrained")
 for ax,values,title,color in zip(axs,[old,new],["Current RNN: mapped IDs","Current RNN: surface q"],[BLUE,ORANGE]):
  bars=ax.barh(names,values,color=color);ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9);ax.set_xlim(*lims);ax.set_title(title);ax.set_xlabel("Whole-sentence log score")
 axs[0].invert_yaxis()
 put(fig,"hw3-07-first-question","surface-first-question","第一題的原分數與尾端分配","兩格以共同橫軸列出本輪RNN的五個候選整句log分數，右格加入tail logq","較接近0的分數較高；migrate與contribute依訓練詞頻獲得不同的尾端分配。")
 old=tr["mapped_evaluation"]["results"];new=sf["results"];labels=["unigram","bigram","RNN blank","RNN whole","mixture"];fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharey=True,layout="constrained")
 for ax,key,title in zip(axs,["development_correct","test_correct"],["First 520: development","Last 520: test"]):
  xs=np.arange(len(old));b=ax.bar(xs-.18,[r[key] for r in old],.36,color=BLUE,label="Mapped IDs");ax.bar_label(b,padding=3,fontsize=9);b=ax.bar(xs+.18,[r[key] for r in new],.36,color=ORANGE,label="Surface q");ax.bar_label(b,padding=3,fontsize=9);ax.set_xticks(xs,labels,rotation=25,ha="right");ax.set_ylim(0,520);ax.set_title(title);ax.legend()
 axs[0].set_ylabel("Correct answers out of 520")
 put(fig,"hw3-08-current-scores","sentence-completion-results","當次run的五種評分結果","development與test兩格各比較原ID與tail分配後的五種模型正確數","兩邊縱軸固定0到520；mixture各自用development選權重，再評分test。")
 rows=[x for x in sf["subsets"] if x["model"]=="rnn_whole"];fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained");xs=np.arange(len(rows));a=[x["mapped_correct"]/x["questions"] for x in rows];b=[x["surface_correct"]/x["questions"] for x in rows];bars=ax.bar(xs-.18,a,.36,color=BLUE,label="Mapped IDs");ax.bar_label(bars,labels=[f"{r['mapped_correct']}/{r['questions']}" for r in rows],padding=3);bars=ax.bar(xs+.18,b,.36,color=ORANGE,label="Surface q");ax.bar_label(bars,labels=[f"{r['surface_correct']}/{r['questions']}" for r in rows],padding=3);ax.set_xticks(xs,["All options in base vocabulary","At least one tail option"]);ax.set_ylim(0,1);ax.set_ylabel("RNN whole accuracy");ax.legend();ax.set_title("Current run: question subsets")
 put(fig,"hw3-09-subsets","known-versus-tail-question-subsets","基本詞題組與尾端詞題組","兩組題目各比較本次RNN整句評分在tail修正前後的正確率","長條上列正確題數與題組分母，分組依五個候選是否含尾端詞決定。")
 items += saved_language_figures(out)
 nt.save(Path(out)/"figures/manifest.json",items);return items

def saved_language_figures(out):
 put,items=writer(out);sf=nt.load(nt.HERE/"hw3/surface-evaluation/evaluation.json");ev=nt.load(nt.HERE/"hw3/evaluation/evaluation.json")
 first=sf["worked_first_five"][0];names=[x["option"]+": "+x["word"] for x in first];old=[float(x["rnn_whole"]) for x in first];new=[x["surface_rnn_whole"] for x in first];lims=(min(old+new)*1.23,0)
 fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharex=True,sharey=True,layout="constrained")
 for ax,values,title,color in zip(axs,[old,new],["Saved full RNN: mapped IDs","Saved full RNN: surface q"],[BLUE,ORANGE]):
  bars=ax.barh(names,values,color=color);ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9);ax.set_xlim(*lims);ax.set_title(title);ax.set_xlabel("Whole-sentence log score")
 axs[0].invert_yaxis()
 put(fig,"hw3-10-saved-first-question","surface-first-question","完整模型的第一題分數","保存完整RNN的五個候選整句分數，右格加入470本訓練詞頻的logq","兩格共用橫軸；migrate與contribute的原同分被拆開，這題修改後改選write，原答案為swear。")
 old=ev["results"];new=sf["results"];labels=["unigram","bigram","RNN blank","RNN whole","mixture"];fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharey=True,layout="constrained")
 for ax,key,title in zip(axs,["development_correct","test_correct"],["Saved full run: development","Saved full run: test"]):
  xs=np.arange(len(old));b=ax.bar(xs-.18,[r[key] for r in old],.36,color=BLUE,label="Mapped IDs");ax.bar_label(b,padding=3,fontsize=9);b=ax.bar(xs+.18,[r[key] for r in new],.36,color=ORANGE,label="Surface q");ax.bar_label(b,padding=3,fontsize=9);ax.set_xticks(xs,labels,rotation=25,ha="right");ax.set_ylim(0,520);ax.set_title(title);ax.legend()
 axs[0].set_ylabel("Correct answers out of 520")
 put(fig,"hw3-11-saved-scores","sentence-completion-results","完整模型的五種評分結果","保存完整實訓的development與test各五組正確數，藍橘比較UNK分配前後","兩邊縱軸固定0到520；尾端分配後的mixture在development選到RNN權重0.25，test答對146題。")
 rows=[x for x in sf["subsets"] if x["model"]=="rnn_whole"];fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained");xs=np.arange(len(rows));a=[x["mapped_correct"]/x["questions"] for x in rows];b=[x["surface_correct"]/x["questions"] for x in rows];bars=ax.bar(xs-.18,a,.36,color=BLUE,label="Mapped IDs");ax.bar_label(bars,labels=[f"{r['mapped_correct']}/{r['questions']}" for r in rows],padding=3);bars=ax.bar(xs+.18,b,.36,color=ORANGE,label="Surface q");ax.bar_label(bars,labels=[f"{r['surface_correct']}/{r['questions']}" for r in rows],padding=3);ax.set_xticks(xs,["All options in base vocabulary","At least one tail option"]);ax.set_ylim(0,1);ax.set_ylabel("Saved RNN whole accuracy");ax.legend();ax.set_title("Saved full run: question subsets")
 put(fig,"hw3-12-saved-subsets","known-versus-tail-question-subsets","完整模型的兩個題組","基本詞423題與含尾端詞617題，分別列出完整RNN修正前後正確數","基本詞題組維持98題正確，含尾端選項題組由102增至150。")
 return items
