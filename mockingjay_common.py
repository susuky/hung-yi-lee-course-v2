from pathlib import Path
from html import escape
import json
ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
LID='mockingjay-2020'
VID='JlOSyRNFjOw'
SID='mockingjay-icassp2020'
READER=f'assets/readers/{P}-mockingjay-sources.html'
def save(rel,x):
 p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def p(s):return '<p>'+s+'</p>'
def math(s):return '<div class="math">\\['+escape(s)+'\\]</div>'
def fmt(x):return format(float(x),'.10g') if isinstance(x,(int,float)) else str(x)
def table(head,rows):return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+escape('、'.join(str(x) for x in head),quote=True)+'"><table><thead><tr>'+''.join('<th scope="col">'+escape(str(x))+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">' if i==0 else '<td>')+escape(fmt(x))+('</th>' if i==0 else '</td>') for i,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def matrix(x,label='列',columns=None):
 if not x:return ''
 if not isinstance(x[0],list):x=[x]
 return table([label]+(columns or [str(i) for i in range(len(x[0]))]),[[i]+v for i,v in enumerate(x)])
def fig(path,caption,alt=None):return '<figure><img src="'+escape(path,quote=True)+'" alt="'+escape(alt or caption.split('。')[0].split('；')[0],quote=True)+'" loading="lazy"><figcaption>'+caption+'</figcaption></figure>'
FRAME_ALTS={60:'文字 BERT 與連續聲學表示的對照',180:'CPC、APC 與 Mockingjay 的時間軸',220:'清零 C、F、G、I 後的雙向編碼流程',240:'四個被選位置的聲學重建目標',260:'完整上下文與受破壞輸入的對照',320:'同句共用清零、替換或保持原樣的分支',340:'Mel 與一階差分的 160 維頻譜',360:'真實、重建、表示與遮罩四張頻譜圖',420:'九個聲學格堆疊成三個時間位置',440:'連續遮罩與三格堆疊的關係',460:'Mockingjay encoder 層數、維度與訓練設定',520:'凍結 encoder 後訓練下游分類器',560:'三個 encoder 層的加權表示',600:'encoder 和下游分類器一起微調',640:'72 類音素分類資料與任務設定',660:'63 類說話者與 MOSEI 情感分類設定',700:'三種方法的下游正確率表',720:'六種方法的完整三任務表',760:'六個標註預算的 Mel 基準曲線',780:'Base 與 Mel 的六點對照',790:'加入 Large 後的低資源曲線',800:'Large 與跨層加權的六點對照',820:'0.36h 的 Large-WS 與 360h 的 Mel 比較',840:'FT2 六點與 FT500 的完整標註量單點',860:'0.36h 微調與 360h Mel 的比較',874:'包含 APC 的全部六條低資源曲線'}
def frame(t,caption,exact=False):return fig(f'assets/frames/{VID}/frame-'+('exact-' if exact else '')+f'{t:06d}.webp',caption,FRAME_ALTS.get(t,'Mockingjay 原片教學頁'))
def paper(pg,caption):return fig(f'assets/papers/conference_asr_separation/{SID}/page-{pg:03d}.webp',caption,{2:'原論文的遮罩、堆疊與雙向 encoder 流程',3:'原論文 Base／Large 設定與訓練方法',4:'原論文兩個下游任務表與低資源曲線'}.get(pg,f'原論文第 {pg} 頁'))
def section(sid,title,html,pages=(),seconds=None,groups=(),code=()):
 refs=[{'source':SID,'page':pg} for pg in pages]
 links=[f'<a href="{READER}#{SID}-page-{pg}">論文第 {pg} 頁</a>' for pg in pages]
 if seconds is not None:
  refs.append({'source':'video-'+VID,'seconds':seconds});links.append(f'<a href="https://www.youtube.com/watch?v={VID}&amp;t={seconds}s">原片 {seconds//60}:{seconds%60:02d}</a>')
 for fn in code:
  refs.append({'source':'mockingjay-original-code','file':fn});links.append(f'<a href="sources/code/mockingjay-original/{escape(fn,quote=True)}">{escape(fn)}</a>')
 if links:html+='<p class="source-note">'+'；'.join(links)+'</p>'
 return {'id':sid,'title':title,'html':html,'source_refs':refs,'example_groups':list(groups)}
