"""重跑第2講的中文字型問題：固定30項詞語，只換字型。"""
from pathlib import Path
import argparse,json
from PIL import Image,ImageDraw,ImageFont
from fontTools.ttLib import TTFont
from matplotlib import font_manager
from wordcloud import WordCloud
WORDS=['生成文本','語言翻譯','解答問題','數據分析','程式碼輔助','學習輔導','健康建議','旅行建議','職業建議','財經資訊','科技趨勢','烹飪食譜','運動建議','心理諮詢','書籍推薦','電影推薦','音樂建議','時尚建議','家居裝修','寵物照護','植物護理','事件規劃','遊戲建議','學習資源','歷史查詢','法律建議','科學解釋','天氣預報','語言學習','圖像生成']
def glyphs(font):
 f=TTFont(str(font),fontNumber=0);cmap=f.getBestCmap();chars=sorted(set(''.join(WORDS)));missing=[c for c in chars if ord(c) not in cmap];f.close()
 return {'unique_characters':len(chars),'supported':len(chars)-len(missing),'missing':missing}
def run(font='C:/Windows/Fonts/msjh.ttc',output='experiments/results/genai-generalist-2024',images='assets/experiments/genai-generalist-2024'):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);img=Path(images);img.mkdir(parents=True,exist_ok=True)
 latin=font_manager.findfont('DejaVu Sans');font=str(Path(font));weights={w:1 for w in WORDS};rows=[]
 for name,path in [('latin-font',latin),('chinese-font',font)]:
  cloud=WordCloud(font_path=path,width=1200,height=600,background_color='white',random_state=7,max_words=30,collocations=False).generate_from_frequencies(weights)
  dest=img/(name+'.png');cloud.to_file(str(dest));rows.append({'name':name,'font_path':path,'image':dest.as_posix(),'input_words':len(weights),'drawn_words':len(cloud.layout_),'glyphs':glyphs(path)})
 # 每行固定一個單位，方便同時檢查單位數與字元數。
 unit='哈哈哈';lines=[unit for _ in range(100)];text='\n'.join(lines);(out/'laugh-100.txt').write_text(text,encoding='utf-8')
 counts={'unit':unit,'units':len(lines),'han_characters':len(text.replace('\n','')),'newlines':text.count('\n'),'all_lines_match':all(x==unit for x in lines)}
 result={'source':'glBhOQ1_RkE 6:27 畫面中的30項詞語；本實驗以相同詞表固定所有權重為1，僅改字型。','seed':7,'weights':weights,'fonts':rows,'counting_example':counts}
 (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--font',default='C:/Windows/Fonts/msjh.ttc');a=p.parse_args();print(json.dumps(run(a.font),ensure_ascii=False,indent=2))
