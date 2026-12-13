"""Acquire the two official determinant lectures and matching slide decks."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import concurrent.futures,json,sys
sys.path.insert(0, str(_CoursePath(__file__).resolve().parent))
import collect_sources as c
import yt_dlp

VIDEOS=['7fXtSUrKND0','005nG8ZZVDE']
MATERIALS=['la2018-det-v5','la2019-det']
catalog=c.read_json(Path('sources/catalog.json'),{})
pdf=[]
for mid in MATERIALS:
    item=next(x for x in catalog['materials'] if x['id']==mid)
    item=c.download_pdf(item)
    if item.get('status')=='downloaded':item=c.process_pdf(item)
    pdf.append(item)
    print(json.dumps({'material':mid,'status':item.get('status'),'pages':item.get('page_count')},ensure_ascii=False),flush=True)
c.write_json(Path('sources/notes/author-math-det-pdf-acquisition.json'),pdf)

def acquire(vid):
    out=Path('sources/video');out.mkdir(exist_ok=True)
    existing=next((out/(vid+ext) for ext in ['.mp4','.webm','.mkv'] if (out/(vid+ext)).is_file()),None)
    opts={'format':'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best',
          'merge_output_format':'mp4','outtmpl':str(out/'%(id)s.%(ext)s'),
          'quiet':True,'noprogress':True,'no_warnings':True,'socket_timeout':25,
          'retries':2,'extractor_retries':1,
          'js_runtimes':{'deno':{'path':r'D:\TOBI-Windows-Downloader\tools\deno.exe'}},
          'ffmpeg_location':r'D:\TOBI-Windows-Downloader\tools'}
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info=y.extract_info('https://www.youtube.com/watch?v='+vid,download=existing is None)
            media=existing or Path(y.prepare_filename(info))
        result={'video_id':vid,'title':info.get('title'),'duration':info.get('duration'),'video_path':media.as_posix(),'status':'downloaded'}
        tracks=[p for p in Path('sources/transcripts').glob(vid+'.*.json') if not p.name.endswith('.metadata.json')]
        if tracks:result['transcript_path']=tracks[0].as_posix()
        else:
            found=None
            for field,typ in [('subtitles','creator'),('automatic_captions','automatic')]:
                for lang in ['zh-TW','zh-Hant','zh','zh-Hans','zh-CN','en','en-US','en-US-orig']:
                    track=next((x for x in (info.get(field) or {}).get(lang,[]) if x.get('ext')=='vtt'),None)
                    if track:found=(track,lang,typ);break
                if found:break
            if found:
                track,lang,typ=found
                raw,_,_=c.fetch(track['url']);text=raw.decode('utf-8-sig');cues=c.parse_vtt(text)
                if cues:
                    p=Path('sources/transcripts')/(vid+'.'+lang+'.json')
                    p.with_suffix('.vtt').write_text(text,encoding='utf-8')
                    c.write_json(p,{'video_id':vid,'url':'https://www.youtube.com/watch?v='+vid,'title':info.get('title'),'language':lang,'source_type':typ,'duration':info.get('duration'),'cue_count':len(cues),'first_caption':cues[0]['start'],'last_caption':cues[-1]['end'],'cues':cues})
                    result.update(transcript_path=p.as_posix(),source_type=typ,cue_count=len(cues))
            if 'transcript_path' not in result:result['subtitle_status']='no_public_subtitle'
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return result
    except Exception as e:
        r={'video_id':vid,'status':'failed','error':str(e)}
        print(json.dumps(r,ensure_ascii=False),flush=True)
        return r

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    result=list(pool.map(acquire,VIDEOS))
c.write_json(Path('sources/notes/author-math-det-video-acquisition.json'),result)
