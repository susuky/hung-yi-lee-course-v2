from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json,sys,concurrent.futures
sys.path.insert(0, str(_CoursePath(__file__).resolve().parent))
import collect_sources as c
import yt_dlp

ROOT=Path('.')
VIDEOS=['5qsOtqBcjSw','ZisK7SKbqyY','Z8xlOeT2mGo','xjqJgfAiCsg','_9sfpGa3eQA','iwh5o_M4BNU']
MATERIALS=['la2021-eigen','la2021-diagonalization','la2021-svd','ml2020-pca-v3']
catalog=c.read_json(Path('sources/catalog.json'),{})
pdf=[]
for mid in MATERIALS:
    item=next(x for x in catalog['materials'] if x['id']==mid)
    item=c.download_pdf(item)
    if item.get('status')=='downloaded':item=c.process_pdf(item)
    pdf.append(item)
    print(json.dumps({'material':mid,'status':item.get('status'),'pages':item.get('page_count'),'reason':item.get('reason')},ensure_ascii=False),flush=True)
c.write_json(Path('sources/notes/author-math-pdf-acquisition.json'),pdf)

def acquire(vid):
    out=Path('sources/video');out.mkdir(exist_ok=True)
    opts={'format':'best[height<=720][ext=mp4]/best[height<=720]/best','outtmpl':str(out/'%(id)s.%(ext)s'),'quiet':True,'noprogress':True,'no_warnings':True,'socket_timeout':30,'retries':1,'extractor_retries':0,'js_runtimes':{'deno':{'path':r'D:\TOBI-Windows-Downloader\tools\deno.exe'}},'ffmpeg_location':r'D:\TOBI-Windows-Downloader\tools'}
    try:
        existing_media=next((p for p in out.glob(vid+'.*') if p.suffix in {'.mp4','.mkv','.webm'}),None)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info=ydl.extract_info('https://www.youtube.com/watch?v='+vid,download=existing_media is None)
            media=str(existing_media) if existing_media else ydl.prepare_filename(info)
        result={'video_id':vid,'title':info.get('title'),'duration':info.get('duration'),'video_path':media}
        existing=[p for p in Path('sources/transcripts').glob(vid+'.*.json') if not p.name.endswith('.metadata.json')]
        if existing:result['transcript_path']=existing[0].as_posix()
        else:
            found=None
            for field,typ in [('subtitles','creator'),('automatic_captions','automatic')]:
                for lang in ['zh-TW','zh-Hant','zh','zh-Hans','zh-CN','en','en-US','en-US-orig']:
                    track=next((x for x in (info.get(field) or {}).get(lang,[]) if x.get('ext')=='vtt'),None)
                    if track:found=(track,lang,typ);break
                if found:break
            if found:
                track,lang,typ=found
                raw,_,_=c.fetch(track['url'])
                text=raw.decode('utf-8-sig');cues=c.parse_vtt(text)
                if cues:
                    p=Path('sources/transcripts')/(vid+'.'+lang+'.json')
                    vtt=p.with_suffix('.vtt');vtt.write_text(text,encoding='utf-8')
                    c.write_json(p,{'video_id':vid,'url':'https://www.youtube.com/watch?v='+vid,'title':info.get('title'),'language':lang,'source_type':typ,'duration':info.get('duration'),'cue_count':len(cues),'first_caption':cues[0]['start'],'last_caption':cues[-1]['end'],'cues':cues})
                    result.update(transcript_path=p.as_posix(),vtt_path=vtt.as_posix(),source_type=typ,cue_count=len(cues))
                else:result['subtitle_status']='empty_public_subtitle'
            else:result['subtitle_status']='no_public_subtitle'
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return result
    except Exception as e:
        result={'video_id':vid,'error':type(e).__name__+': '+str(e)}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(acquire,VIDEOS))
c.write_json(Path('sources/notes/author-math-video-acquisition.json'),results)
