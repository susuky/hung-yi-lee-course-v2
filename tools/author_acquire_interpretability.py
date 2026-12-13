from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json,sys,concurrent.futures
sys.path.insert(0, str(_CoursePath(__file__).resolve().parent))
import collect_sources as c
import yt_dlp

catalog=json.loads(Path('sources/catalog.json').read_text(encoding='utf-8'))
item=next(x for x in catalog['materials'] if x['id']=='ml2021-xai-v4')
item=c.download_pdf(item)
if item.get('local_path'): item=c.process_pdf(item)
c.write_json(Path('sources/notes/author-interpretability-materials.json'),[item])
print(json.dumps({k:v for k,v in item.items() if k in ['id','status','local_path','text_path','page_count','bytes','reason']},ensure_ascii=False),flush=True)

OUT=Path('sources/video');OUT.mkdir(exist_ok=True)
def acquire(vid):
    opts={'format':'bestvideo[height<=720][ext=mp4]/best[height<=720]','outtmpl':str(OUT/'%(id)s.%(ext)s'),'quiet':True,'noprogress':True,'no_warnings':True,'socket_timeout':30,'retries':1,'extractor_retries':0,'js_runtimes':{'deno':{'path':r'D:\TOBI-Windows-Downloader\tools\deno.exe'}},'ffmpeg_location':r'D:\TOBI-Windows-Downloader\tools'}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info=ydl.extract_info('https://www.youtube.com/watch?v='+vid,download=True)
            result={'video_id':vid,'title':info.get('title'),'duration':info.get('duration'),'video_path':ydl.prepare_filename(info),'creator_languages':list((info.get('subtitles') or {}).keys()),'automatic_languages':list((info.get('automatic_captions') or {}).keys())[:10]}
        found=None
        for field,typ in [('subtitles','creator'),('automatic_captions','automatic')]:
            for lang in ['zh-TW','zh-Hant','zh','zh-Hans','zh-CN','en','en-US','en-US-orig']:
                track=next((x for x in (info.get(field) or {}).get(lang,[]) if x.get('ext')=='vtt'),None)
                if track:
                    found=(track,lang,typ);break
            if found:break
        if found:
            track,lang,typ=found
            raw,_,_=c.fetch(track['url'])
            text=raw.decode('utf-8-sig')
            cues=c.parse_vtt(text)
            if not cues: raise ValueError('subtitle has no cues')
            p=Path('sources/transcripts')/(vid+'.'+lang+'.json')
            vtt=p.with_suffix('.vtt');vtt.write_text(text,encoding='utf-8')
            metadata={'video_id':vid,'url':'https://www.youtube.com/watch?v='+vid,'title':info.get('title'),'language':lang,'source_type':typ,'duration':info.get('duration'),'cue_count':len(cues),'first_caption':cues[0]['start'],'last_caption':cues[-1]['end']}
            c.write_json(p,{**metadata,'cues':cues})
            c.write_json(p.with_name(vid+'.metadata.json'),{**metadata,'status':'downloaded','vtt_path':vtt.as_posix(),'json_path':p.as_posix()})
            result.update(transcript_path=p.as_posix(),vtt_path=vtt.as_posix(),source_type=typ,cue_count=len(cues))
        else: result['subtitle_status']='no_public_subtitle'
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return result
    except Exception as e:
        result={'video_id':vid,'error':type(e).__name__+': '+str(e)}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return result

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(acquire,['WQY85vaQfTI','0ayIPqbdHYQ']))
c.write_json(Path('sources/notes/author-interpretability-acquisition.json'),results)
