from pathlib import Path
import json,subprocess,yt_dlp
ROOT=Path(__file__).resolve().parents[2]
TOOLS=Path('D:/TOBI-Windows-Downloader/tools')
dest=ROOT/'sources/video'
opts={'format':'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best',
 'merge_output_format':'mp4','outtmpl':str(dest/'llm-training-live2025-%(id)s.%(ext)s'),'quiet':True,'noprogress':True,
 'socket_timeout':25,'retries':2,'extractor_retries':1,'concurrent_fragment_downloads':2,
 'js_runtimes':{'deno':{'path':str(TOOLS/'deno.exe')}},'ffmpeg_location':str(TOOLS)}
for vid in ['LJbmRPArBOg']:
 path=dest/('llm-training-live2025-'+vid+'.mp4')
 info={}
 if not path.exists():
  with yt_dlp.YoutubeDL(opts) as ydl:
   info=ydl.extract_info('https://www.youtube.com/watch?v='+vid,download=True)
   path=Path(ydl.prepare_filename(info))
 probe=json.loads(subprocess.check_output([str(TOOLS/'ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(path)],text=True,encoding='utf-8'))
 data={'video_id':vid,'url':'https://www.youtube.com/watch?v='+vid,'title':info.get('title'),'channel':info.get('channel'),'subtitles':list((info.get('subtitles') or {}).keys()),'automatic_captions':list((info.get('automatic_captions') or {}).keys()),'duration_seconds':float(probe['format']['duration']),'path':str(path.relative_to(ROOT)).replace('\\','/'),'bytes':path.stat().st_size,'streams':[{k:s.get(k) for k in ['codec_type','codec_name','width','height','sample_rate','channels']} for s in probe['streams']]}
 (ROOT/('sources/notes/llm-training-live2025-'+vid+'-acquisition-20261112.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(data,ensure_ascii=False),flush=True)
