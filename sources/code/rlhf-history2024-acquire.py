from pathlib import Path
import json, subprocess, sys, yt_dlp
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import collect_sources as c
TOOLS=Path('D:/TOBI-Windows-Downloader/tools')
VID='v12IKvF6Cj8'
URL='https://www.youtube.com/watch?v='+VID
DEST=ROOT/'sources/video'
TRANSCRIPTS=ROOT/'sources/transcripts'
opts={'format':'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best',
 'merge_output_format':'mp4','outtmpl':str(DEST/'rlhf-history2024-%(id)s.%(ext)s'),'quiet':True,'noprogress':True,
 'socket_timeout':25,'retries':2,'extractor_retries':1,'concurrent_fragment_downloads':2,
 'js_runtimes':{'deno':{'path':str(TOOLS/'deno.exe')}},'ffmpeg_location':str(TOOLS)}
record={'video_id':VID,'url':URL}
with yt_dlp.YoutubeDL(opts) as ydl:
 info=ydl.extract_info(URL,download=False)
 c.write_json(TRANSCRIPTS/(VID+'.metadata.json'),{k:info.get(k) for k in ['id','title','duration','subtitles','automatic_captions','chapters']})
 record.update(title=info.get('title'),channel=info.get('channel'),duration_seconds=info.get('duration'))
 found=None
 for field,kind in [('subtitles','creator'),('automatic_captions','automatic')]:
  for lang in ['zh-TW','zh-Hant','zh','zh-Hans','en-US','en']:
   track=next((x for x in (info.get(field) or {}).get(lang,[]) if x.get('ext')=='vtt'),None)
   if track is None:continue
   try:
    raw,_,_=c.fetch(track['url'])
    value=raw.decode('utf-8-sig')
    cues=c.parse_vtt(value)
    if not cues:raise ValueError('empty captions')
    found=(lang,kind,value,cues)
    break
   except Exception as exc:
    record.setdefault('caption_attempts',[]).append({'language':lang,'kind':kind,'error_type':type(exc).__name__})
  if found:break
 if found:
  lang,kind,value,cues=found
  subpath=TRANSCRIPTS/f'{VID}.{lang}.json'
  subpath.with_suffix('.vtt').write_text(value,encoding='utf-8')
  c.write_json(subpath,dict(video_id=VID,url=URL,title=info.get('title'),language=lang,source_type=kind,duration=info.get('duration'),cue_count=len(cues),first_caption=cues[0]['start'],last_caption=cues[-1]['end'],cues=cues))
  record.update(transcript_path=subpath.relative_to(ROOT).as_posix(),source_type=kind,cue_count=len(cues),first_caption=cues[0]['start'],last_caption=cues[-1]['end'])
 else:record['subtitle_status']='no_public_subtitle'
 c.write_json(ROOT/'sources/notes/rlhf-history2024-v12IKvF6Cj8-acquisition-20261112.json',record)
 print(json.dumps({'stage':'captions',**record},ensure_ascii=False),flush=True)
 path=DEST/('rlhf-history2024-'+VID+'.mp4')
 if not path.exists():
  ydl.process_info(info)
  path=Path(ydl.prepare_filename(info))
 probe=json.loads(subprocess.check_output([str(TOOLS/'ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(path)],text=True,encoding='utf-8'))
 record.update(actual_duration=float(probe['format']['duration']),path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,streams=[{k:s.get(k) for k in ['codec_type','codec_name','width','height','sample_rate','channels']} for s in probe['streams']],status='downloaded')
 c.write_json(ROOT/'sources/notes/rlhf-history2024-v12IKvF6Cj8-acquisition-20261112.json',record)
 print(json.dumps({'stage':'media',**record},ensure_ascii=False),flush=True)
