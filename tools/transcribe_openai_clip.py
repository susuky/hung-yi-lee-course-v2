"""Transcribe one selected lecture clip with the OpenAI Audio API."""
from pathlib import Path
import argparse, json, subprocess, time
from dotenv import dotenv_values
from openai import OpenAI, APIStatusError
ROOT = (Path(__file__).resolve().parents[1] / 'course')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video_id')
    p.add_argument('--start',type=float,required=True)
    p.add_argument('--end',type=float,required=True)
    p.add_argument('--env-file',type=Path,required=True)
    p.add_argument('--model',default='gpt-transcribe')
    p.add_argument('--audio-filter',default='')
    a=p.parse_args()
    audio_source=next((x for x in (ROOT/'sources/audio').glob(a.video_id+'.*') if x.suffix in {'.m4a','.mp3','.wav','.ogg','.opus','.webm'}),None)
    video=audio_source or next(x for x in (ROOT/'sources/video').glob(a.video_id+'.*') if x.suffix in {'.mp4','.webm','.mkv'})
    stem=f'{a.video_id}.openai-{int(a.start):06d}-{int(a.end):06d}'
    clip=ROOT.parent / '.qa'/f'{stem}.m4a'
    subprocess.run(['D:/TOBI-Windows-Downloader/tools/ffmpeg.exe','-hide_banner','-loglevel','error','-ss',str(a.start),'-i',str(video),'-t',str(a.end-a.start),'-vn',*(['-af',a.audio_filter] if a.audio_filter else []),'-ac','1','-ar','16000','-c:a','aac','-b:a','64k','-y',str(clip)],check=True)
    key=dotenv_values(a.env_file).get('OPENAI_API_KEY')
    client=OpenAI(api_key=key,base_url='https://api.openai.com/v1',timeout=180,max_retries=0)
    started=time.perf_counter()
    with clip.open('rb') as audio:
        try:
            result=client.audio.transcriptions.create(model=a.model,file=audio,response_format='json',prompt='臺灣大學機器學習課堂，主要使用繁體中文，夾雜英文機器學習術語。')
        except APIStatusError as exc:
            body=exc.body if isinstance(exc.body,dict) else {}
            error=body.get('error',body)
            print(json.dumps({'status':'api_error','http_status':exc.status_code,'code':error.get('code'),'type':error.get('type')},ensure_ascii=False),flush=True)
            raise SystemExit(1)
    record={'video_id':a.video_id,'source_type':'openai_audio_transcription','model':a.model,'audio_filter':a.audio_filter,'source_file':video.relative_to(ROOT).as_posix(),'start':a.start,'end':a.end,'timing':'exact source clip bounds; no per-word timestamps','elapsed_seconds':round(time.perf_counter()-started,3),'response':result.model_dump()}
    out=ROOT/'sources/transcripts'/f'{stem}.json'
    out.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':out.relative_to(ROOT).as_posix(),'seconds':a.end-a.start,'elapsed_seconds':record['elapsed_seconds'],'text':result.text},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
