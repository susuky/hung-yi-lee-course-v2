"""Acquire the CNN source media while reusing the existing creator captions."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json,subprocess,yt_dlp
vid="OP5HcXJg2Aw"
out=Path("sources/video"); out.mkdir(parents=True,exist_ok=True)
note=Path("sources/notes/author-math-cnn-video-acquisition.json")
subpath=Path("sources/transcripts")/(vid+".zh-TW.json")
sub=json.loads(subpath.read_text(encoding="utf-8"))
record={"video_id":vid,"url":"https://www.youtube.com/watch?v="+vid,"transcript_path":subpath.as_posix(),"vtt_path":subpath.with_suffix(".vtt").as_posix(),"source_type":sub.get("source_type"),"cue_count":sub.get("cue_count"),"first_caption":sub.get("first_caption"),"last_caption":sub.get("last_caption"),"subtitle_status":"reused","pdf_path":"sources/pdf/ml2021-cnn-v4.pdf","pdf_reused":True}
opts={"format":"bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best","merge_output_format":"mp4","outtmpl":str(out/"%(id)s.%(ext)s"),"quiet":True,"noprogress":True,"no_warnings":True,"socket_timeout":25,"retries":2,"extractor_retries":1,"concurrent_fragment_downloads":2,"js_runtimes":{"deno":{"path":r"D:\TOBI-Windows-Downloader\tools\deno.exe"}},"ffmpeg_location":r"D:\TOBI-Windows-Downloader\tools"}
try:
    media=out/(vid+".mp4")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info=ydl.extract_info(record["url"],download=False)
        if not media.is_file():
            ydl.process_info(info)
        if not media.is_file():
            media=Path(ydl.prepare_filename(info))
    probe=json.loads(subprocess.check_output([r"D:\TOBI-Windows-Downloader\tools\ffprobe.exe","-v","error","-show_streams","-show_format","-of","json",str(media)],text=True,encoding="utf-8"))
    stream=next(s for s in probe["streams"] if s["codec_type"]=="video")
    record.update(title=info.get("title"),duration=info.get("duration"),actual_duration=float(probe["format"]["duration"]),video_path=media.as_posix(),width=stream["width"],height=stream["height"],format_id=info.get("format_id"),bytes=media.stat().st_size,status="downloaded")
except Exception as err:
    record.update(status="failed",error=type(err).__name__+": "+str(err))
note.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(record,ensure_ascii=False),flush=True)
raise SystemExit(0 if record["status"]=="downloaded" else 1)
