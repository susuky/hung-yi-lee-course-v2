"""Acquire the positional-embedding source video; reuse existing subtitles/PDF."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json,sys
import yt_dlp

VID="Ll-wk8x3G_g"
OUT=Path("sources/video")
OUT.mkdir(parents=True,exist_ok=True)
record_path=Path("sources/notes/author-math-position-video-acquisition.json")
existing=next((OUT/(VID+ext) for ext in [".mp4",".webm",".mkv"] if (OUT/(VID+ext)).is_file()),None)
options={
    "format":"bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
    "merge_output_format":"mp4","outtmpl":str(OUT/"%(id)s.%(ext)s"),
    "quiet":True,"noprogress":True,"no_warnings":True,
    "socket_timeout":25,"retries":2,"extractor_retries":1,
    "concurrent_fragment_downloads":2,
    "js_runtimes":{"deno":{"path":r"D:\TOBI-Windows-Downloader\tools\deno.exe"}},
    "ffmpeg_location":r"D:\TOBI-Windows-Downloader\tools"
}
try:
    with yt_dlp.YoutubeDL(options) as y:
        info=y.extract_info("https://www.youtube.com/watch?v="+VID,download=existing is None)
        media=existing or Path(y.prepare_filename(info))
    result={
        "video_id":VID,"url":"https://www.youtube.com/watch?v="+VID,
        "title":info.get("title"),"duration":info.get("duration"),
        "video_path":media.as_posix(),"width":info.get("width"),
        "height":info.get("height"),"format_id":info.get("format_id"),
        "bytes":media.stat().st_size,"status":"downloaded",
        "transcript_path":"sources/transcripts/"+VID+".zh-TW.json",
        "source_type":"creator","pdf_path":"sources/pdf/ml2026-pos.pdf",
        "subtitle_reused":True,"pdf_reused":True
    }
except Exception as exc:
    result={"video_id":VID,"status":"failed","error":str(exc)}
record_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,ensure_ascii=False),flush=True)
if result["status"]!="downloaded":sys.exit(1)
