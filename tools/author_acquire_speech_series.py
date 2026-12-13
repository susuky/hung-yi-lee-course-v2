"""Acquire the two official speech lecture videos, reusing subtitle and PDF files."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,yt_dlp
ROOT=(Path(__file__).resolve().parents[1] / 'course')
VIDEO_IDS=["gkAyqoQkOSk","CbIPjrOj2Tc"]
TOOLS=Path("D:/TOBI-Windows-Downloader/tools")
def acquire(vid):
    out=ROOT/"sources/video";out.mkdir(parents=True,exist_ok=True)
    record={"video_id":vid,"url":"https://www.youtube.com/watch?v="+vid}
    existing=next((out/(vid+ext) for ext in [".mp4",".webm",".mkv"] if (out/(vid+ext)).is_file()),None)
    opts={"format":"bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
          "merge_output_format":"mp4","outtmpl":str(out/"%(id)s.%(ext)s"),
          "quiet":True,"noprogress":True,"no_warnings":True,"socket_timeout":25,"retries":2,
          "extractor_retries":1,"concurrent_fragment_downloads":2,
          "js_runtimes":{"deno":{"path":str(TOOLS/"deno.exe")}},"ffmpeg_location":str(TOOLS)}
    try:
        print(json.dumps({"stage":"start","video_id":vid,"reuse_video":existing is not None}),flush=True)
        if existing is None:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info=ydl.extract_info(record["url"],download=True)
                existing=Path(ydl.prepare_filename(info))
                record.update(title=info.get("title"),reported_duration=info.get("duration"),format_id=info.get("format_id"))
        probe=json.loads(subprocess.check_output([str(TOOLS/"ffprobe.exe"),"-v","error","-show_streams","-show_format","-of","json",str(existing)],text=True,encoding="utf-8"))
        record.update(status="downloaded",video_path=existing.relative_to(ROOT).as_posix(),bytes=existing.stat().st_size,actual_duration=float(probe["format"]["duration"]),
                      streams=[{k:s.get(k) for k in ["codec_type","codec_name","width","height","sample_rate","channels"]} for s in probe["streams"]])
    except Exception as e:
        record.update(status="failed",error=type(e).__name__+": "+str(e))
    note=ROOT/"sources/notes"/f"speech-series-{vid}-acquisition.json"
    note.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"stage":"complete",**record},ensure_ascii=False),flush=True)
    return record
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(acquire,VIDEO_IDS))
    raise SystemExit(0 if all(r["status"]=="downloaded" for r in records) else 1)
