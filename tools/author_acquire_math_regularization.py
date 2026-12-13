"""Acquire the original 86-minute tips lecture; reuse all existing captions/PDF."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json, subprocess, yt_dlp
VID = "xki61j7z-30"
out = Path("sources/video")
out.mkdir(parents=True, exist_ok=True)
note = Path("sources/notes/author-math-regularization-video-acquisition.json")
record = {"video_id": VID, "url": "https://www.youtube.com/watch?v=" + VID,
 "transcript_path": "sources/transcripts/" + VID + ".zh-TW.json",
 "vtt_path": "sources/transcripts/" + VID + ".zh-TW.vtt",
 "metadata_path": "sources/transcripts/" + VID + ".metadata.json",
 "pdf_id": "ml2020-dnn-tip", "pdf_path": "sources/pdf/ml2020-dnn-tip.pdf",
 "text_path": "sources/text/ml2020-dnn-tip.json", "page_count": 52,
 "source_type": "creator", "cue_count": 1807, "downloaded_for": ["regularization-dropout","activation-functions"]}
opts = {
 "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
 "merge_output_format": "mp4", "outtmpl": str(out / "%(id)s.%(ext)s"),
 "quiet": True, "noprogress": True, "no_warnings": True,
 "socket_timeout": 25, "retries": 2, "extractor_retries": 1,
 "concurrent_fragment_downloads": 2,
 "js_runtimes": {"deno": {"path": r"D:\TOBI-Windows-Downloader\tools\deno.exe"}},
 "ffmpeg_location": r"D:\TOBI-Windows-Downloader\tools"
}
try:
 media = next((out / (VID + e) for e in [".mp4",".webm",".mkv"] if (out / (VID + e)).is_file()), None)
 if media is None:
  with yt_dlp.YoutubeDL(opts) as ydl:
   info = ydl.extract_info(record["url"], download=True)
   record.update(title=info.get("title"), duration=info.get("duration"),
                 width=info.get("width"), height=info.get("height"),
                 format_id=info.get("format_id"), upload_date=info.get("upload_date"),
                 channel=info.get("channel"))
   media = Path(ydl.prepare_filename(info))
  record["media_status"] = "downloaded"
 else:
  record["media_status"] = "reused"
 probe = json.loads(subprocess.check_output([r"D:\TOBI-Windows-Downloader\tools\ffprobe.exe","-v","error","-show_streams","-show_format","-of","json",str(media)], text=True, encoding="utf-8"))
 record.update(video_path=media.as_posix(), bytes=media.stat().st_size,
               actual_duration=float(probe["format"]["duration"]),
               streams=[{k:s.get(k) for k in ["codec_type","codec_name","width","height","duration","sample_rate"]} for s in probe["streams"]],
               status="acquired")
except Exception as e:
 record.update(status="failed", error=repr(e))
note.parent.mkdir(parents=True, exist_ok=True)
note.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(record, ensure_ascii=False), flush=True)
raise SystemExit(0 if record["status"] == "acquired" else 1)
