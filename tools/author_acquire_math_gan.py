"""Acquire 2021 GAN basic and theory/WGAN lectures with public captions; reuse existing media."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, sys, subprocess, yt_dlp
sys.path.insert(0, str(_CoursePath(__file__).resolve().parent))
import collect_sources as c

VIDEO_IDS = ["4OWp0wDu6Xw", "jNY1WBb8l4U"]
OUT = Path("sources/video")
TRANSCRIPTS = Path("sources/transcripts")
OUT.mkdir(parents=True, exist_ok=True)
TRANSCRIPTS.mkdir(parents=True, exist_ok=True)

def acquire(vid):
    url = "https://www.youtube.com/watch?v=" + vid
    record = {"video_id": vid, "url": url}
    opts = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "merge_output_format": "mp4", "outtmpl": str(OUT / "%(id)s.%(ext)s"),
        "quiet": True, "noprogress": True, "no_warnings": True,
        "socket_timeout": 25, "retries": 2, "extractor_retries": 1,
        "concurrent_fragment_downloads": 2,
        "js_runtimes": {"deno": {"path": r"D:\TOBI-Windows-Downloader\tools\deno.exe"}},
        "ffmpeg_location": r"D:\TOBI-Windows-Downloader\tools",
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            metadata = {k: info.get(k) for k in ("id", "title", "duration", "subtitles", "automatic_captions", "chapters")}
            metadata_path = TRANSCRIPTS / (vid + ".metadata.json")
            if not metadata_path.is_file():
                c.write_json(metadata_path, metadata)
            record.update(title=info.get("title"), duration=info.get("duration"))
            existing = [p for p in TRANSCRIPTS.glob(vid + ".*.json")
                        if not p.name.endswith(".metadata.json") and any(p.name.endswith("." + lang + ".json") for lang in ["zh-TW", "zh-Hant", "zh", "zh-CN", "en-US", "en"])]
            if existing:
                sub = json.loads(existing[0].read_text(encoding="utf-8"))
                record.update(transcript_path=existing[0].as_posix(), vtt_path=existing[0].with_suffix(".vtt").as_posix(), language=sub.get("language"), source_type=sub.get("source_type"),
                              cue_count=sub.get("cue_count"), first_caption=sub.get("first_caption"),
                              last_caption=sub.get("last_caption"), subtitle_status="reused")
            else:
                found = None
                for field, kind in [("subtitles", "creator"), ("automatic_captions", "automatic")]:
                    for language in ["zh-TW", "zh-Hant", "zh", "zh-CN", "zh-Hans", "en-US", "en"]:
                        tracks = (info.get(field) or {}).get(language, [])
                        track = next((t for t in tracks if t.get("ext") == "vtt"), None)
                        if not track:
                            continue
                        try:
                            raw, _, _ = c.fetch(track["url"])
                            text = raw.decode("utf-8-sig")
                            cues = c.parse_vtt(text)
                            if not cues:
                                raise ValueError("empty parsed subtitles")
                            found = (language, kind, text, cues)
                            break
                        except Exception as err:
                            record.setdefault("subtitle_attempts", []).append(
                                {"language": language, "kind": kind, "error": str(err)})
                    if found:
                        break
                if found:
                    language, kind, text, cues = found
                    json_path = TRANSCRIPTS / f"{vid}.{language}.json"
                    vtt_path = json_path.with_suffix(".vtt")
                    vtt_path.write_text(text, encoding="utf-8")
                    sub = dict(video_id=vid, url=url, title=info.get("title"),
                               language=language, source_type=kind, duration=info.get("duration"),
                               cue_count=len(cues), first_caption=cues[0]["start"],
                               last_caption=cues[-1]["end"], cues=cues)
                    c.write_json(json_path, sub)
                    record.update(transcript_path=json_path.as_posix(), vtt_path=vtt_path.as_posix(),
                                  language=language, source_type=kind, cue_count=len(cues),
                                  first_caption=cues[0]["start"], last_caption=cues[-1]["end"],
                                  subtitle_status="downloaded")
                else:
                    record["subtitle_status"] = "no_public_subtitle"
            print(json.dumps({"stage": "transcript", **record}, ensure_ascii=False), flush=True)
            media = next((OUT / (vid + ext) for ext in [".mp4", ".webm", ".mkv"]
                          if (OUT / (vid + ext)).is_file()), None)
            if media is None:
                ydl.process_info(info)
                media = Path(ydl.prepare_filename(info))
            probe = json.loads(subprocess.check_output([r"D:\\TOBI-Windows-Downloader\\tools\\ffprobe.exe","-v","error","-show_streams","-show_format","-of","json",str(media)], text=True, encoding="utf-8"))
            record.update(actual_duration=float(probe["format"]["duration"]), streams=[{k:s.get(k) for k in ["codec_type","codec_name","width","height","duration","sample_rate"]} for s in probe["streams"]])
            record.update(video_path=media.as_posix(), metadata_path=(TRANSCRIPTS / (vid+".metadata.json")).as_posix(), width=info.get("width"), height=info.get("height"),
                          format_id=info.get("format_id"), bytes=media.stat().st_size, status="downloaded",
                          pdf_path="sources/pdf/ml2021-gan-v10.pdf", text_path="sources/text/ml2021-gan-v10.json", pdf_reused=True, page_count=95)
    except Exception as err:
        record.update(status="failed", error=type(err).__name__ + ": " + str(err))
    c.write_json(Path("sources/notes") / f"author-math-gan-{vid}-acquisition.json", record)
    print(json.dumps({"stage": "media", **record}, ensure_ascii=False), flush=True)
    return record

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(acquire, VIDEO_IDS))
    c.write_json(Path("sources/notes/author-math-gan-video-acquisition.json"), records)
    raise SystemExit(0 if all(r.get("status") == "downloaded" for r in records) else 1)
