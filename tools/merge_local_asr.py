"""Keep public-caption availability and locally transcribed audio separate."""
from datetime import datetime, timezone
import json
from pathlib import Path


def _read(path, fallback):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else fallback


def merge_public_caption_checks(root):
    root = Path(root)
    folder = root / "sources/transcripts"
    index_path = folder / "index.json"
    index = _read(index_path, {"videos": [], "requested": 0})
    by_id = {r["video_id"]: r for r in index.get("videos", [])}
    manifests = sorted(folder.glob("*acquisition*.json")) + sorted((root / "sources/notes").glob("*transcripts.json"))
    changed = False
    for path in manifests:
        raw = _read(path, [])
        records = raw if isinstance(raw, list) else raw.get("videos", [])
        for record in records:
            if record.get("status") not in ("no_public_subtitle", "failed") or not record.get("video_id"):
                continue
            previous = by_id.get(record["video_id"], {})
            if previous.get("status") == "downloaded":
                continue
            if record["status"] == "failed" and previous:
                continue
            merged = {**previous, **record}
            if merged != previous:
                by_id[record["video_id"]] = merged
                changed = True
    if changed:
        index["videos"] = list(by_id.values())
        index["requested"] = len(by_id)
        index["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index


def merge_material_metadata(root, catalog):
    root = Path(root)
    by_id = {material["id"]: material for material in catalog["materials"]}
    fields = ("status", "local_path", "text_path", "page_count", "slides", "bytes")
    merged_ids = set()
    for path in sorted((root / "sources/notes").glob("*materials.json")):
        raw = _read(path, [])
        records = raw if isinstance(raw, list) else raw.get("materials", [])
        for record in records:
            target = by_id.get(record.get("id"))
            if target is None:
                continue
            if record.get("local_path") and not (root / record["local_path"]).is_file():
                continue
            target.update({key: record[key] for key in fields if key in record})
            merged_ids.add(target["id"])
    return sorted(merged_ids)


def merge_cached_caption_files(root):
    root = Path(root)
    folder = root / "sources/transcripts"
    index_path = folder / "index.json"
    index = _read(index_path, {"videos": [], "requested": 0})
    by_id = {r["video_id"]: r for r in index.get("videos", [])}
    changed = False
    for path in sorted(folder.glob("*.json")):
        raw = _read(path, {})
        if not isinstance(raw, dict) or raw.get("source_type") not in ("creator", "automatic") or not raw.get("cues"):
            continue
        if raw.get("complete") is False:
            continue
        video_id = raw["video_id"]
        previous = by_id.get(video_id, {})
        relative_path = path.relative_to(root).as_posix()
        if previous.get("status") == "downloaded" and previous.get("json_path") != relative_path:
            if previous.get("source_type") == "creator" or raw["source_type"] != "creator":
                continue
        record = {**previous, **{k: raw[k] for k in (
            "video_id", "url", "title", "language", "source_type", "duration", "cue_count", "first_caption", "last_caption",
        ) if k in raw}}
        record.update({"status": "downloaded", "json_path": relative_path, "cue_count": len(raw["cues"]),
                       "first_caption": raw["cues"][0]["start"], "last_caption": raw["cues"][-1]["end"]})
        vtt = path.with_suffix(".vtt")
        if vtt.exists():
            record["vtt_path"] = vtt.relative_to(root).as_posix()
        record.pop("reason", None)
        if record != previous:
            by_id[video_id] = record
            changed = True
    if changed:
        index["videos"] = list(by_id.values())
        index["requested"] = len(by_id)
        index["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index


def merge_transcript_index(root):
    merge_public_caption_checks(root)
    merge_cached_caption_files(root)
    return merge_local_asr(root)


def merge_local_asr(root):
    root = Path(root)
    folder = root / "sources/transcripts"
    index_path = folder / "index.json"
    index = _read(index_path, {"videos": [], "requested": 0})
    by_id = {r["video_id"]: r for r in index.get("videos", [])}
    changed = False
    for path in sorted(folder.glob("*.asr.json")):
        raw = _read(path, {})
        if raw.get("source_type") != "local_asr" or not raw.get("complete") or not raw.get("cues"):
            continue
        video_id = raw["video_id"]
        public = by_id.get(video_id)
        if public is None:
            metadata = _read(folder / (video_id + ".metadata.json"), {})
            checked = "subtitles" in metadata and "automatic_captions" in metadata
            public_status = (
                "no_public_subtitle" if checked and not metadata["subtitles"] and not metadata["automatic_captions"]
                else "not_acquired" if checked else "not_checked"
            )
            public = {"video_id": video_id, "url": raw["url"], "status": public_status}
            by_id[video_id] = public
        record = {k: raw[k] for k in (
            "video_id", "url", "source_type", "method", "model", "compute_type", "device",
            "language", "language_probability", "duration", "duration_after_vad", "source_media",
            "complete", "reviewed", "review_path", "reviewed_at", "cue_count", "first_caption", "last_caption", "completed_at",
        ) if k in raw}
        record.update({"status": "transcribed", "source_type": "local_asr", "json_path": path.relative_to(root).as_posix()})
        if public.get("local_asr") != record:
            public["local_asr"] = record
            changed = True
    if changed:
        index["videos"] = list(by_id.values())
        index["requested"] = len(by_id)
        index["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index


def transcript_records(record):
    result = []
    if record.get("status") == "downloaded":
        result.append({k: v for k, v in record.items() if k != "local_asr"})
    asr = record.get("local_asr")
    if asr and asr.get("complete"):
        result.append(dict(asr))
    return result


def transcript_stats(index):
    records = index.get("videos", [])
    return {
        "requested": index.get("requested", len(records)),
        "downloaded": sum(r.get("status") == "downloaded" for r in records),
        "no_public_subtitle": sum(r.get("status") == "no_public_subtitle" for r in records),
        "local_asr_completed": sum(bool(r.get("local_asr", {}).get("complete")) for r in records),
        "local_asr_reviewed": sum(bool(r.get("local_asr", {}).get("complete") and r.get("local_asr", {}).get("reviewed")) for r in records),
        "available": sum(bool(transcript_records(r)) for r in records),
    }


if __name__ == "__main__":
    project = (Path(__file__).resolve().parents[1] / 'course')
    print(json.dumps(transcript_stats(merge_transcript_index(project)), ensure_ascii=False))
