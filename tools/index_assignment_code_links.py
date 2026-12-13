"""Index assignment/TA program and data links from course rows and ready PDFs."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlsplit

import fitz


ROOT = (Path(__file__).resolve().parents[1] / 'course')


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def link_kind(url):
    parsed = urlsplit(url)
    host, path = parsed.netloc.lower(), parsed.path.lower()
    if "colab.research.google.com" in host:
        return "notebook"
    if host in ("github.com", "raw.githubusercontent.com", "gist.github.com"):
        return "code-repository"
    if "kaggle.com" in host:
        return "dataset" if "/datasets/" in path else "competition"
    if "huggingface.co" in host:
        return "dataset" if path.startswith("/datasets/") else "model-or-tool"
    if host in ("drive.google.com", "drive.usercontent.google.com"):
        return "shared-file"
    if "docs.google.com" in host:
        return "shared-document"
    if host in ("bit.ly", "reurl.cc", "tinyurl.com", "shorturl.at", "goo.gl"):
        return "short-link"
    if host == "ml.ee.ntu.edu.tw" or host.endswith("cool.ntu.edu.tw"):
        return "course-platform"
    return None


def build(root=ROOT):
    catalog = read(root / "sources/catalog.json")
    outline = read(root / "sources/course-outline.json")
    chosen = [item for item in outline["items"] if set(item.get("categories", [item["kind"]])) & {"assignment", "tutorial", "supplement"}]
    material_items = defaultdict(list)
    records = []
    for item in chosen:
        for material_id in item.get("material_ids", []):
            material_items[material_id].append(item)
        for position, link in enumerate(item.get("links", []), 1):
            kind = link_kind(link["url"])
            if not kind:
                continue
            records.append({"id": f"{item['id']}-link{position:03}", "source": "course-outline", "kind": kind,
                            "url": link["url"], "label": link.get("title", ""), "context": item["title"],
                            "course_ids": [item["course_id"]], "outline_item_ids": [item["id"]], "source_url": item["source_url"]})
    scanned = []
    for material in catalog["materials"]:
        mid = material["id"]
        path = root / material.get("local_path", "")
        if mid not in material_items or material.get("kind") != "pdf" or not path.is_file():
            continue
        scanned.append(mid)
        linked_items = material_items[mid]
        course_ids = sorted({item["course_id"] for item in linked_items})
        outline_ids = sorted({item["id"] for item in linked_items})
        with fitz.open(path) as document:
            for page_number, page in enumerate(document, 1):
                first_lines = [line.strip() for line in page.get_text().splitlines() if line.strip()][:3]
                seen = set()
                for position, link in enumerate(page.get_links(), 1):
                    url = link.get("uri", "").strip()
                    kind = link_kind(url)
                    if not kind or url in seen:
                        continue
                    seen.add(url)
                    label = " ".join(page.get_textbox(link["from"]).split())
                    records.append({"id": f"{mid}-p{page_number:03}-link{position:03}", "source": "pdf-annotation",
                                    "kind": kind, "url": url, "label": label, "context": " / ".join(first_lines),
                                    "material_id": mid, "pdf_path": material["local_path"], "page": page_number,
                                    "course_ids": course_ids, "outline_item_ids": outline_ids, "source_url": material["url"]})
    unique = defaultdict(list)
    for record in records:
        unique[record["url"]].append(record["id"])
    result = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "All indexed assignment/tutorial/supplement course-row links plus annotations from their locally acquired official PDFs.",
        "items": records,
        "unique_links": [{"url": url, "occurrence_ids": ids} for url, ids in unique.items()],
        "summary": {"source_course_rows": len(chosen), "ready_pdfs_scanned": len(scanned), "link_occurrences": len(records),
                    "unique_urls": len(unique), "kinds": dict(Counter(record["kind"] for record in records))},
        "source_material_ids": scanned,
    }
    output = root / "sources/assignment-code-links.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build()["summary"], ensure_ascii=False))
