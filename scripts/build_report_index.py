# -*- coding: utf-8 -*-
"""Extract the QuantsPlaybook broker-report PDFs and rebuild the research index.

Usage:
    python scripts/build_report_index.py [zip_path] [library_dir]

Defaults: ../../QuantsPlaybook-master.zip on the desktop -> data/research_reports/pdf,
index written to data/research_reports/index.json (read by research_library.py).
The script only copies PDFs and records titles/abstracts; it never reproduces a
report conclusion.
"""
import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = ROOT.parent / "QuantsPlaybook-master.zip"
LIB = ROOT / "data" / "research_reports" / "pdf"
INDEX = ROOT / "data" / "research_reports" / "index.json"

BROKERS = ("华泰证券", "国信证券", "浙商证券", "华创证券", "中泰证券", "招商证券", "广发证券",
           "安信证券", "申万宏源", "国泰君安", "兴业证券", "中金公司", "东北证券", "东海证券",
           "光大证券", "西部证券", "华福证券", "国海证券", "平安证券", "国金证券", "东方证券",
           "天风证券", "长江证券", "中信证券", "民生证券", "西南证券", "方正证券", "华西证券",
           "东吴证券", "财通证券", "国盛证券", "华安证券", "国联证券", "中银证券", "渤海证券",
           "海通证券", "中信建投", "银河证券", "华宝证券", "国元证券", "东兴证券", "开源证券")

DATE8 = re.compile(r"(20\d{2}|19\d{2})(\d{2})(\d{2})")
DATE_DASH = re.compile(r"(20\d{2}|19\d{2})[-_.](\d{2})[-_.](\d{2})")


def parse_date(text):
    for pattern in (DATE_DASH, DATE8):
        for match in pattern.finditer(text):
            year, month, day = (int(x) for x in match.groups())
            if 1990 <= year <= 2030 and 1 <= month <= 12 and 1 <= day <= 31:
                return "%04d-%02d-%02d" % (year, month, day)
    return ""


def derive_meta(path_in_zip):
    parts = Path(path_in_zip).parts[1:]
    category = parts[0] if parts else ""
    folder = parts[1] if len(parts) > 2 else ""
    file_name = parts[-1]
    stem = re.sub(r"\.pdf$", "", file_name, flags=re.I)
    date = parse_date(stem)
    broker = next((name for name in BROKERS if name in stem), "")
    title = re.sub(r"[_\-]+", " ", stem)
    for token in (date, date.replace("-", ""), broker):
        if token:
            title = title.replace(token, " ")
    title = re.sub(r"^(择时|选股|金工|金融工程)\s+", "", re.sub(r"\s+", " ", title)).strip(" -_")
    return {
        "category": category,
        "folder": folder,
        "file": file_name,
        "relpath": "/".join(parts),
        "title": title or stem,
        "broker": broker or "海外论文/未标注机构",
        "date": date,
        "kind": "paper" if not broker else "report",
    }


def pdf_text(path, pages=2, cap=1200):
    try:
        reader = PdfReader(str(path))
        chunks = []
        for page in reader.pages[:pages]:
            chunks.append(page.extract_text() or "")
            if sum(len(c) for c in chunks) > cap:
                break
        text = "\n".join(chunks)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text).strip()
        return len(reader.pages), text[:cap]
    except Exception as exc:  # noqa: BLE001 - one broken PDF must not stop the build
        print("  !! parse failed %s: %s" % (path.name, exc))
        return 0, ""


def main(argv):
    zip_path = Path(argv[0]) if len(argv) > 0 else DEFAULT_ZIP
    library = Path(argv[1]) if len(argv) > 1 else LIB
    zip_file = zipfile.ZipFile(zip_path)
    pdfs = sorted([i for i in zip_file.infolist() if i.filename.lower().endswith(".pdf")],
                  key=lambda i: i.filename)
    print("zip", zip_path, "pdfs", len(pdfs))
    entries = []
    for order, info in enumerate(pdfs, 1):
        meta = derive_meta(info.filename)
        target = library / meta["relpath"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != info.file_size:
            with zip_file.open(info) as src:
                target.write_bytes(src.read())
        pages, abstract = pdf_text(target)
        meta.update({"pages": pages, "bytes": info.file_size, "abstract": abstract,
                     "id": meta["relpath"]})
        entries.append(meta)
        print("[%02d/%d] %s | %s | %s | p%d" % (order, len(pdfs), meta["category"],
                                                meta["broker"], meta["title"][:40], pages))
    entries.sort(key=lambda m: (m["category"], m["date"] or "0000", m["title"]))
    payload = {
        "schema_version": "v7.2.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": zip_path.name,
        "library_root": library.name,
        "count": len(entries),
        "entries": entries,
    }
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("index", INDEX, "entries", len(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
