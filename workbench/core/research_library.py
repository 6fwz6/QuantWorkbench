# -*- coding: utf-8 -*-
"""Broker-report index used as a hypothesis source by the prompt builder.

The 83 PDFs come from QuantsPlaybook-master.zip.  We never reproduce a report:
only the title, the institution, the date and the extracted text are indexed, and
every citation carries an explicit "not verified by this system" caveat.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = "v7.2.0"
ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "data" / "research_reports" / "index.json"
DEFAULT_LIBRARY_NAME = "research_reports/pdf"
LIBRARY_ENV = "QUANT_RESEARCH_DIR"

TITLE_WEIGHT = 3.0
FOLDER_WEIGHT = 2.0
BROKER_WEIGHT = 1.5
ABSTRACT_WEIGHT = 1.0
MIN_SCORE = 1.0
DEFAULT_LIMIT = 6
MAX_LIMIT = 12
ABSTRACT_CHARS = 160

DISCLAIMER = (
    "本系统只做了文本抽取与索引，没有复现任何研报结论；文中出现的收益率、胜率、IC、"
    "回测曲线一律视为未经验证的假设，不得当作事实、目标价或收益承诺引用。"
)

DEFAULT_QUERY = "择时 动量 均值回归 布林 RSI ADX 过拟合 因子 组合"

# V7.4.0: the appendix used to carry titles only; the model then "cited" reports
# it had never read.  The whole PDF is now extracted verbatim (cached).
# V7.3.1: no hard character/page cap any more -- the excerpt is as long as the
# report needs to be for the argument, and truncation is an explicit opt-in.
TEXT_DIR_NAME = "text"
EXCERPT_CHARS: Optional[int] = None
EXCERPT_PAGES: Optional[int] = None

_CJK = re.compile(r"[\u4e00-\u9fff]+")


def library_root() -> Path:
    override = os.environ.get(LIBRARY_ENV)
    if override:
        return Path(override)
    return ROOT / "data" / "research_reports" / "pdf"


def _read(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else INDEX_PATH
    if not target.is_file():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a corrupt index degrades to "no evidence"
        return {}


def load_index(*, path: Optional[Path] = None) -> Dict[str, Any]:
    """Raw index payload (empty dict when the catalogue has not been built)."""
    payload = _read(path)
    if not isinstance(payload, dict):
        return {}
    entries = payload.get("entries")
    if not isinstance(entries, list):
        payload["entries"] = []
    return payload


def entries(*, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    payload = load_index(path=path)
    return [e for e in payload.get("entries") or [] if isinstance(e, dict)]


def _grams(text: str) -> set:
    lowered = str(text or "").lower()
    grams = {run for run in re.findall(r"[a-z0-9]{2,}", lowered)}
    for run in _CJK.findall(lowered):
        if len(run) <= 2:
            grams.add(run)
        else:
            grams.update(run[i:i + 2] for i in range(len(run) - 1))
    return grams


def _score(entry: Dict[str, Any], query_grams: set) -> float:
    if not query_grams:
        return 0.0
    title = _grams(entry.get("title") or "")
    folder = _grams(entry.get("folder") or "")
    broker = _grams(entry.get("broker") or "")
    abstract = _grams((entry.get("abstract") or "")[:400])
    total = 0.0
    total += TITLE_WEIGHT * len(query_grams & title)
    total += FOLDER_WEIGHT * len(query_grams & folder)
    total += BROKER_WEIGHT * len(query_grams & broker)
    total += ABSTRACT_WEIGHT * len(query_grams & abstract)
    return total


def search(query: str = "", *, limit: int = DEFAULT_LIMIT,
           path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Rank index entries against a free-text query (bigram overlap, no LLM)."""
    rows = entries(path=path)
    if not rows:
        return []
    cap = max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))
    grams = _grams(query or DEFAULT_QUERY)
    scored = []
    for entry in rows:
        score = _score(entry, grams)
        if score >= MIN_SCORE:
            scored.append((score, entry))
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("date") or ""), str(pair[1].get("title") or "")))
    return [dict(entry, score=round(score, 2)) for score, entry in scored[:cap]]


def summarise(*, path: Optional[Path] = None) -> Dict[str, Any]:
    payload = load_index(path=path)
    rows = [e for e in payload.get("entries") or [] if isinstance(e, dict)]
    by_category: Dict[str, int] = {}
    for entry in rows:
        key = str(entry.get("category") or "未分类")
        by_category[key] = by_category.get(key, 0) + 1
    return {
        "status": "ok" if rows else "missing",
        "count": len(rows),
        "by_category": by_category,
        "library_root": str(library_root()),
        "index_path": str(Path(path) if path is not None else INDEX_PATH),
        "generated_at": payload.get("generated_at"),
        "source": payload.get("source"),
        "schema_version": SCHEMA_VERSION,
    }


def _category_summary(by_category: Dict[str, int]) -> str:
    if not by_category:
        return ""
    parts = ["%s %d" % (name, count) for name, count in sorted(by_category.items())]
    return " / ".join(parts)


def _entry_line(entry: Dict[str, Any]) -> str:
    bits = [str(entry.get("broker") or "未标注机构")]
    date = str(entry.get("date") or "")
    if date:
        bits.append(date)
    head = " ".join(bits)
    location = "%s/%s" % (entry.get("category") or "", entry.get("folder") or "")
    location = location.strip("/") or "未分类"
    return "- %s ｜ %s ｜ %s" % (head, str(entry.get("title") or ""), location)


def _pdf_dir(library: Optional[Path] = None) -> Path:
    """PDF root: an explicit override, else QUANT_RESEARCH_DIR, else the default."""
    return Path(library) if library is not None else library_root()


def text_dir(*, library: Optional[Path] = None) -> Path:
    """Where extracted report text is cached (next to the PDFs, not inside them)."""
    return _pdf_dir(library).parent / TEXT_DIR_NAME


def _pdf_text(pdf_path: Path, *, pages: Optional[int] = None) -> str:
    try:
        from pypdf import PdfReader
    except Exception:  # noqa: BLE001 - pypdf is optional
        return ""
    try:
        reader = PdfReader(str(pdf_path))
        # pages=None -> the whole document; an int keeps the old first-N behaviour
        # for callers that explicitly ask for a cheaper slice.
        all_pages = list(reader.pages)
        if pages is not None:
            all_pages = all_pages[: max(1, int(pages))]
        return "\n".join(page.extract_text() or "" for page in all_pages)
    except Exception:  # noqa: BLE001 - unreadable/scanned PDF
        return ""


_SPACE = re.compile(r"[ \t\u3000]+")


def excerpt(entry: Dict[str, Any], *, chars: Optional[int] = EXCERPT_CHARS,
            pages: Optional[int] = EXCERPT_PAGES, library: Optional[Path] = None) -> str:
    """Whole report text, verbatim, cached; "" when unreadable.

    No hard length cap by default: the extractor returns every page pypdf can
    read, because the prompt is allowed to grow when the evidence justifies it.
    Pass ``chars``/``pages`` explicitly to ask for a shorter slice.
    """
    if not isinstance(entry, dict):
        return ""
    rel = str(entry.get("relpath") or "").strip()
    if not rel:
        return ""
    pdf_path = _pdf_dir(library) / rel
    cache = text_dir(library=library) / ("%s.txt" % str(entry.get("id") or pdf_path.stem))
    text = ""
    try:
        if cache.exists():
            text = cache.read_text(encoding="utf-8", errors="ignore")
    except Exception:  # noqa: BLE001 - cache is optional
        text = ""
    if not text.strip():
        text = _pdf_text(pdf_path, pages=pages)
        if text.strip():
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(text, encoding="utf-8")
            except Exception:  # noqa: BLE001 - read-only checkout
                pass
    text = _SPACE.sub(" ", text or "")
    text = re.sub(r"\n{2,}", "\n", text).strip()
    if chars is None:
        return text
    return text[: max(0, int(chars))]


KEY_EXCERPT_CHARS = 900

# Cover pages, TOC dot-leaders, disclaimers and analyst contact blocks are the
# bulk of a pypdf dump but carry no argument; quoting them buries the abstract.
_DROP_LINE = re.compile(
    r"(谨请参阅|敬请参阅|请务必阅读|请仔细阅读|证券研究报告|执业证书编号|"
    r"^研究员|^分析师|^助理分析师|^联系人|^相关研究|电话[:：]|传真|邮箱[:：]|"
    r"SAC\s*NO|@[A-Za-z0-9._-]+|https?://|www\.|"
    r"内容目录|图表目录|正文目录|免责声明|免责条款|分析师承诺|评级说明|"
    r"评级及分析师|不构成投资建议|存在模型失效风险|历史规律发生改变|结论可能失效|"
    r"登记编号|相关报告|^金融工程研究$|^\s*《[^》]*》\s*$|"
    r"公司地址|^Page\s*\d+|^第\s*\d+\s*页|"
    r"^\s*[-—–\s]*\d{1,3}\s*[-—–\s]*$)",
    re.I,
)
_TOC_LINE = re.compile(r"(\.{4,}|…{4,}|·{4,})\s*\d*\s*$")
_CAPTION_LINE = re.compile(
    r"^\s*(?:图|表|图表|Figure|Table)\s*[0-9０-９一二三四五六七八九十]+")
_TAG_LINE = re.compile(r"^\[(Table_[A-Za-z]+|TABLE_[A-Z]+)\]\s*")
_HEAD_LINE = re.compile(
    r"^[\s【\[]*(?:[一二三四五六七八九十]+[、.．]|\d+(?:\.\d+)*[、.．\s])?\s*"
    r"(摘\s*要|内容摘要|核心结论|核心观点|投资要点|主要观点|报告亮点|主要逻辑|"
    r"研究结论|结论与建议|实证结论|结论|风险提示)"
    r"\s*[:：]?[►\s】\]]*"
)
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def _cjk_len(text: str) -> int:
    return len(_CJK_CHAR.findall(text or ""))


def _clean_report_lines(text: str) -> List[str]:
    """Drop the furniture pypdf extracts as text (cover, TOC, disclaimer)."""
    out: List[str] = []
    for raw in (text or "").splitlines():
        line = _SPACE.sub(" ", raw).strip()
        if not line:
            continue
        tag = _TAG_LINE.match(line)
        if tag:
            rest = _TAG_LINE.sub("", line).strip()
            if "title" in tag.group(1).lower():
                continue
            line = ("摘要：" + rest) if "summary" in tag.group(1).lower() else rest
        if _TOC_LINE.search(line) or _CAPTION_LINE.match(line):
            continue
        if line.startswith("《"):
            continue
        if (len(line) >= 8 and _cjk_len(line) < 40
                and line.count(" ") / len(line) > 0.2):
            continue
        if _DROP_LINE.search(line) and not _HEAD_LINE.match(line):
            continue
        if (_cjk_len(line) < 4 and not _HEAD_LINE.match(line)
                and len(_LATIN_WORD.findall(line)) < 8):
            continue
        out.append(line)
    counts: Dict[str, int] = {}
    for line in out:
        counts[line] = counts.get(line, 0) + 1
    repeated = {line for line, n in counts.items()
                if n >= 3 and len(line) <= 40 and not _HEAD_LINE.match(line)}
    seen: set = set()
    deduped: List[str] = []
    for line in out:
        if line in repeated:
            if line in seen:
                continue
            seen.add(line)
        deduped.append(line)
    return deduped


def _cut_sentence(text: str, chars: int) -> str:
    if chars <= 0:
        return ""
    body = text[:chars]
    if len(text) > chars:
        cut = max(body.rfind("。"), body.rfind("！"), body.rfind("？"), body.rfind("；"))
        if cut >= chars * 0.6:
            body = body[: cut + 1]
    return body.strip()


_STRONG_HEADS = {"摘要", "内容摘要", "核心结论", "核心观点", "投资要点",
                 "主要观点", "报告亮点", "主要逻辑"}


def _pick_head(lines: List[str]) -> Optional[int]:
    """Prefer an abstract heading; a lone 结论 at the end is not an abstract."""
    weak: Optional[int] = None
    for i, line in enumerate(lines):
        match = _HEAD_LINE.match(line)
        if not match:
            continue
        word = re.sub(r"\s+", "", match.group(1))
        if word in _STRONG_HEADS:
            return i
        if weak is None:
            weak = i
    return weak


def _prose_start(lines: List[str]) -> Optional[int]:
    """First position where two consecutive prose lines begin the abstract."""
    limit = max(1, int(len(lines) * 0.7))
    run = 0
    for i, line in enumerate(lines[:limit]):
        if _cjk_len(line) >= 8 and not _HEAD_LINE.match(line):
            run += 1
            if run >= 2:
                return max(0, i - 1)
        else:
            run = 0
    return None


def _english_excerpt(text: str, chars: int) -> str:
    picked: List[str] = []
    for raw in (text or "").splitlines():
        line = _SPACE.sub(" ", raw).strip()
        if len(line) < 80 or len(_LATIN_WORD.findall(line)) < 12:
            continue
        if re.search(r"(All rights reserved|Copyright|Electronic copy|https?://|©)", line, re.I):
            continue
        picked.append(line)
        if len(" ".join(picked)) >= chars:
            break
    return _cut_sentence(" ".join(picked), chars)


def key_excerpt(entry: Dict[str, Any], *, chars: int = KEY_EXCERPT_CHARS,
                library: Optional[Path] = None) -> str:
    """The part of a report worth citing: abstract/conclusion, not the furniture.

    ``excerpt`` returns the whole PDF text, cover page and disclaimer included;
    quoting that in the prompt buries the argument under TOC dot-leaders and
    analyst phone numbers.  This keeps the abstract (or the first dense
    paragraph run when there is no explicit 摘要 heading) and appends the
    结论 / 风险提示 section, capped at a readable length.
    """
    text = excerpt(entry, chars=None, pages=None, library=library)
    lines = _clean_report_lines(text)
    if not lines:
        return ""
    if _cjk_len(" ".join(lines)) < 30:
        return _english_excerpt(text, chars)
    head = _pick_head(lines)
    if head is None or head > len(lines) * 0.7:
        start = _prose_start(lines)
        block = " ".join(lines[start:] if start is not None else lines[:6])
    else:
        block = " ".join(lines[head:])
    block = re.sub(r"[►⚫●■◆]\s*", "", re.sub(r"\s{2,}", " ", block)).strip()
    body = _cut_sentence(block, chars)
    tail = ""
    for i, line in enumerate(lines):
        if re.match(r"^\s*(风险提示|结论|研究结论)\s*[:：]?", line):
            tail = _cut_sentence(" ".join(lines[i:]), max(120, chars // 4))
            break
    if tail and tail not in body:
        body = (body + " … " + tail).strip()
    return body

def format_line(*, path: Optional[Path] = None) -> str:
    info = summarise(path=path)
    if not info["count"]:
        return "研报索引未建立：先运行脚本抽取 QuantsPlaybook 的 83 份 PDF。"
    return "研报索引 %d 份（%s）｜未复现结论，仅作假设来源" % (
        info["count"], _category_summary(info["by_category"]))


def prompt_block(query: str = "", *, limit: int = DEFAULT_LIMIT,
                 path: Optional[Path] = None) -> List[str]:
    """Markdown lines for the prompt appendix; always states the caveat."""
    info = summarise(path=path)
    lines = ["### 【研报参考库（未验证，仅作假设来源）】"]
    if not info["count"]:
        lines.append("")
        lines.append("- 本地尚未建立研报索引；本次没有研报参考，不得虚构研报观点或数字。")
        lines.append("")
        return lines
    lines.append("")
    lines.append("- 索引：%d 份（%s）" % (info["count"], _category_summary(info["by_category"])))
    lines.append("- 口径：%s" % DISCLAIMER)
    lines.append("- PDF 目录：%s（本系统只读文本，不改动原文件）。" % info["library_root"])
    hits = search(query, limit=limit, path=path)
    if hits:
        lines.append("- 与本次标的/策略可能相关的条目（按标题与摘要字面匹配，不代表适用）：")
        lines.extend("  " + _entry_line(entry) for entry in hits)
        lines.append("  - 引用时必须写成“某机构某年某月报告提到……，本系统未复现”；不得写成“已验证”或直接照搬其中的收益率。")
        lines.append("- 注意：本库是量化方法论研报（因子/择时/组合），不含个股财报点评或盈利预测；引用只能作为方法假设，不能当作本公司的业绩、目标价或股价证据。")
        lines.append("- 正文摘录（只取摘要/核心观点/结论与风险提示，已剔除封面、目录、免责声明与分析师联系方式；仍未经校验，只能当作假设来源）：")
        for entry in hits:
            body = key_excerpt(entry)
            title = str(entry.get("title") or "")[:40]
            if body:
                lines.append("  - 《%s》摘录：%s" % (title, body))
            else:
                lines.append("  - 《%s》摘录：该 PDF 无可抽取文本（扫描件），只能按标题引用。" % title)
    else:
        lines.append("- 本次查询没有命中条目；不要凭记忆编造研报结论。")
    lines.append("")
    return lines


def summarise_line(info: Dict[str, Any]) -> str:
    if not isinstance(info, dict) or not info.get("count"):
        return "研报索引未建立"
    return "研报 %d 份，未验证" % info["count"]
