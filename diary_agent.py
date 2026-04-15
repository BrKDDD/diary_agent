#!/usr/bin/env python3
from __future__ import annotations

import argparse
import calendar
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

from config import DEFAULT_CONFIG_CANDIDATES, load_diary_agent_config, resolve_config_path
from providers import ProviderError, list_openai_compat_models, resolve_summary_provider


@dataclass
class HealthIssue:
    kind: str
    path: Path
    detail: str

WORKSPACE = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parent
JOURNAL_ROOT = Path(os.getenv("DIARY_AGENT_JOURNAL_ROOT", str((WORKSPACE / "journal" / "2026").resolve())))
SOURCE_ROOT = Path(os.getenv("DIARY_AGENT_SOURCE_ROOT", str(Path.home() / "daily" / "record")))
TRANSCRIPT_SOURCE_ROOT = SOURCE_ROOT / "transcripts"
TRANSCRIBE_SCRIPT = PROJECT_ROOT / "scripts" / "transcribe_diary_batch.py"
POSTPROCESS_SCRIPT = PROJECT_ROOT / "scripts" / "postprocess_diary_transcripts.py"
DEFAULT_CONFIG_PATH = resolve_config_path()
DEFAULT_TRANSCRIBE_PYTHON = Path.home() / ".venvs" / "funasr" / "bin" / "python"
DEFAULT_POSTPROCESS_PYTHON = Path(sys.executable)
AUDIO_EXTS = {".aac", ".m4a", ".mp3", ".wav", ".flac", ".ogg"}
TRANSCRIPT_EXTS = {".txt", ".md", ".json", ".srt", ".vtt"}
DATE_PATTERNS = [
    re.compile(r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日"),
    re.compile(r"(?P<year>20\d{2})-(?P<month>\d{2})-(?P<day>\d{2})"),
]

DAY_DIRS = [
    Path("raw/audio"),
    Path("raw/transcript"),
    Path("raw/chunks/audio"),
    Path("raw/chunks/transcript"),
    Path("processed/cleaned"),
    Path("processed/summary"),
    Path("processed/final"),
    Path("meta"),
]


@dataclass
class DayStatus:
    day: str
    exists: bool
    final_done: bool
    final_files: list[str]


@dataclass
class SourceMatch:
    day: str
    path: Path
    kind: str


@dataclass
class DayRunReport:
    day: str
    audio_files: int
    raw_transcripts: int
    cleaned_files: int
    chunk_audio_files: int
    chunk_transcripts: int
    stale_running_issues: list[dict]
    empty_chunks: list[dict]
    warnings: list[str]


def parse_day(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def daterange(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def day_path(day_str: str) -> Path:
    return JOURNAL_ROOT / day_str


def final_files_for(day_str: str) -> list[str]:
    d = day_path(day_str) / "processed" / "final"
    if not d.exists():
        return []
    return sorted(p.name for p in d.glob("*.final.md"))


def get_status(day_str: str) -> DayStatus:
    p = day_path(day_str)
    finals = final_files_for(day_str)
    return DayStatus(day=day_str, exists=p.exists(), final_done=bool(finals), final_files=finals)


def cmd_status(_: argparse.Namespace) -> int:
    days = sorted([p.name for p in JOURNAL_ROOT.iterdir() if p.is_dir()]) if JOURNAL_ROOT.exists() else []
    if not days:
        print("No journal day directories found.")
        return 0
    tail = days[-14:]
    for d in tail:
        st = get_status(d)
        mark = "done" if st.final_done else "pending"
        print(f"{st.day}\t{mark}\t{'exists' if st.exists else 'missing'}\t{','.join(st.final_files) if st.final_files else '-'}")
    return 0


def cmd_missing(args: argparse.Namespace) -> int:
    start = parse_day(args.start)
    end = parse_day(args.end)
    for d in daterange(start, end):
        ds = d.isoformat()
        st = get_status(ds)
        if not st.final_done:
            reason = "dir-missing" if not st.exists else "no-final"
            print(f"{ds}\t{reason}")
    return 0


def bootstrap_one(day_str: str) -> Path:
    root = day_path(day_str)
    for rel in DAY_DIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)
    index_path = root / "meta" / "index.json"
    tags_path = root / "meta" / "tags.json"
    if not index_path.exists():
        index_path.write_text(json.dumps({
            "date": day_str,
            "status": "bootstrapped",
            "source_root": str(SOURCE_ROOT),
            "created_by": "diary-agent",
        }, ensure_ascii=False, indent=2) + "\n")
    if not tags_path.exists():
        tags_path.write_text(json.dumps({"date": day_str, "tags": []}, ensure_ascii=False, indent=2) + "\n")
    return root


def cmd_bootstrap_day(args: argparse.Namespace) -> int:
    root = bootstrap_one(args.date)
    print(f"bootstrapped\t{root}")
    return 0


def cmd_bootstrap_range(args: argparse.Namespace) -> int:
    start = parse_day(args.start)
    end = parse_day(args.end)
    for d in daterange(start, end):
        root = bootstrap_one(d.isoformat())
        print(f"bootstrapped\t{root}")
    return 0


def interpreter_for(script: Path) -> Path:
    if script == TRANSCRIBE_SCRIPT and DEFAULT_TRANSCRIBE_PYTHON.exists():
        return DEFAULT_TRANSCRIBE_PYTHON
    return DEFAULT_POSTPROCESS_PYTHON


def run_forward(script: Path, forwarded: list[str], dry_run: bool = False, python_bin: Path | None = None) -> int:
    if not script.exists():
        print(f"missing script: {script}", file=sys.stderr)
        return 2
    interpreter = python_bin or interpreter_for(script)
    cmd = [str(interpreter), str(script), *forwarded]
    print("RUN", " ".join(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd)


def cmd_transcribe(args: argparse.Namespace) -> int:
    return run_forward(TRANSCRIBE_SCRIPT, args.forwarded, dry_run=args.dry_run)


def cmd_postprocess(args: argparse.Namespace) -> int:
    return run_forward(POSTPROCESS_SCRIPT, args.forwarded, dry_run=args.dry_run)


def default_transcribe_args() -> list[str]:
    return [
        "--input-dir",
        str(SOURCE_ROOT),
    ]


def default_postprocess_args() -> list[str]:
    return [
        "--input-dir",
        str(TRANSCRIPT_SOURCE_ROOT),
        "--output-dir",
        str(WORKSPACE / "journal"),
    ]


def infer_day_from_name(name: str, default_year: int = 2026) -> str | None:
    for pat in DATE_PATTERNS:
        m = pat.search(name)
        if not m:
            continue
        gd = m.groupdict()
        year = int(gd.get("year") or default_year)
        month = int(gd["month"])
        day = int(gd["day"])
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def collect_source_matches() -> list[SourceMatch]:
    matches: list[SourceMatch] = []
    if SOURCE_ROOT.exists():
        for p in SOURCE_ROOT.rglob("*"):
            if not p.is_file():
                continue
            if p.name.startswith("."):
                continue
            day = infer_day_from_name(p.name)
            if not day:
                continue
            suffix = p.suffix.lower()
            if suffix in AUDIO_EXTS:
                kind = "audio"
            elif suffix in TRANSCRIPT_EXTS:
                kind = "cleaned_transcript" if "transcripts/cleaned/" in str(p) else "transcript"
            else:
                kind = "other"
            matches.append(SourceMatch(day=day, path=p, kind=kind))
    return sorted(matches, key=lambda m: (m.day, str(m.path)))


def source_matches_for_day(day_str: str) -> list[SourceMatch]:
    return [m for m in collect_source_matches() if m.day == day_str]


def sync_day_sources(day_str: str, dry_run: bool = False) -> list[tuple[Path, Path]]:
    root = day_path(day_str)
    if not dry_run:
        bootstrap_one(day_str)
    ops: list[tuple[Path, Path]] = []
    for match in source_matches_for_day(day_str):
        if match.kind == "audio":
            target_dir = root / "raw" / "audio"
        elif match.kind == "transcript":
            target_dir = root / "raw" / "transcript"
        elif match.kind == "cleaned_transcript":
            target_dir = root / "processed" / "cleaned"
        else:
            continue
        target = target_dir / match.path.name
        ops.append((match.path, target))
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            should_copy = (not target.exists()) or (match.path.stat().st_mtime > target.stat().st_mtime + 1e-6)
            if should_copy:
                shutil.copy2(match.path, target)
    return ops


def transcript_outputs_for(audio_path: Path) -> tuple[Path, Path]:
    stem = audio_path.stem
    return TRANSCRIPT_SOURCE_ROOT / f"{stem}.txt", TRANSCRIPT_SOURCE_ROOT / f"{stem}.json"


def cleaned_outputs_for(audio_path: Path) -> tuple[Path, Path]:
    stem = audio_path.stem
    cleaned_dir = TRANSCRIPT_SOURCE_ROOT / "cleaned"
    return cleaned_dir / f"{stem}.cleaned.txt", cleaned_dir / f"{stem}.cleaned.json"


def get_audio_duration(audio_path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return float((proc.stdout or "").strip())
    except Exception:
        return None


def split_audio_chunks(audio_path: Path, out_dir: Path, chunk_minutes: float = 5.0) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    duration = get_audio_duration(audio_path)
    if not ffmpeg or not duration or duration <= 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_sec = max(300, int(chunk_minutes * 60))
    pattern = out_dir / f"{audio_path.stem}.chunk%03d.wav"
    existing = sorted(out_dir.glob(f"{audio_path.stem}.chunk*.wav"))
    if not existing:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(audio_path),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_sec),
            "-c:a",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(pattern),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        existing = sorted(out_dir.glob(f"{audio_path.stem}.chunk*.wav"))
    return existing


def merge_chunk_outputs(original_audio: Path, chunk_output_dir: Path, final_output_dir: Path) -> tuple[Path, Path]:
    txt_out = final_output_dir / f"{original_audio.stem}.txt"
    json_out = final_output_dir / f"{original_audio.stem}.json"
    txt_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    chunk_txts = sorted(chunk_output_dir.glob(f"{original_audio.stem}.chunk*.txt"))
    merged_parts: list[str] = []
    chunk_meta: list[dict] = []
    for txt in chunk_txts:
        text = txt.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            merged_parts.append(text)
        meta_path = txt.with_suffix('.json')
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        chunk_meta.append({
            "chunk": txt.stem,
            "txt": str(txt),
            "json": str(meta_path),
            "chars": len(text),
            "meta": meta,
        })
    merged_text = "\n".join(x for x in merged_parts if x).strip()
    txt_out.write_text(merged_text + "\n", encoding="utf-8")
    empty_chunks = [
        {
            "chunk": item["chunk"],
            "txt": item["txt"],
            "json": item["json"],
        }
        for item in chunk_meta
        if int(item.get("chars") or 0) == 0
    ]
    merged_meta = {
        "source": str(original_audio),
        "generatedAt": datetime.now().isoformat(timespec="seconds"),
        "engine": "FunASR+SenseVoiceSmall",
        "language": "zh",
        "chars": len(merged_text),
        "empty": len(merged_text.strip()) == 0,
        "chunked": True,
        "chunk_count": len(chunk_meta),
        "empty_chunk_count": len(empty_chunks),
        "empty_chunks": empty_chunks,
        "chunks": chunk_meta,
    }
    json_out.write_text(json.dumps(merged_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return txt_out, json_out


def transcribe_audio_file(audio_path: Path, dry_run: bool = False, output_dir: Path | None = None, extra_args: list[str] | None = None) -> int:
    forwarded = ["--input-file", str(audio_path), "--output-dir", str((output_dir or TRANSCRIPT_SOURCE_ROOT)), "--force"]
    if extra_args:
        forwarded.extend(extra_args)
    return run_forward(
        TRANSCRIBE_SCRIPT,
        forwarded,
        dry_run=dry_run,
    )


def transcribe_audio_file_chunked(audio_path: Path, dry_run: bool = False, chunk_minutes: float = 5.0, extra_args: list[str] | None = None) -> int:
    day_root = audio_path.parent.parent.parent
    chunk_audio_dir = day_root / "raw" / "chunks" / "audio"
    chunk_output_dir = day_root / "raw" / "chunks" / "transcript"
    if dry_run:
        print(f"would-chunk-transcribe\t{audio_path}\tchunk_minutes={chunk_minutes}")
        print(f"would-store-chunks\t{chunk_audio_dir}\t{chunk_output_dir}")
        return 0
    chunk_audio_dir.mkdir(parents=True, exist_ok=True)
    chunk_output_dir.mkdir(parents=True, exist_ok=True)
    chunks = split_audio_chunks(audio_path, chunk_audio_dir, chunk_minutes=chunk_minutes)
    if not chunks:
        print(f"failed to split long audio: {audio_path}", file=sys.stderr)
        return 6
    print(f"chunked\t{audio_path.name}\t{len(chunks)}")
    for idx, chunk in enumerate(chunks, 1):
        chunk_txt = chunk_output_dir / f"{chunk.stem}.txt"
        chunk_json = chunk_output_dir / f"{chunk.stem}.json"
        chunk_state = chunk_output_dir / f"{chunk.stem}.state.json"
        if chunk_txt.exists() and chunk_json.exists():
            print(f"chunk-transcribe-skip\t{idx}/{len(chunks)}\t{chunk.name}\texisting")
            continue
        if chunk_state.exists() and (not chunk_txt.exists() or not chunk_json.exists()):
            try:
                state = json.loads(chunk_state.read_text(encoding="utf-8"))
            except Exception:
                state = {}
            if state.get("status") == "running":
                pid = state.get("pid")
                pid_alive = False
                if isinstance(pid, int) and pid > 0:
                    try:
                        os.kill(pid, 0)
                        pid_alive = True
                    except Exception:
                        pid_alive = False
                if not pid_alive:
                    print(f"chunk-transcribe-recover\t{idx}/{len(chunks)}\t{chunk.name}\tstale-running pid={pid}")
                    chunk_state.write_text(json.dumps({
                        **state,
                        "status": "failed",
                        "ended_at": datetime.now().isoformat(timespec="seconds"),
                        "error": f"stale running state recovered by diary-agent (pid={pid})",
                    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"chunk-transcribe\t{idx}/{len(chunks)}\t{chunk.name}")
        cmd = [
            str(DEFAULT_TRANSCRIBE_PYTHON if DEFAULT_TRANSCRIBE_PYTHON.exists() else interpreter_for(TRANSCRIBE_SCRIPT)),
            str(TRANSCRIBE_SCRIPT),
            "--input-file", str(chunk),
            "--output-dir", str(chunk_output_dir),
            "--force",
        ]
        if extra_args:
            cmd.extend(extra_args)
        print("RUN", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"chunk transcribe failed: {chunk.name} rc={rc}", file=sys.stderr)
            return rc
        if not chunk_txt.exists() or not chunk_json.exists():
            print(f"missing chunk outputs: {chunk.name}", file=sys.stderr)
            return 7
    merge_chunk_outputs(audio_path, chunk_output_dir, TRANSCRIPT_SOURCE_ROOT)
    return 0


def postprocess_audio_file(audio_path: Path, dry_run: bool = False, extra_args: list[str] | None = None) -> int:
    txt_out, _ = transcript_outputs_for(audio_path)
    if not txt_out.exists() and not dry_run:
        print(f"missing transcript for postprocess: {txt_out}", file=sys.stderr)
        return 3
    forwarded = [
        "--input-dir",
        str(TRANSCRIPT_SOURCE_ROOT),
        "--output-dir",
        str(TRANSCRIPT_SOURCE_ROOT / "cleaned"),
        "--match",
        audio_path.stem,
        "--limit",
        "1",
    ]
    if extra_args:
        forwarded.extend(extra_args)
    return run_forward(
        POSTPROCESS_SCRIPT,
        forwarded,
        dry_run=dry_run,
    )


def collect_health_issues(day_str: str) -> list[HealthIssue]:
    root = day_path(day_str)
    issues: list[HealthIssue] = []
    chunk_state_dir = root / "raw" / "chunks" / "transcript"
    if chunk_state_dir.exists():
        for state_path in sorted(chunk_state_dir.glob("*.state.json")):
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception as exc:
                issues.append(HealthIssue("bad-state-json", state_path, str(exc)))
                continue
            if state.get("status") != "running":
                continue
            pid = state.get("pid")
            pid_alive = False
            if isinstance(pid, int) and pid > 0:
                try:
                    os.kill(pid, 0)
                    pid_alive = True
                except Exception:
                    pid_alive = False
            stem = state_path.name[:-11] if state_path.name.endswith(".state.json") else state_path.stem
            txt_path = state_path.with_name(f"{stem}.txt")
            json_path = state_path.with_name(f"{stem}.json")
            if (not pid_alive) and (not txt_path.exists() or not json_path.exists()):
                issues.append(HealthIssue("stale-running", state_path, f"pid={pid} missing_txt={not txt_path.exists()} missing_json={not json_path.exists()}"))
    return issues


def repair_health_issues(issues: list[HealthIssue], dry_run: bool = False) -> int:
    repaired = 0
    for issue in issues:
        if issue.kind != "stale-running":
            continue
        if dry_run:
            print(f"would-repair\t{issue.kind}\t{issue.path}\t{issue.detail}")
            repaired += 1
            continue
        try:
            data = json.loads(issue.path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data.update({
            "status": "failed",
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "error": f"recovered by repair-health: {issue.detail}",
        })
        issue.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        repaired += 1
        print(f"repaired\t{issue.kind}\t{issue.path}\t{issue.detail}")
    return repaired


def build_day_report(day_str: str) -> DayRunReport:
    root = day_path(day_str)
    audio_files = sorted((root / 'raw' / 'audio').glob('*')) if (root / 'raw' / 'audio').exists() else []
    raw_transcripts = sorted((root / 'raw' / 'transcript').glob('*.txt')) if (root / 'raw' / 'transcript').exists() else []
    cleaned_files = sorted((root / 'processed' / 'cleaned').glob('*.cleaned.txt')) if (root / 'processed' / 'cleaned').exists() else []
    chunk_audio_files = sorted((root / 'raw' / 'chunks' / 'audio').glob('*.wav')) if (root / 'raw' / 'chunks' / 'audio').exists() else []
    chunk_json_files = sorted((root / 'raw' / 'chunks' / 'transcript').glob('*.json')) if (root / 'raw' / 'chunks' / 'transcript').exists() else []
    stale_running_issues = collect_health_issues(day_str)
    empty_chunks: list[dict] = []
    for meta_path in chunk_json_files:
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if int(meta.get('chars') or 0) == 0:
            empty_chunks.append({
                'chunk': meta_path.stem,
                'path': str(meta_path),
            })
    warnings: list[str] = []
    if audio_files and not raw_transcripts:
        warnings.append('audio_present_but_no_raw_transcripts')
    if raw_transcripts and len(cleaned_files) < len(raw_transcripts):
        warnings.append('cleaned_outputs_missing')
    if empty_chunks:
        warnings.append('empty_chunks_present')
    if stale_running_issues:
        warnings.append('stale_running_present')
    return DayRunReport(
        day=day_str,
        audio_files=len(audio_files),
        raw_transcripts=len(raw_transcripts),
        cleaned_files=len(cleaned_files),
        chunk_audio_files=len(chunk_audio_files),
        chunk_transcripts=len(chunk_json_files),
        stale_running_issues=[{'kind': x.kind, 'path': str(x.path), 'detail': x.detail} for x in stale_running_issues],
        empty_chunks=empty_chunks,
        warnings=warnings,
    )


def write_day_report(day_str: str, report: DayRunReport, dry_run: bool = False) -> Path:
    report_path = day_path(day_str) / 'meta' / 'run-report.json'
    if not dry_run:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            **report.__dict__,
        }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report_path


def get_runtime_config_path(args: argparse.Namespace | None = None) -> Path:
    if args is not None and getattr(args, "config", None):
        return resolve_config_path(Path(args.config))
    return resolve_config_path()


def load_runtime_agent_config(args: argparse.Namespace | None = None):
    return load_diary_agent_config(get_runtime_config_path(args))


def build_day_summary(day_str: str, dry_run: bool = False, config_path: Path | None = None) -> tuple[Path, Path]:
    root = day_path(day_str)
    cfg = load_diary_agent_config(config_path)
    post_cfg = cfg.raw.get('postprocess') if isinstance(cfg.raw.get('postprocess'), dict) else {}
    snippet_char_limit = int(post_cfg.get('snippet_char_limit') or 4000)
    empty_day_placeholder = str(post_cfg.get('empty_day_placeholder') or '（当天暂无可汇总正文）')
    include_tags = bool(post_cfg.get('include_tags', True))
    cleaned_dir = root / "processed" / "cleaned"
    summary_path = root / "processed" / "summary" / f"{day_str}.summary.txt"
    final_path = root / "processed" / "final" / f"{day_str}.final.md"
    cleaned_files = sorted(cleaned_dir.glob('*.cleaned.txt'))
    snippets: list[str] = []
    for fp in cleaned_files:
        text = fp.read_text(errors='ignore').strip()
        if not text:
            continue
        snippets.append(f"## {fp.stem}\n\n{text[:snippet_char_limit].strip()}\n")
    tags = {}
    tags_path = root / "meta" / "tags.json"
    if tags_path.exists():
        try:
            tags = json.loads(tags_path.read_text())
        except Exception:
            tags = {}
    scenes = tags.get('scenes') or []
    keywords = tags.get('keywords') or []
    weekday_names = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']
    day_obj = parse_day(day_str)
    diary_header = f"{day_obj.year}年{day_obj.month:02d}月{day_obj.day:02d}日 {weekday_names[day_obj.weekday()]}"
    summary_lines = [f"日期：{day_str}", f"日记格式标题：{diary_header}"]
    if include_tags and scenes:
        summary_lines.append("场景：" + "、".join(scenes[:8]))
    if include_tags and keywords:
        summary_lines.append("关键词：" + "、".join(keywords[:12]))
    summary_lines.append(f"录音份数：{len(cleaned_files)}")
    if not cleaned_files:
        summary_lines.append("状态：当天暂无可用录音/清洗结果")
        snippets = [empty_day_placeholder]
    summary_provider_name = cfg.summary_provider
    try:
        summary_provider = resolve_summary_provider(cfg)
        summary_result = summary_provider.summarize(
            day_str=day_str,
            summary_lines=summary_lines,
            snippets=snippets,
            tags=tags,
        )
    except ProviderError as exc:
        summary_provider_name = f"fallback:summary_rule_based ({exc})"
        fallback_cfg = load_diary_agent_config(config_path)
        fallback_cfg.summary_provider = 'summary_rule_based'
        summary_provider = resolve_summary_provider(fallback_cfg)
        summary_result = summary_provider.summarize(
            day_str=day_str,
            summary_lines=summary_lines,
            snippets=snippets,
            tags=tags,
        )
    summary_text = summary_result.text.strip() + "\n"
    final_text = (
        f"{day_str}\n\n"
        f"<!-- summary_provider: {summary_provider_name} -->\n"
        f"<!-- config_path: {str((cfg.source_path or resolve_config_path(config_path)).expanduser())} -->\n\n"
        + summary_text
    )
    if not dry_run:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(summary_text, encoding='utf-8')
        final_path.write_text(final_text, encoding='utf-8')
    return summary_path, final_path


def cmd_run_day(args: argparse.Namespace) -> int:
    root = day_path(args.date)
    if args.dry_run:
        print(f"would-bootstrap\t{root}")
    else:
        root = bootstrap_one(args.date)
        print(f"bootstrapped\t{root}")

    if getattr(args, 'repair_stale', False):
        repaired = repair_health_issues(collect_health_issues(args.date), dry_run=args.dry_run)
        print(f"repaired-stale\t{args.date}\t{repaired}")

    sync_ops = sync_day_sources(args.date, dry_run=args.dry_run)
    print(f"synced\t{args.date}\t{len(sync_ops)}")
    for src, dst in sync_ops:
        prefix = "would-copy" if args.dry_run else "copied"
        print(f"{prefix}\t{src}\t{dst}")

    if args.only_bootstrap:
        return 0

    audio_files = sorted((root / 'raw' / 'audio').glob('*'))
    audio_files = [p for p in audio_files if p.suffix.lower() in AUDIO_EXTS]
    print(f"audio-files\t{len(audio_files)}")

    long_audio_chunk_threshold_minutes = 90.0
    long_audio_chunk_minutes = 5.0
    transcribe_extra_args = list(getattr(args, 'transcribe_args', []) or [])
    postprocess_extra_args = list(getattr(args, 'postprocess_args', []) or [])

    for audio in audio_files:
        txt_out, json_out = transcript_outputs_for(audio)
        cleaned_txt, cleaned_json = cleaned_outputs_for(audio)

        if not args.dry_run and txt_out.exists() and json_out.exists():
            print(f"transcribe-skip\t{audio}\texisting-raw-transcript")
        else:
            print(f"transcribe\t{audio}")
            duration = get_audio_duration(audio)
            use_chunked = bool(duration and duration >= long_audio_chunk_threshold_minutes * 60)
            if use_chunked:
                print(f"long-audio\t{audio.name}\t{duration:.1f}s\tchunked-minimal")
                rc = transcribe_audio_file_chunked(
                    audio,
                    dry_run=args.dry_run,
                    chunk_minutes=long_audio_chunk_minutes,
                    extra_args=[*transcribe_extra_args, "--no-preprocess", "--no-retry"],
                )
            else:
                rc = transcribe_audio_file(audio, dry_run=args.dry_run, extra_args=transcribe_extra_args)
            if rc != 0:
                return rc
            if not args.dry_run and (not txt_out.exists() or not json_out.exists()):
                print(f"missing transcript outputs for {audio.name}", file=sys.stderr)
                return 4
            sync_ops = sync_day_sources(args.date, dry_run=args.dry_run)
            print(f"resynced\t{args.date}\t{len(sync_ops)}")

        if not args.dry_run and cleaned_txt.exists() and cleaned_json.exists():
            print(f"postprocess-skip\t{audio}\texisting-cleaned")
        else:
            print(f"postprocess\t{audio}")
            rc = postprocess_audio_file(audio, dry_run=args.dry_run, extra_args=postprocess_extra_args)
            if rc != 0:
                return rc
            if not args.dry_run and (not cleaned_txt.exists() or not cleaned_json.exists()):
                print(f"missing cleaned outputs for {audio.name}", file=sys.stderr)
                return 5
            sync_ops = sync_day_sources(args.date, dry_run=args.dry_run)
            print(f"resynced-cleaned\t{args.date}\t{len(sync_ops)}")

    summary_path, final_path = build_day_summary(args.date, dry_run=args.dry_run, config_path=get_runtime_config_path(args))
    report = build_day_report(args.date)
    report_path = write_day_report(args.date, report, dry_run=args.dry_run)
    print(f"summary\t{summary_path}")
    print(f"final\t{final_path}")
    print(f"report\t{report_path}")
    print(f"report-stats\taudio={report.audio_files}\traw={report.raw_transcripts}\tcleaned={report.cleaned_files}\tchunk_audio={report.chunk_audio_files}\tchunk_json={report.chunk_transcripts}\tempty_chunks={len(report.empty_chunks)}\tstale_running={len(report.stale_running_issues)}")
    for warning in report.warnings:
        print(f"warning\t{warning}")
    return 0


def cmd_run_backlog(args: argparse.Namespace) -> int:
    start = parse_day(args.start)
    end = parse_day(args.end)
    pending: list[str] = []
    for d in daterange(start, end):
        ds = d.isoformat()
        if not get_status(ds).final_done:
            pending.append(ds)

    if not pending:
        print("No backlog.")
        return 0

    print("BACKLOG", ", ".join(pending))
    rc = 0
    for ds in pending:
        ns = argparse.Namespace(
            date=ds,
            only_bootstrap=args.only_bootstrap,
            dry_run=args.dry_run,
            transcribe_args=args.transcribe_args,
            postprocess_args=args.postprocess_args,
        )
        rc = cmd_run_day(ns)
        if rc != 0 and args.stop_on_error:
            return rc
    return rc


def cmd_sync_source(args: argparse.Namespace) -> int:
    if args.date:
        days = [args.date]
    else:
        days = sorted({m.day for m in collect_source_matches()})

    if not days:
        print("No source matches found.")
        return 0

    for day_str in days:
        ops = sync_day_sources(day_str, dry_run=args.dry_run)
        print(f"DAY\t{day_str}\t{len(ops)}")
        for src, dst in ops:
            prefix = "would-copy" if args.dry_run else "copied"
            print(f"{prefix}\t{src}\t{dst}")
    return 0


def cmd_list_models(args: argparse.Namespace) -> int:
    cfg = load_runtime_agent_config(getattr(args, 'config', None))
    provider_name = getattr(args, 'provider', None) or cfg.summary_provider
    provider = cfg.providers.get(provider_name)
    if not provider or not provider.enabled:
        print(f"provider-not-available\t{provider_name}", file=sys.stderr)
        return 2
    if provider.kind != 'openai_compat':
        print(f"provider-kind-unsupported\t{provider_name}\t{provider.kind}", file=sys.stderr)
        return 2
    data = list_openai_compat_models(provider)
    print(f"provider\t{data['provider']}")
    print(f"kind\t{data['kind']}")
    print(f"base_url\t{data['base_url']}")
    print(f"model_count\t{len(data['models'])}")
    for model in data['models']:
        print(f"model\t{model}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    problems = 0
    print(f"journal_root\t{JOURNAL_ROOT}\t{'ok' if JOURNAL_ROOT.exists() else 'missing'}")
    print(f"source_root\t{SOURCE_ROOT}\t{'ok' if SOURCE_ROOT.exists() else 'missing'}")
    print(f"transcribe_script\t{TRANSCRIBE_SCRIPT}\t{'ok' if TRANSCRIBE_SCRIPT.exists() else 'missing'}")
    print(f"postprocess_script\t{POSTPROCESS_SCRIPT}\t{'ok' if POSTPROCESS_SCRIPT.exists() else 'missing'}")
    config_path = get_runtime_config_path(args)
    print(f"config_candidates\t{', '.join(str(p) for p in DEFAULT_CONFIG_CANDIDATES)}")
    print(f"config_path\t{config_path}\t{'ok' if config_path.exists() else 'missing'}")
    cfg = load_diary_agent_config(config_path)
    print(f"config_selected_asr\t{cfg.asr_provider}")
    print(f"config_selected_summary\t{cfg.summary_provider}")
    for path in [JOURNAL_ROOT, SOURCE_ROOT, TRANSCRIBE_SCRIPT, POSTPROCESS_SCRIPT, config_path]:
        if not path.exists():
            problems += 1

    if args.start and args.end:
        start = parse_day(args.start)
        end = parse_day(args.end)
        for d in daterange(start, end):
            ds = d.isoformat()
            st = get_status(ds)
            matches = source_matches_for_day(ds)
            state = 'done' if st.final_done else 'dir-missing' if not st.exists else 'no-final'
            report = build_day_report(ds) if st.exists else None
            print(f"day\t{ds}\t{state}\tsource_matches={len(matches)}")
            if report:
                print(f"day-report\t{ds}\taudio={report.audio_files}\traw={report.raw_transcripts}\tcleaned={report.cleaned_files}\tempty_chunks={len(report.empty_chunks)}\tstale_running={len(report.stale_running_issues)}")
                for issue in report.stale_running_issues:
                    print(f"issue\t{ds}\t{issue['kind']}\t{issue['path']}\t{issue['detail']}")
                if report.audio_files and report.raw_transcripts == 0:
                    problems += 1
                problems += len(report.stale_running_issues)
    else:
        print(f"source_matches_total\t{len(collect_source_matches())}")

    try:
        summary_provider = resolve_summary_provider(cfg)
        opts = summary_provider.config.options
        if summary_provider.config.kind == 'openai_compat':
            api_key_env = str(opts.get('api_key_env') or 'OPENAI_API_KEY')
            has_key = bool(opts.get('api_key')) or bool(os.getenv(api_key_env))
            print(f"summary_provider_check\topenai_compat\tapi_key_env={api_key_env}\thas_key={'yes' if has_key else 'no'}\tbase_url={opts.get('base_url') or 'https://api.openai.com/v1'}\tmodel={opts.get('model') or 'gpt-4o-mini'}")
            if not has_key:
                problems += 1
        else:
            print(f"summary_provider_check\t{summary_provider.config.kind}\tok")
    except ProviderError as exc:
        print(f"summary_provider_check\terror\t{exc}")
        problems += 1

    return 1 if problems else 0


def cmd_repair_health(args: argparse.Namespace) -> int:
    days: list[str] = []
    if args.date:
        days = [args.date]
    elif args.start and args.end:
        start = parse_day(args.start)
        end = parse_day(args.end)
        days = [d.isoformat() for d in daterange(start, end)]
    else:
        print('repair-health requires --date or --start/--end', file=sys.stderr)
        return 2

    repaired_total = 0
    for day_str in days:
        issues = collect_health_issues(day_str)
        print(f"health\t{day_str}\tissues={len(issues)}")
        repaired_total += repair_health_issues(issues, dry_run=args.dry_run)
    print(f"repaired-total\t{repaired_total}")
    return 0


def month_bounds(year: int, month: int) -> tuple[date, date]:
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last)


def cmd_bootstrap_month(args: argparse.Namespace) -> int:
    start, end = month_bounds(args.year, args.month)
    for d in daterange(start, end):
        root = bootstrap_one(d.isoformat())
        print(f"bootstrapped\t{root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent local diary agent")
    parser.add_argument("--config", help="Path to config yaml. Default resolution: config.local.yaml -> config.yaml -> config.example.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("status", help="Show recent diary status")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("missing", help="List missing or unfinished dates")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.set_defaults(func=cmd_missing)

    p = sub.add_parser("bootstrap-day", help="Create one day skeleton")
    p.add_argument("--date", required=True)
    p.set_defaults(func=cmd_bootstrap_day)

    p = sub.add_parser("bootstrap-range", help="Create skeletons for a date range")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.set_defaults(func=cmd_bootstrap_range)

    p = sub.add_parser("bootstrap-month", help="Create skeletons for a whole month")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, required=True)
    p.set_defaults(func=cmd_bootstrap_month)

    p = sub.add_parser("transcribe", help="Forward to transcribe_diary_batch.py")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("forwarded", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("postprocess", help="Forward to postprocess_diary_transcripts.py")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("forwarded", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_postprocess)

    p = sub.add_parser("run-day", help="Bootstrap one day, then run transcribe/postprocess")
    p.add_argument("--date", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only-bootstrap", action="store_true")
    p.add_argument("--repair-stale", action="store_true", default=True)
    p.add_argument("--transcribe-args", nargs=argparse.REMAINDER, default=[])
    p.add_argument("--postprocess-args", nargs=argparse.REMAINDER, default=[])
    p.set_defaults(func=cmd_run_day)

    p = sub.add_parser("run-backlog", help="Bootstrap and process all unfinished days in a range")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only-bootstrap", action="store_true")
    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--transcribe-args", nargs=argparse.REMAINDER, default=[])
    p.add_argument("--postprocess-args", nargs=argparse.REMAINDER, default=[])
    p.set_defaults(func=cmd_run_backlog)

    p = sub.add_parser("sync-source", help="Match source files into per-day journal raw folders")
    p.add_argument("--date")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_sync_source)

    p = sub.add_parser("doctor", help="Check diary-agent dependencies and date coverage")
    p.add_argument("--start")
    p.add_argument("--end")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("list-models", help="List available models from the configured openai-compatible provider")
    p.add_argument("--provider", default="", help="Provider name to query (defaults to current summary_provider)")
    p.set_defaults(func=cmd_list_models)

    p = sub.add_parser("repair-health", help="Repair stale running state files for one day or a range")
    p.add_argument("--date")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_repair_health)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
