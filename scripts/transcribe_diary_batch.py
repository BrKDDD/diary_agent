#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG_PATH, build_diary_agent_config, cfg_get, load_runtime_config
from providers import resolve_asr_provider

AUDIO_EXTS = {".aac", ".m4a", ".mp3", ".wav", ".flac", ".mp4"}
DEFAULT_INPUT_DIR = Path(os.getenv("DIARY_AGENT_SOURCE_ROOT", str(Path.home() / "daily" / "record")))
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "transcripts"
DEFAULT_MODEL_DIR = Path("/Users/brk/.cache/modelscope/hub/models/iic/SenseVoiceSmall")


def safe_stem(name: str) -> str:
    s = re.sub(r"[\\/:*?\"<>|]", "_", name)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "untitled"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True)


def should_skip_heavy_steps(audio_path: Path, config: dict | None = None) -> dict:
    config = config or {}
    duration = get_audio_duration(audio_path)
    max_segment_minutes = cfg_get(config, "long_audio.skip_segment_quality_minutes", 30)
    max_retry_minutes = cfg_get(config, "long_audio.skip_retry_minutes", 60)
    skip_segment = bool(duration and duration >= max_segment_minutes * 60)
    skip_retry = bool(duration and duration >= max_retry_minutes * 60)
    return {
        "duration_sec": round(duration, 3) if duration else None,
        "duration_human": format_duration(duration),
        "skip_segment_quality": skip_segment,
        "skip_retry": skip_retry,
        "thresholds": {
            "skip_segment_quality_minutes": max_segment_minutes,
            "skip_retry_minutes": max_retry_minutes,
        },
        "reason": "long_audio" if (skip_segment or skip_retry) else "normal",
    }


def list_audio_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def transcript_output_paths(audio_path: Path, output_dir: Path) -> tuple[Path, Path]:
    base = safe_stem(audio_path.stem)
    return output_dir / f"{base}.txt", output_dir / f"{base}.json"


def transcript_state_path(audio_path: Path, output_dir: Path) -> Path:
    base = safe_stem(audio_path.stem)
    return output_dir / f"{base}.state.json"


def write_state(audio_path: Path, output_dir: Path, payload: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = transcript_state_path(audio_path, output_dir)
    state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return state_path


def inspect_output_state(audio_path: Path, output_dir: Path) -> tuple[bool, str, Path, Path]:
    txt_path, meta_path = transcript_output_paths(audio_path, output_dir)
    state_path = transcript_state_path(audio_path, output_dir)
    missing = []
    if not txt_path.exists():
        missing.append("txt")
    if not meta_path.exists():
        missing.append("json")
    if missing:
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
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
                    return False, f"stale running state (pid={pid}) with missing {', '.join(missing)}", txt_path, meta_path
        return False, f"missing {', '.join(missing)}", txt_path, meta_path

    audio_mtime = audio_path.stat().st_mtime
    output_mtime = min(txt_path.stat().st_mtime, meta_path.stat().st_mtime)
    if output_mtime + 1e-6 < audio_mtime:
        return False, "stale transcript older than audio", txt_path, meta_path
    return True, "up-to-date", txt_path, meta_path




def detect_volume_stats(audio_path: Path, ffmpeg: str) -> dict:
    cmd = [
        ffmpeg,
        "-i",
        str(audio_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        stderr = proc.stderr or ""
        mean_match = re.search(r"mean_volume:\s*(-?[0-9.]+) dB", stderr)
        max_match = re.search(r"max_volume:\s*(-?[0-9.]+) dB", stderr)
        return {
            "mean_volume_db": float(mean_match.group(1)) if mean_match else None,
            "max_volume_db": float(max_match.group(1)) if max_match else None,
        }
    except Exception:
        return {"mean_volume_db": None, "max_volume_db": None}


def build_audio_filter(volume_stats: dict, config: dict | None = None) -> tuple[str, dict]:
    config = config or {}
    mean_db = volume_stats.get("mean_volume_db")
    max_db = volume_stats.get("max_volume_db")
    gain_db = 0.0
    low_volume = False
    compressed = False
    compression_reason = ""

    severe = cfg_get(config, "volume_detection.low_volume_thresholds.severe", -34)
    high = cfg_get(config, "volume_detection.low_volume_thresholds.high", -30)
    medium = cfg_get(config, "volume_detection.low_volume_thresholds.medium", -26)
    light = cfg_get(config, "volume_detection.low_volume_thresholds.light", -22)
    dyn_mean = cfg_get(config, "volume_detection.dynamic_range_problem.mean_volume_lte", -26)
    dyn_max = cfg_get(config, "volume_detection.dynamic_range_problem.max_volume_gte", -3.0)
    max_target_peak_db = cfg_get(config, "volume_detection.max_target_peak_db", -1.5)
    base_filters = list(cfg_get(config, "preprocess.base_filters", []))

    if mean_db is not None:
        if mean_db <= severe:
            gain_db = cfg_get(config, "retry.strategies.low_volume.severe_gain_db", 10.0)
            low_volume = True
        elif mean_db <= high:
            gain_db = cfg_get(config, "retry.strategies.low_volume.severe_gain_db", 7.0)
            low_volume = True
        elif mean_db <= medium:
            gain_db = cfg_get(config, "retry.strategies.low_volume.medium_gain_db", 4.0)
            low_volume = True
        elif mean_db <= light:
            gain_db = 2.0

    dynamic_range_problem = False
    if mean_db is not None and max_db is not None:
        dynamic_range_problem = mean_db <= dyn_mean and max_db >= dyn_max

    filters = ["highpass=f=120", "lowpass=f=7000"]

    if dynamic_range_problem:
        filters.append(cfg_get(config, "retry.strategies.dynamic_range.compressor", "acompressor=threshold=-18dB:ratio=2.5:attack=5:release=120:makeup=0"))
        filters.append(cfg_get(config, "retry.strategies.dynamic_range.limiter", "alimiter=limit=-2dB"))
        compressed = True
        compression_reason = "wide dynamic range with low mean volume"
        if gain_db > 0:
            gain_db = min(gain_db, cfg_get(config, "retry.strategies.dynamic_range.gain_db", 3.0))

    if max_db is not None and gain_db > 0:
        headroom_limited_gain = max(0.0, max_target_peak_db - max_db)
        if compressed:
            headroom_limited_gain = max(headroom_limited_gain, 1.5)
        gain_db = min(gain_db, headroom_limited_gain)

    if gain_db >= 0.5:
        filters.append(f"volume={gain_db:.1f}dB")

    extra_filters = [x for x in base_filters if x not in {"highpass=f=120", "lowpass=f=7000"}]
    filters.extend(extra_filters)
    return ",".join(filters), {
        "detected_low_volume": low_volume,
        "applied_gain_db": round(gain_db, 1),
        "applied_compression": compressed,
        "compression_reason": compression_reason,
        "dynamic_range_problem": dynamic_range_problem,
    }


def preprocess_audio(audio_path: Path, work_dir: Path, enabled: bool = True, config: dict | None = None) -> tuple[Path, dict]:
    if not enabled:
        return audio_path, {"preprocessed": False}

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return audio_path, {"preprocessed": False, "reason": "ffmpeg not found"}

    config = config or {}
    volume_stats = detect_volume_stats(audio_path, ffmpeg)
    audio_filter, filter_meta = build_audio_filter(volume_stats, config=config)

    out_path = work_dir / f"{safe_stem(audio_path.stem)}.preprocessed.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-af",
        audio_filter,
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path, {
            "preprocessed": True,
            "path": str(out_path),
            "ffmpeg": cmd[0],
            "audio_filter": audio_filter,
            "sample_rate": 16000,
            "channels": 1,
            "volume_stats": volume_stats,
            **filter_meta,
        }
    except subprocess.CalledProcessError as exc:
        return audio_path, {
            "preprocessed": False,
            "reason": f"ffmpeg failed: {exc.returncode}",
            "volume_stats": volume_stats,
            **filter_meta,
        }


def transcribe_one(provider, audio_path: Path, config: dict | None = None) -> tuple[str, dict]:
    result = provider.transcribe(audio_path, runtime_config=config or {})
    return result.text, result.meta


def segment_audio_for_transcription(
    audio_path: Path,
    work_dir: Path,
    segment_minutes: float = 25.0,
    overlap_seconds: float = 1.0,
) -> list[dict]:
    ffmpeg = shutil.which("ffmpeg")
    duration = get_audio_duration(audio_path)
    if not ffmpeg or not duration or duration <= 0:
        return []

    segment_seconds = max(60.0, float(segment_minutes) * 60.0)
    overlap_seconds = max(0.0, float(overlap_seconds))
    step_seconds = max(30.0, segment_seconds - overlap_seconds)

    segments = []
    start = 0.0
    idx = 0
    while start < duration:
        seg_len = min(segment_seconds, duration - start)
        out_path = work_dir / f"{safe_stem(audio_path.stem)}.chunk{idx:03d}.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(audio_path),
            "-t",
            f"{seg_len:.3f}",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        segments.append({
            "index": idx,
            "start_sec": round(start, 3),
            "duration_sec": round(seg_len, 3),
            "path": out_path,
        })
        idx += 1
        start += step_seconds
    return segments


def merge_chunk_texts(chunks: list[dict]) -> str:
    merged: list[str] = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        merged.append(text)
    return "\n".join(merged).strip()


def transcribe_long_audio(
    provider,
    audio_path: Path,
    work_dir: Path,
    config: dict | None = None,
) -> tuple[str, dict]:
    config = config or {}
    segment_minutes = cfg_get(config, "long_audio.chunk_minutes", 25)
    overlap_seconds = cfg_get(config, "long_audio.chunk_overlap_seconds", 1)
    segments = segment_audio_for_transcription(
        audio_path,
        work_dir,
        segment_minutes=segment_minutes,
        overlap_seconds=overlap_seconds,
    )
    if not segments:
        raise RuntimeError("long-audio chunking unavailable (ffmpeg/ffprobe missing or duration invalid)")

    print(f"   long_audio_chunking: enabled chunks={len(segments)} chunk_minutes={segment_minutes}")
    chunk_results = []
    for seg in segments:
        seg_started = time.time()
        print(
            f"   chunk {seg['index'] + 1}/{len(segments)} "
            f"start={format_duration(seg['start_sec'])} len={format_duration(seg['duration_sec'])}"
        )
        text, provider_meta = transcribe_one(provider, seg["path"], config=config)
        quality = estimate_transcript_quality(text, config=config)
        chunk_results.append({
            "index": seg["index"],
            "start_sec": seg["start_sec"],
            "duration_sec": seg["duration_sec"],
            "path": str(seg["path"]),
            "chars": len(text),
            "quality": quality,
            "elapsed_sec": round(time.time() - seg_started, 3),
            "provider": provider_meta,
            "text": text,
        })
        print(
            f"   chunk_ok {seg['index'] + 1}/{len(segments)} chars={len(text)} "
            f"quality={quality.get('quality_score')} elapsed={format_duration(time.time() - seg_started)}"
        )

    return merge_chunk_texts(chunk_results), {
        "enabled": True,
        "segment_minutes": segment_minutes,
        "overlap_seconds": overlap_seconds,
        "chunks": [
            {k: v for k, v in chunk.items() if k != "text"}
            for chunk in chunk_results
        ],
    }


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


def slice_audio_windows(audio_path: Path, work_dir: Path, window_sec: float = 18.0, hop_sec: float = 12.0, min_segment_sec: float = 6.0) -> list[dict]:
    ffmpeg = shutil.which("ffmpeg")
    duration = get_audio_duration(audio_path)
    if not ffmpeg or not duration or duration <= 0:
        return []

    if duration <= window_sec:
        return []

    segments = []
    total = max(1, int(math.ceil(max(duration - window_sec, 0) / hop_sec)) + 1)
    for idx in range(total):
        start = round(idx * hop_sec, 3)
        if start >= duration:
            break
        seg_len = min(window_sec, max(duration - start, 0))
        if seg_len < min_segment_sec:
            break
        out_path = work_dir / f"{safe_stem(audio_path.stem)}.seg{idx:03d}.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{start}",
            "-i",
            str(audio_path),
            "-t",
            f"{seg_len}",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            segments.append({
                "index": idx,
                "start_sec": start,
                "duration_sec": round(seg_len, 3),
                "path": out_path,
            })
        except subprocess.CalledProcessError:
            continue
    return segments


def estimate_transcript_quality(text: str, config: dict | None = None) -> dict:
    stripped = text.strip()
    if not stripped:
        return {
            "quality_score": 0.0,
            "retry_needed": True,
            "reason": "empty",
            "bad_patterns": ["empty"],
        }

    bad_patterns = []
    score = 100.0
    lines = [x.strip() for x in re.split(r"[\n。！？!?]", stripped) if x.strip()]
    cn_chars = re.findall(r"[\u4e00-\u9fff]", stripped)
    cn_ratio = len(cn_chars) / max(len(stripped), 1)
    if cn_ratio < 0.45:
        score -= 18
        bad_patterns.append("low_chinese_ratio")
    if len(lines) >= 1:
        weird_short = sum(1 for x in lines if len(re.sub(r"\s+", "", x)) <= 4)
        if weird_short / max(len(lines), 1) >= 0.25:
            score -= 10
            bad_patterns.append("too_many_short_fragments")
    for pat in [
        "不存在这种没有能", "讲写的时候", "演示定", "那个其只是", "四大名墓", "半笔说",
        "COOUATERCO", "劳动条件", "定止性地止性", "复业掉"
    ]:
        if pat in stripped:
            score -= 8
            bad_patterns.append(pat)
    if re.search(r"(.{1,3})\1{2,}", stripped):
        score -= 12
        bad_patterns.append("repeated_chunks")
    if len(re.findall(r"[A-Za-z]{3,}", stripped)) >= 3:
        score -= 8
        bad_patterns.append("many_alpha_runs")
    if len(re.findall(r"\d", stripped)) >= 12:
        score -= 5
        bad_patterns.append("many_digits")

    config = config or {}
    score = max(0.0, round(score, 2))
    retry_threshold = cfg_get(config, "retry.quality_score_threshold", 72)
    min_text_length = cfg_get(config, "retry.min_text_length", 20)
    retry_needed = score < retry_threshold and len(stripped) >= min_text_length
    return {
        "quality_score": score,
        "retry_needed": retry_needed,
        "reason": "needs_retry" if retry_needed else "ok",
        "bad_patterns": bad_patterns[:12],
        "thresholds": {
            "retry_quality_score_threshold": retry_threshold,
            "min_text_length": min_text_length,
        },
    }


def analyze_segment_quality(provider, audio_path: Path, work_dir: Path, config: dict | None = None) -> dict:
    config = config or {}
    window_sec = cfg_get(config, "segment_quality.window_sec", 18.0)
    hop_sec = cfg_get(config, "segment_quality.hop_sec", 12.0)
    min_segment_sec = cfg_get(config, "segment_quality.min_segment_sec", 6.0)
    bad_segment_score_lt = cfg_get(config, "segment_quality.retry_recommended.bad_segment_score_lt", 65)
    bad_context_score_lt = cfg_get(config, "segment_quality.retry_recommended.bad_context_score_lt", 70)
    min_contextual_low_segments = cfg_get(config, "segment_quality.retry_recommended.min_contextual_low_segments", 2)
    avg_segment_quality_lt = cfg_get(config, "segment_quality.retry_recommended.avg_segment_quality_lt", 72)
    avg_context_quality_lt = cfg_get(config, "segment_quality.retry_recommended.avg_context_quality_lt", 74)
    segments = slice_audio_windows(audio_path, work_dir, window_sec=window_sec, hop_sec=hop_sec, min_segment_sec=min_segment_sec)
    if not segments:
        return {
            "enabled": False,
            "reason": "audio too short or ffmpeg/ffprobe unavailable",
            "window_sec": window_sec,
            "hop_sec": hop_sec,
            "segments": [],
        }

    analyzed = []
    for seg in segments:
        try:
            seg_text, seg_provider_meta = transcribe_one(provider, seg["path"], config=config)
            seg_quality = estimate_transcript_quality(seg_text, config=config)
            analyzed.append({
                "index": seg["index"],
                "start_sec": seg["start_sec"],
                "duration_sec": seg["duration_sec"],
                "chars": len(seg_text),
                "text_preview": seg_text[:80].replace("\n", " "),
                "quality": seg_quality,
                "provider": seg_provider_meta,
            })
        except Exception as exc:
            analyzed.append({
                "index": seg["index"],
                "start_sec": seg["start_sec"],
                "duration_sec": seg["duration_sec"],
                "chars": 0,
                "error": str(exc),
                "quality": {
                    "quality_score": 0.0,
                    "retry_needed": True,
                    "reason": "segment_transcribe_failed",
                    "bad_patterns": ["segment_transcribe_failed"],
                },
            })

    contextual_low_segments = []
    for i, seg in enumerate(analyzed):
        own = seg["quality"].get("quality_score", 0)
        neighbor_scores = [own]
        if i > 0:
            neighbor_scores.append(analyzed[i - 1]["quality"].get("quality_score", 0))
        if i + 1 < len(analyzed):
            neighbor_scores.append(analyzed[i + 1]["quality"].get("quality_score", 0))
        context_score = round(sum(neighbor_scores) / max(len(neighbor_scores), 1), 2)
        seg["context_quality_score"] = context_score
        seg["looks_incomplete_only"] = own < avg_segment_quality_lt <= context_score
        if own < bad_segment_score_lt and context_score < bad_context_score_lt:
            contextual_low_segments.append(seg["index"])

    avg_score = round(
        sum(x["quality"].get("quality_score", 0) for x in analyzed) / max(len(analyzed), 1), 2
    )
    avg_context = round(
        sum(x.get("context_quality_score", 0) for x in analyzed) / max(len(analyzed), 1), 2
    )
    return {
        "enabled": True,
        "window_sec": window_sec,
        "hop_sec": hop_sec,
        "segments": analyzed,
        "avg_segment_quality": avg_score,
        "avg_context_quality": avg_context,
        "contextual_low_segments": contextual_low_segments,
        "retry_recommended": len(contextual_low_segments) >= min_contextual_low_segments or (avg_score < avg_segment_quality_lt and avg_context < avg_context_quality_lt),
        "thresholds": {
            "bad_segment_score_lt": bad_segment_score_lt,
            "bad_context_score_lt": bad_context_score_lt,
            "min_contextual_low_segments": min_contextual_low_segments,
            "avg_segment_quality_lt": avg_segment_quality_lt,
            "avg_context_quality_lt": avg_context_quality_lt,
        },
    }


def preprocess_audio_retry(audio_path: Path, work_dir: Path, base_meta: dict, config: dict | None = None) -> tuple[Path, dict]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return audio_path, {"retry_preprocessed": False, "reason": "ffmpeg not found"}

    config = config or {}
    volume_stats = base_meta.get("volume_stats", {}) if base_meta else {}
    mean_db = volume_stats.get("mean_volume_db")
    max_db = volume_stats.get("max_volume_db")
    dynamic_range_problem = bool(base_meta.get("dynamic_range_problem"))
    severe_gain_db = cfg_get(config, "retry.strategies.low_volume.severe_gain_db", 7.0)
    medium_gain_db = cfg_get(config, "retry.strategies.low_volume.medium_gain_db", 4.0)
    default_gain_db = cfg_get(config, "retry.strategies.low_volume.default_gain_db", 5.0)
    dyn_mean = cfg_get(config, "volume_detection.dynamic_range_problem.mean_volume_lte", -26)
    dyn_max = cfg_get(config, "volume_detection.dynamic_range_problem.max_volume_gte", -3.0)
    dyn_gain_db = cfg_get(config, "retry.strategies.dynamic_range.gain_db", 2.5)
    dyn_compressor = cfg_get(config, "retry.strategies.dynamic_range.compressor", "acompressor=threshold=-22dB:ratio=3.5:attack=3:release=140:makeup=2")
    dyn_limiter = cfg_get(config, "retry.strategies.dynamic_range.limiter", "alimiter=limit=-2dB")
    dyn_loudnorm = cfg_get(config, "retry.strategies.dynamic_range.loudnorm", "loudnorm=I=-16:TP=-1.5:LRA=9")

    filters = ["highpass=f=120", "lowpass=f=7000"]
    strategy = "retry-gain"
    gain_db = default_gain_db

    if dynamic_range_problem or (mean_db is not None and max_db is not None and mean_db <= dyn_mean and max_db >= dyn_max):
        filters.extend([
            dyn_compressor,
            dyn_limiter,
        ])
        strategy = "retry-compress-then-gain"
        gain_db = dyn_gain_db
    elif mean_db is not None and mean_db <= -32:
        gain_db = severe_gain_db
    elif mean_db is not None and mean_db <= -27:
        gain_db = medium_gain_db

    filters.append(f"volume={gain_db:.1f}dB")
    filters.append(dyn_loudnorm)
    filters.append("silenceremove=stop_periods=-1:stop_duration=0.8:stop_threshold=-45dB")
    audio_filter = ",".join(filters)

    out_path = work_dir / f"{safe_stem(audio_path.stem)}.retry.wav"
    cmd = [ffmpeg, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-af", audio_filter, str(out_path)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path, {
            "retry_preprocessed": True,
            "retry_strategy": strategy,
            "retry_audio_filter": audio_filter,
            "retry_gain_db": round(gain_db, 1),
            "retry_dynamic_range_problem": dynamic_range_problem,
        }
    except subprocess.CalledProcessError as exc:
        return audio_path, {
            "retry_preprocessed": False,
            "reason": f"ffmpeg retry failed: {exc.returncode}",
            "retry_strategy": strategy,
        }


def build_decision_summary(
    quality_meta: dict,
    segment_quality: dict,
    selected_pass: str,
    retry_meta: dict | None = None,
    min_retry_improvement: float = 3,
) -> dict:
    retry_meta = retry_meta or {}
    retry_quality = retry_meta.get("retry_quality") or {}
    retry_preprocess = retry_meta.get("retry_preprocess") or {}

    retry_triggered_by = []
    if quality_meta.get("reason") == "needs_retry":
        retry_triggered_by.append("quality_score")
    elif quality_meta.get("reason") == "needs_retry_by_segment_context":
        retry_triggered_by.append("segment_context")
    if segment_quality.get("retry_recommended") and "segment_context" not in retry_triggered_by:
        retry_triggered_by.append("segment_context")

    final_score = float(quality_meta.get("quality_score", 0) or 0)
    confidence_band = "low"
    if final_score >= 82:
        confidence_band = "high"
    elif final_score >= 68:
        confidence_band = "medium"

    review_priority = "low"
    if selected_pass == "retry":
        review_priority = "medium"
    if quality_meta.get("retry_needed") and selected_pass == "first":
        review_priority = "medium"
    if final_score < 68:
        review_priority = "high"

    retry_not_adopted_because = "not_triggered"
    if retry_triggered_by and selected_pass == "first":
        if not retry_preprocess.get("retry_preprocessed"):
            retry_not_adopted_because = "retry_preprocess_unavailable"
        elif not retry_quality:
            retry_not_adopted_because = "retry_quality_missing"
        else:
            retry_score = float(retry_quality.get("quality_score", 0) or 0)
            if retry_score >= final_score + min_retry_improvement:
                retry_not_adopted_because = "retry_selected"
            elif retry_score > final_score:
                retry_not_adopted_because = "improvement_lt_min_retry_improvement"
            else:
                retry_not_adopted_because = "retry_not_better"
    elif selected_pass == "retry":
        retry_not_adopted_because = "retry_selected"

    return {
        "final_choice": selected_pass,
        "retry_triggered_by": retry_triggered_by,
        "retry_not_adopted_because": retry_not_adopted_because,
        "confidence_band": confidence_band,
        "review_priority": review_priority,
    }


def write_outputs(audio_path: Path, text: str, output_dir: Path, meta_extra: dict | None = None) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = safe_stem(audio_path.stem)
    txt_path = output_dir / f"{base}.txt"
    meta_path = output_dir / f"{base}.json"

    txt_path.write_text(text + "\n", encoding="utf-8")
    meta = {
        "source": str(audio_path),
        "generatedAt": datetime.now().isoformat(timespec="seconds"),
        "engine": "FunASR+SenseVoiceSmall",
        "language": "zh",
        "chars": len(text),
        "empty": len(text.strip()) == 0,
    }
    if meta_extra:
        meta.update(meta_extra)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return txt_path, meta_path


def main() -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description="Batch transcribe diary audio files with FunASR SenseVoice.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--input-file", default="", help="Process one exact audio file instead of scanning the input dir")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--limit", type=int, default=0, help="Process at most N files (0 = all)")
    parser.add_argument("--match", default="", help="Only process files whose names contain this substring")
    parser.add_argument("--force", action="store_true", help="Re-transcribe even if output txt already exists")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable ffmpeg preprocessing")
    parser.add_argument("--no-retry", action="store_true", help="Disable retry preprocess / second-pass selection")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config")
    args = parser.parse_args()

    runtime_config = load_runtime_config(Path(args.config).expanduser())

    input_dir = Path(args.input_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    model_dir = Path(args.model_dir).expanduser()

    agent_config = build_diary_agent_config(runtime_config)
    provider_cfg = agent_config.providers.get(agent_config.asr_provider)
    if provider_cfg and not provider_cfg.options.get("model_dir"):
        provider_cfg.options["model_dir"] = str(model_dir)

    effective_model_dir = Path(str((provider_cfg.options.get("model_dir") if provider_cfg else model_dir) or model_dir)).expanduser()
    if not effective_model_dir.exists():
        print(f"ERROR: model dir not found: {effective_model_dir}", file=sys.stderr)
        return 2

    if args.input_file:
        input_file = Path(args.input_file).expanduser()
        if not input_file.exists():
            print(f"ERROR: input file not found: {input_file}", file=sys.stderr)
            return 2
        if not input_file.is_file() or input_file.suffix.lower() not in AUDIO_EXTS:
            print(f"ERROR: input file is not a supported audio file: {input_file}", file=sys.stderr)
            return 2
        audio_files = [input_file]
    else:
        if not input_dir.exists():
            print(f"ERROR: input dir not found: {input_dir}", file=sys.stderr)
            return 2
        audio_files = list_audio_files(input_dir)
        if args.match:
            audio_files = [p for p in audio_files if args.match in p.name]
        if args.limit > 0:
            audio_files = audio_files[: args.limit]

    if not audio_files:
        print("No matching audio files found.")
        return 0

    print(f"Found {len(audio_files)} audio file(s).")
    for p in audio_files:
        print(f" - {p.name}")

    completed = 0
    skipped = 0
    failed = 0
    work_items: list[tuple[Path, str]] = []

    for audio_path in audio_files:
        is_current, reason, txt_path, meta_path = inspect_output_state(audio_path, output_dir)
        if not args.force and is_current:
            print(f"SKIP {audio_path.name} -> {txt_path.name} / {meta_path.name} ({reason})")
            skipped += 1
            continue
        queue_reason = "force=true" if args.force else reason
        work_items.append((audio_path, queue_reason))

    print(f"PRECHECK pending={len(work_items)} skipped={skipped} output_dir={output_dir}")

    if args.dry_run:
        return 0

    if not work_items:
        print(f"DONE completed={completed} skipped={skipped} failed={failed} output_dir={output_dir}")
        return 0

    asr_provider = resolve_asr_provider(agent_config)

    for audio_path, queue_reason in work_items:
        file_started_at = time.time()
        started_iso = datetime.now().isoformat(timespec="seconds")
        print(f"TRANSCRIBE {audio_path.name} ...")
        print(f"   queue_reason: {queue_reason}")
        print(f"   started_at: {started_iso}")
        state_path = write_state(audio_path, output_dir, {
            "status": "running",
            "source": str(audio_path),
            "queue_reason": queue_reason,
            "started_at": started_iso,
            "pid": __import__('os').getpid(),
        })
        print(f"   state: {state_path.name}")
        try:
            with tempfile.TemporaryDirectory(prefix="diary-asr-") as td:
                work_dir = Path(td)
                heavy_step_policy = should_skip_heavy_steps(audio_path, config=runtime_config)
                if heavy_step_policy.get("duration_sec") is not None:
                    print(
                        f"   audio_duration: {heavy_step_policy.get('duration_human')} "
                        f"(skip_segment_quality={heavy_step_policy.get('skip_segment_quality')}, "
                        f"skip_retry={heavy_step_policy.get('skip_retry')})"
                    )
                input_path, prep_meta = preprocess_audio(audio_path, work_dir, enabled=not args.no_preprocess, config=runtime_config)
                if prep_meta.get("preprocessed"):
                    print(f"   preprocessed -> {input_path.name}")

                long_audio_chunk_threshold_minutes = cfg_get(runtime_config, "long_audio.chunk_threshold_minutes", 90)
                use_chunked_transcription = bool(
                    heavy_step_policy.get("duration_sec")
                    and heavy_step_policy["duration_sec"] >= long_audio_chunk_threshold_minutes * 60
                )
                chunking_meta = {"enabled": False}
                if use_chunked_transcription:
                    text, chunking_meta = transcribe_long_audio(asr_provider, input_path, work_dir, config=runtime_config)
                else:
                    text, provider_meta = transcribe_one(asr_provider, input_path, config=runtime_config)
                quality_meta = estimate_transcript_quality(text, config=runtime_config)

                if args.no_retry or use_chunked_transcription or heavy_step_policy.get("skip_segment_quality"):
                    segment_quality = {
                        "enabled": False,
                        "reason": "disabled_by_flag" if args.no_retry else ("skipped_for_long_audio_chunking" if use_chunked_transcription else "skipped_for_long_audio"),
                        "duration_sec": heavy_step_policy.get("duration_sec"),
                        "duration_human": heavy_step_policy.get("duration_human"),
                        "thresholds": heavy_step_policy.get("thresholds"),
                        "segments": [],
                    }
                else:
                    segment_quality = analyze_segment_quality(asr_provider, input_path, work_dir, config=runtime_config)
                retry_meta = {}
                selected_pass = "first"
                retry_needed = False if args.no_retry else quality_meta.get("retry_needed")
                min_retry_improvement = cfg_get(runtime_config, "retry.min_retry_improvement", 3)
                if (not args.no_retry) and segment_quality.get("enabled") and segment_quality.get("retry_recommended"):
                    retry_needed = True
                    quality_meta = {
                        **quality_meta,
                        "retry_needed": True,
                        "reason": "needs_retry_by_segment_context" if quality_meta.get("reason") == "ok" else quality_meta.get("reason"),
                    }
                if args.no_retry:
                    retry_meta = {
                        "retry_preprocess": {
                            "retry_preprocessed": False,
                            "reason": "disabled_by_flag",
                        }
                    }
                elif use_chunked_transcription and retry_needed:
                    retry_meta = {
                        "retry_preprocess": {
                            "retry_preprocessed": False,
                            "reason": "disabled_for_chunked_long_audio",
                            "duration_sec": heavy_step_policy.get("duration_sec"),
                            "duration_human": heavy_step_policy.get("duration_human"),
                            "thresholds": heavy_step_policy.get("thresholds"),
                        }
                    }
                elif heavy_step_policy.get("skip_retry") and retry_needed:
                    retry_meta = {
                        "retry_preprocess": {
                            "retry_preprocessed": False,
                            "reason": "skipped_for_long_audio",
                            "duration_sec": heavy_step_policy.get("duration_sec"),
                            "duration_human": heavy_step_policy.get("duration_human"),
                            "thresholds": heavy_step_policy.get("thresholds"),
                        }
                    }
                elif retry_needed:
                    retry_path, retry_prep_meta = preprocess_audio_retry(audio_path, work_dir, prep_meta, config=runtime_config)
                    retry_meta = {"retry_preprocess": retry_prep_meta}
                    if retry_prep_meta.get("retry_preprocessed"):
                        print(f"   retry preprocess -> {retry_path.name} ({retry_prep_meta.get('retry_strategy')})")
                        retry_text, retry_provider_meta = transcribe_one(asr_provider, retry_path, config=runtime_config)
                        retry_quality = estimate_transcript_quality(retry_text, config=runtime_config)
                        retry_meta["retry_quality"] = retry_quality
                        if retry_quality.get("quality_score", 0) >= quality_meta.get("quality_score", 0) + min_retry_improvement:
                            text = retry_text
                            quality_meta = retry_quality
                            selected_pass = "retry"
                decision_summary = build_decision_summary(
                    quality_meta=quality_meta,
                    segment_quality=segment_quality,
                    selected_pass=selected_pass,
                    retry_meta=retry_meta,
                    min_retry_improvement=min_retry_improvement,
                )
                if use_chunked_transcription:
                    provider_meta = {
                        "provider": agent_config.asr_provider,
                        "provider_kind": provider_cfg.kind if provider_cfg else "unknown",
                        "model_dir": str(effective_model_dir),
                    }
                meta_extra = {
                    "provider": provider_meta,
                    "preprocess": prep_meta,
                    "quality": quality_meta,
                    "segment_quality": segment_quality,
                    "selected_pass": selected_pass,
                    "decision_summary": decision_summary,
                    "runtime": {
                        "started_at": started_iso,
                        "ended_at": datetime.now().isoformat(timespec="seconds"),
                        "elapsed_sec": round(time.time() - file_started_at, 3),
                        "elapsed_human": format_duration(time.time() - file_started_at),
                    },
                    "long_audio_policy": heavy_step_policy,
                    "chunking": chunking_meta,
                    **retry_meta,
                }
            out_txt, out_meta = write_outputs(audio_path, text, output_dir, meta_extra=meta_extra)
            preview = text[:120].replace("\n", " ")
            elapsed = time.time() - file_started_at
            write_state(audio_path, output_dir, {
                "status": "ok",
                "source": str(audio_path),
                "started_at": started_iso,
                "ended_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_sec": round(elapsed, 3),
                "txt": str(out_txt),
                "json": str(out_meta),
                "chars": len(text),
                "selected_pass": selected_pass,
                "quality_score": quality_meta.get("quality_score"),
            })
            print(f"OK {audio_path.name} -> {out_txt.name} ({len(text)} chars)")
            print(f"   selected_pass: {selected_pass} quality={quality_meta.get('quality_score')}")
            print(f"   elapsed: {format_duration(elapsed)} ({elapsed:.1f}s)")
            print(f"   preview: {preview}")
            print(f"   meta: {out_meta.name}")
            completed += 1
        except Exception as exc:
            elapsed = time.time() - file_started_at
            tb = traceback.format_exc()
            write_state(audio_path, output_dir, {
                "status": "failed",
                "source": str(audio_path),
                "started_at": started_iso,
                "ended_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_sec": round(elapsed, 3),
                "error": str(exc),
                "traceback": tb,
            })
            print(f"FAIL {audio_path.name}: {exc}", file=sys.stderr)
            print(f"   elapsed_before_fail: {format_duration(elapsed)} ({elapsed:.1f}s)", file=sys.stderr)
            print(tb, file=sys.stderr)
            failed += 1

    print(f"DONE completed={completed} skipped={skipped} failed={failed} output_dir={output_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
