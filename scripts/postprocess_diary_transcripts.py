#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

DEFAULT_INPUT_DIR = Path(os.getenv("DIARY_AGENT_TRANSCRIPTS_ROOT", str(Path.home() / "daily" / "record" / "transcripts")))
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "cleaned"

FILLER_PATTERNS = [
    r"^嗯+$", r"^啊+$", r"^哦+$", r"^诶+$", r"^哎+$", r"^哈+$", r"^额+$", r"^呃+$",
    r"^\.。+$", r"^😊+$", r"^😡+$", r"^😔+$", r"^🎼+$",
]
SCENE_RULES = {
    "课堂/实验": ["实验", "老师", "上课", "同学", "作业", "按钮", "程序", "接线", "老师讲", "课堂"],
    "宿舍/闲聊": ["寝室", "室友", "睡觉", "打游戏", "外放", "视频", "床上", "宿舍"],
    "出行/吃饭": ["豆浆", "豆包", "排队", "食堂", "买", "路上", "下雨", "吃饭", "外卖"],
    "游戏/网络": ["游戏", "上号", "账号", "洛克王国", "QQ", "微信", "开团", "网课"],
}
STOPWORDS = {
    "我们", "你们", "不是", "就是", "然后", "这个", "那个", "今天", "昨天", "真的", "有点", "一个", "一下", "可以", "没有",
    "对吧", "是吧", "对啊", "的话", "然后呢", "我操", "好了", "一下啊", "看到没有", "知道吧", "这种", "那个时候"
}
LOW_VALUE_PHRASES = {
    "对对对", "嗯嗯嗯", "ok", "okay", "go go go", "欢迎现在", "谢谢", "好的", "可以", "就是", "不是", "没有", "我看一下",
    "真的假的", "没关系", "知道吧", "看到没有", "对不对", "是吧", "对啊", "然后呢"
}
NOISY_SUBSTRINGS = [
    "😊", "😔", "🎼", "🤧", "😀",
    "我操", "卧槽", "go go go", "ok啊", "OK啊", "没毛病", "真的假的", "开外挂",
]
CLASSROOM_HINTS = ["老师", "上课", "实验", "程序", "按钮", "接线", "课堂", "同学", "作业", "讲解", "模型", "MATLAB", "PLC"]
DORM_HINTS = ["寝室", "室友", "床上", "睡觉", "外放", "打游戏", "视频", "宿舍"]
DAILY_HINTS = ["下雨", "吃饭", "外卖", "路上", "中午", "早上", "下午", "晚上"]

CORRECTION_RULES = [
    ('四大名墓', '四大名著'),
    ('刘老师', '留老师'),
]


def apply_high_confidence_corrections(text: str) -> str:
    out = text
    for bad, good in CORRECTION_RULES:
        out = out.replace(bad, good)
    return out


def split_sentences(text: str) -> list[str]:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"(?<=[。！？!?])|\n+", text)
    return [p.strip(" \n") for p in parts if p.strip()]


def is_low_value(line: str) -> bool:
    compact = re.sub(r"[，,。.!！？?、~…\-\s]+", "", line)
    compact_lower = compact.lower()
    if len(compact) <= 2:
        return True
    if compact_lower in LOW_VALUE_PHRASES:
        return True
    if any(re.fullmatch(pat, compact) for pat in FILLER_PATTERNS):
        return True
    if sum(1 for s in NOISY_SUBSTRINGS if s in line) >= 1 and len(compact) < 18:
        return True
    uniq = len(set(compact))
    if len(compact) >= 6 and uniq <= 2:
        return True
    if len(compact) <= 6 and any(token in compact for token in ["嗯", "啊", "哦", "诶", "哎"]):
        return True
    # overly broken ASR-like fragments with too many function words and too little content
    weak_tokens = ["这个", "那个", "就是", "不是", "然后", "可以", "没有", "一下"]
    weak_count = sum(1 for t in weak_tokens if t in line)
    if weak_count >= 3 and len(compact) < 20:
        return True
    return False


def clean_lines(lines: list[str]) -> tuple[list[str], list[str]]:
    kept, dropped = [], []
    for line in lines:
        line = re.sub(r"[ ]{2,}", " ", line).strip()
        line = apply_high_confidence_corrections(line)
        if not line:
            continue
        if is_low_value(line):
            dropped.append(line)
            continue
        kept.append(line)
    return kept, dropped


def detect_scene(lines: list[str]) -> list[str]:
    joined = "\n".join(lines)
    hits = []
    for name, kws in SCENE_RULES.items():
        if any(kw in joined for kw in kws):
            hits.append(name)
    return hits or ["未分类"]


def extract_keywords(lines: list[str], limit: int = 12) -> list[str]:
    text = "\n".join(lines)
    words = re.findall(r"[\u4e00-\u9fff]{2,8}", text)
    banned_substrings = ["对吧", "是吧", "对啊", "的话", "然后", "看到没有", "知道吧", "我操", "好了", "一下"]
    counts = Counter(
        w for w in words
        if w not in STOPWORDS
        and len(w) >= 2
        and not any(bs in w for bs in banned_substrings)
        and not any(noisy in w for noisy in ["这个", "那个", "就是", "不是", "对吧", "是吧", "对啊"])
    )
    return [w for w, _ in counts.most_common(limit)]


def pick_high_signal_lines(lines: list[str], limit: int = 6) -> list[str]:
    scored: list[tuple[int, str]] = []
    for line in lines:
        score = 0
        compact = re.sub(r"\s+", "", line)
        if 10 <= len(line) <= 60:
            score += 3
        elif len(line) <= 100:
            score += 1
        if any(ch in line for ch in CLASSROOM_HINTS):
            score += 4
        if any(ch in line for ch in DORM_HINTS):
            score += 4
        if any(ch in line for ch in DAILY_HINTS):
            score += 3
        if line.count("，") + line.count("。") >= 1:
            score += 1
        if any(p in line for p in ["对吧", "是吧", "对啊", "嗯", "啊", "然后呢", "看到没有", "知道吧"]):
            score -= 3
        if any(s in line for s in NOISY_SUBSTRINGS):
            score -= 4
        if len(set(compact)) <= max(2, len(compact) // 6):
            score -= 3
        # reward lines that look like concrete events or instructions
        if any(x in line for x in ["老师", "实验台", "电源", "作业", "外卖", "拍照", "上课", "寝室", "室友", "校园网", "考研", "老师说"]):
            score += 3
        scored.append((score, line))
    scored.sort(key=lambda x: (-x[0], lines.index(x[1])))
    picked = []
    for score, line in scored:
        if score < 2:
            continue
        if line not in picked:
            picked.append(line)
        if len(picked) >= limit:
            break
    return picked


def build_summary(lines: list[str], scenes: list[str]) -> str:
    highlights = pick_high_signal_lines(lines, limit=3)
    first = "；".join(highlights)[:180]
    scene_text = "、".join(scenes)
    return f"这份录音主要包含：{scene_text}。内容提要：{first}" if first else f"这份录音主要包含：{scene_text}。"


def process_one(txt_path: Path, output_dir: Path) -> tuple[Path, Path]:
    raw = txt_path.read_text(encoding="utf-8", errors="ignore")
    source_meta_path = txt_path.with_suffix('.json')
    try:
        source_meta = json.loads(source_meta_path.read_text(encoding='utf-8')) if source_meta_path.exists() else {}
    except Exception:
        source_meta = {}
    if 'preprocess' not in source_meta:
        alt_meta_path = txt_path.parent / f"{txt_path.stem}.json"
        try:
            alt_meta = json.loads(alt_meta_path.read_text(encoding='utf-8')) if alt_meta_path.exists() else {}
        except Exception:
            alt_meta = {}
        if alt_meta.get('preprocess'):
            source_meta = alt_meta
    lines = split_sentences(raw)
    kept, dropped = clean_lines(lines)
    scenes = detect_scene(kept)
    keywords = extract_keywords(kept)
    highlights = pick_high_signal_lines(kept)
    summary = build_summary(kept, scenes)
    is_empty_transcript = len(raw.strip()) == 0
    low_information = len(kept) <= 1 or sum(len(x) for x in kept) < 80

    output_dir.mkdir(parents=True, exist_ok=True)
    base = txt_path.stem
    cleaned_txt = output_dir / f"{base}.cleaned.txt"
    cleaned_json = output_dir / f"{base}.cleaned.json"

    cleaned_txt.write_text(
        "# 摘要\n"
        + summary
        + "\n\n# 质量标记\n- "
        + ("空转写" if is_empty_transcript else "非空转写")
        + "\n- "
        + ("低信息密度" if low_information else "正常")
        + "\n\n# 场景标签\n- "
        + "\n- ".join(scenes)
        + "\n\n# 关键词\n- "
        + ("\n- ".join(keywords) if keywords else "（无）")
        + "\n\n# 高信息片段\n- "
        + ("\n- ".join(highlights) if highlights else "（无）")
        + "\n\n# 清洗后正文\n"
        + ("\n".join(kept) if kept else "（清洗后无正文）")
        + "\n",
        encoding="utf-8",
    )

    meta = {
        "source_txt": str(txt_path),
        "source_meta": source_meta,
        "summary": summary,
        "scenes": scenes,
        "keywords": keywords,
        "highlights": highlights,
        "raw_segments": len(lines),
        "kept_segments": len(kept),
        "dropped_segments": len(dropped),
        "dropped_examples": dropped[:20],
        "low_confidence_audio": bool(source_meta.get('preprocess', {}).get('detected_low_volume')),
        "is_empty_transcript": is_empty_transcript,
        "low_information": low_information,
        "quality_flags": [
            *(["empty_transcript"] if is_empty_transcript else []),
            *(["low_information"] if low_information else []),
        ],
    }
    cleaned_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cleaned_txt, cleaned_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and structure diary transcript txt files.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--match", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    files = sorted(p for p in input_dir.glob("*.txt") if p.is_file() and not p.name.endswith(".cleaned.txt"))
    if args.match:
        files = [p for p in files if args.match in p.name]
    if args.limit > 0:
        files = files[: args.limit]

    if not files:
        print("No matching transcript txt files found.")
        return 0

    print(f"Found {len(files)} transcript file(s).")
    for p in files:
        print(f"PROCESS {p.name} ...")
        out_txt, out_json = process_one(p, output_dir)
        print(f"OK {out_txt.name} / {out_json.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
