from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diary_types import DiaryAgentConfig, ProviderConfig, SummaryResult, TranscriptResult


class ProviderError(RuntimeError):
    pass


@dataclass
class ASRProvider:
    config: ProviderConfig

    def transcribe(self, audio_path: Path, runtime_options: dict[str, Any] | None = None) -> TranscriptResult:
        raise NotImplementedError


@dataclass
class SummaryProvider:
    config: ProviderConfig

    def summarize(self, *, day_str: str, summary_lines: list[str], snippets: list[str], tags: dict[str, Any] | None = None) -> SummaryResult:
        raise NotImplementedError


class FunASRLocalProvider(ASRProvider):
    def load_model(self):
        from funasr import AutoModel

        model_dir = self.config.options.get("model_dir")
        if not model_dir:
            raise ProviderError("funasr_local provider missing model_dir")
        vad_model = self.config.options.get("vad_model_dir") or "fsmn-vad"
        vad_kwargs = self.config.options.get("vad_kwargs") or {"max_single_segment_time": 30000}
        device = self.config.options.get("device") or "cpu"
        return AutoModel(
            model=str(model_dir),
            vad_model=str(vad_model),
            vad_kwargs=vad_kwargs,
            device=device,
            disable_update=True,
        )

    def transcribe(self, audio_path: Path, runtime_options: dict[str, Any] | None = None) -> TranscriptResult:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        runtime_options = runtime_options or {}
        model = runtime_options.get("model")
        if model is None:
            model = self.load_model()
        language = runtime_options.get("language") or self.config.options.get("language") or "zh"
        batch_size_s = runtime_options.get("batch_size_s") or self.config.options.get("batch_size_s") or 60
        merge_vad = runtime_options.get("merge_vad") if "merge_vad" in runtime_options else self.config.options.get("merge_vad", True)
        merge_length_s = runtime_options.get("merge_length_s") or self.config.options.get("merge_length_s") or 15
        res = model.generate(
            input=str(audio_path),
            cache={},
            language=language,
            use_itn=True,
            batch_size_s=batch_size_s,
            merge_vad=merge_vad,
            merge_length_s=merge_length_s,
        )
        text = rich_transcription_postprocess(res[0]["text"]).strip()
        return TranscriptResult(text=text, meta={"provider": self.config.name, "kind": self.config.kind})


class OpenAICompatProvider(ASRProvider):
    def transcribe(self, audio_path: Path, runtime_options: dict[str, Any] | None = None) -> TranscriptResult:
        raise ProviderError(
            "openai_compat provider is not wired for ASR yet; "
            "keep using funasr_local for now and reserve openai_compat for future summary/LLM stages"
        )


class DisabledSummaryProvider(SummaryProvider):
    def summarize(self, *, day_str: str, summary_lines: list[str], snippets: list[str], tags: dict[str, Any] | None = None) -> SummaryResult:
        text = "\n".join(summary_lines) + "\n\n" + ("\n".join(snippets) if snippets else "（当天暂无可汇总正文）\n")
        return SummaryResult(text=text, provider=self.config.name, meta={"mode": "disabled_passthrough"})


class RuleBasedSummaryProvider(SummaryProvider):
    def summarize(self, *, day_str: str, summary_lines: list[str], snippets: list[str], tags: dict[str, Any] | None = None) -> SummaryResult:
        body = "\n".join(snippets) if snippets else "（当天暂无可汇总正文）\n"
        return SummaryResult(text="\n".join(summary_lines) + "\n\n" + body, provider=self.config.name, meta={"mode": "rule_based"})


class OpenAICompatSummaryProvider(SummaryProvider):
    def summarize(self, *, day_str: str, summary_lines: list[str], snippets: list[str], tags: dict[str, Any] | None = None) -> SummaryResult:
        opts = self.config.options
        api_key_env = str(opts.get("api_key_env") or "OPENAI_API_KEY")
        api_key = opts.get("api_key") or os.getenv(api_key_env)
        base_url = (opts.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        model = opts.get("model") or "gpt-4o-mini"
        timeout_seconds = float(opts.get("timeout_seconds") or (float(opts.get("timeout_ms")) / 1000.0 if opts.get("timeout_ms") else 60))
        if not api_key:
            raise ProviderError(
                f"openai_compat summary provider missing api_key / api_key_env ({api_key_env}); "
                f"set env var or put api_key in config.local.yaml"
            )

        system_prompt = opts.get("system_prompt") or (
            "你是日记整理助手，但最终成品要像中国大学生当天晚上自己写下来的私人日记，而不是作文、课堂纪要或项目报告。"
            "第一要求是忠实，不编造；第二要求是像真人，尤其像一个有点累、有点碎碎念的大学生在复盘今天。"
            "默认使用第一人称“我”来写，语气自然、朴素、带一点口语感，允许有轻微碎碎念、吐槽和主观感受，但不要夸张表演。"
            "整体仍然采用总—分—总：开头简单概括今天状态，中间按时间或事情自然展开 2-4 段，结尾收一下当天感受、想法或明天打算。"
            "正文开头先单独给出一行日记格式标题，格式接近“2026年04月15日 星期三 晴/多云/雨”，有天气就写天气，没有就至少保留日期和星期。"
            "正文必须是连贯段落，不要输出条目列表、关键词列表、Markdown 小标题、报告式分栏。"
            "尽量减少作文腔、总结腔、过分工整的排比句，不要写得像范文。"
            "遇到课堂/实验内容时，要把课上的具体内容写实一点：老师讲了什么、我在做什么、哪里没听懂、哪里出错、我当时怎么想，而不是只给一个大标题。"
            "如果信息不确定，就用“好像”“大概”“记不太清”这类保守说法，不能把模糊内容写成确定事实。"
            "保留真正有信息量的细节，比如课程主题、老师提到的话、实验报错、同学闲聊、作息、烦躁感、当天小想法，但避免泄露配置、工具、模型等技术信息。"
        )
        user_prompt = (
            f"请把 {day_str} 这一天整理成一篇更像用户本人写的日记。\n\n"
            "写作要求：\n"
            "1. 用第一人称“我”来写，像大学生自己晚上复盘今天。\n"
            "2. 先写一行日记格式标题，包含日期和星期；如果已知天气，也顺手写上天气。\n"
            "3. 用总分总结构，但不要太明显太死板，要像自然写出来的。\n"
            "4. 少一点作文味、少一点漂亮话，允许保留碎碎念、吐槽、真实感。\n"
            "5. 不要输出项目符号、编号列表、关键词列表或 Markdown 小标题。\n"
            "6. 如果当天主要是上课和实验，就把课上的内容写具体一点：讲了什么、做了什么、哪里卡住、我当时怎么想。\n"
            "7. 可以适度整理语序，让文字更顺，但不能编造录音里没有的内容。\n"
            "8. 不要把整篇写成客观总结，要更像‘我今天怎么过的’。\n"
            "9. 篇幅控制在 500-1000 字，优先保证真实、自然、可读。\n\n"
            f"已有结构化线索：\n{chr(10).join(summary_lines)}\n\n"
            f"标签：{json.dumps(tags or {}, ensure_ascii=False)}\n\n"
            f"清洗内容：\n{chr(10).join(snippets) if snippets else '（当天暂无可汇总正文）'}\n\n"
            "请直接输出 final.md 的日记正文，不要额外解释你的写法。"
        )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": opts.get("temperature", 0.2),
        }
        if "max_tokens" in opts:
            payload["max_tokens"] = opts["max_tokens"]
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else str(exc)
            raise ProviderError(f"openai_compat summary request failed: {exc.code} {detail[:400]}") from exc
        except Exception as exc:
            raise ProviderError(f"openai_compat summary request failed: {exc}") from exc

        try:
            text = data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise ProviderError(f"openai_compat summary response missing content: {exc}") from exc
        return SummaryResult(
            text=text,
            provider=self.config.name,
            meta={
                "mode": "openai_compat",
                "model": model,
                "base_url": base_url,
                "api_key_env": api_key_env,
                "timeout_seconds": timeout_seconds,
            },
        )


def resolve_asr_provider(config: DiaryAgentConfig) -> ASRProvider:
    provider_name = config.asr_provider
    provider = config.providers.get(provider_name)
    if not provider or not provider.enabled:
        raise ProviderError(f"asr provider not available: {provider_name}")
    kind = provider.kind
    if kind == "funasr_local":
        return FunASRLocalProvider(provider)
    if kind == "openai_compat":
        return OpenAICompatProvider(provider)
    raise ProviderError(f"unsupported asr provider kind: {kind}")


def resolve_summary_provider(config: DiaryAgentConfig) -> SummaryProvider:
    provider_name = config.summary_provider
    provider = config.providers.get(provider_name)
    if not provider or not provider.enabled:
        raise ProviderError(f"summary provider not available: {provider_name}")
    kind = provider.kind
    if kind == "disabled":
        return DisabledSummaryProvider(provider)
    if kind == "rule_based":
        return RuleBasedSummaryProvider(provider)
    if kind == "openai_compat":
        return OpenAICompatSummaryProvider(provider)
    raise ProviderError(f"unsupported summary provider kind: {kind}")


def list_openai_compat_models(provider: ProviderConfig) -> dict[str, Any]:
    opts = provider.options
    api_key = opts.get("api_key") or os.getenv(str(opts.get("api_key_env") or "OPENAI_API_KEY"))
    base_url = str(opts.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    timeout_seconds = float(opts.get("timeout_seconds") or ((opts.get("timeout_ms") or 60000) / 1000.0))
    if not api_key:
        raise ProviderError("openai_compat model listing missing api_key / api_key_env")

    req = urllib.request.Request(
        f"{base_url}/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "diary-agent/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else str(exc)
        raise ProviderError(f"openai_compat model listing failed: {exc.code} {detail[:400]}") from exc
    except Exception as exc:
        raise ProviderError(f"openai_compat model listing failed: {exc} (tip: check base_url, local gateway health, and whether /models is implemented)") from exc

    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ProviderError("openai_compat model listing response missing data[]")
    models = []
    for item in items:
        if isinstance(item, dict):
            model_id = item.get("id")
            if model_id:
                models.append(str(model_id))
    return {
        "provider": provider.name,
        "kind": provider.kind,
        "base_url": base_url,
        "api_key_env": opts.get("api_key_env"),
        "models": models,
        "raw": payload,
    }
