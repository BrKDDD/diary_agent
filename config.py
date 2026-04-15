from __future__ import annotations

from pathlib import Path
from typing import Any

from diary_types import DiaryAgentConfig, ProviderConfig


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_CANDIDATES = [
    PROJECT_ROOT / "config.local.yaml",
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
]
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_CANDIDATES[0]
DEFAULT_FUNASR_MODEL_DIR = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "iic" / "SenseVoiceSmall"
DEFAULT_FUNASR_VAD_MODEL_DIR = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "iic" / "speech_fsmn_vad_zh-cn-16k-common-pytorch"


def resolve_config_path(config_path: Path | None = None) -> Path:
    if config_path is not None:
        return config_path.expanduser()
    for candidate in DEFAULT_CONFIG_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_CONFIG_CANDIDATES[0]


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_scalar(value: str) -> Any:
    text = value.strip()
    if text == "":
        return ""
    if text in {"true", "True"}:
        return True
    if text in {"false", "False"}:
        return False
    if text in {"null", "Null", "none", "None", "~"}:
        return None
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except Exception:
        return text


def _simple_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        value = raw_value.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if value == "":
            new_dict: dict[str, Any] = {}
            current[key] = new_dict
            stack.append((indent, new_dict))
        else:
            current[key] = _parse_scalar(value)
    return root


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except Exception:
        yaml = None
    if yaml is not None:
        try:
            data = yaml.safe_load(text) or {}
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    try:
        data = _simple_yaml_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_runtime_config(config_path: Path | None = None) -> dict[str, Any]:
    path = resolve_config_path(config_path)
    if config_path is None and path.name == "config.local.yaml":
        base = load_yaml_file(PROJECT_ROOT / "config.example.yaml")
        local = load_yaml_file(path)
        return _deep_merge_dict(base, local)
    return load_yaml_file(path)


def cfg_get(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = config
    for part in dotted.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def build_diary_agent_config(raw: dict[str, Any] | None = None, *, source_path: Path | None = None) -> DiaryAgentConfig:
    raw = raw or {}
    providers_raw = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
    providers: dict[str, ProviderConfig] = {}
    for name, item in providers_raw.items():
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or name).strip()
        enabled = bool(item.get("enabled", True))
        options = {k: v for k, v in item.items() if k not in {"kind", "enabled"}}
        providers[name] = ProviderConfig(name=name, kind=kind, enabled=enabled, options=options)

    if "funasr_local" not in providers:
        providers["funasr_local"] = ProviderConfig(
            name="funasr_local",
            kind="funasr_local",
            enabled=True,
            options={
                "model_dir": str(DEFAULT_FUNASR_MODEL_DIR),
                "vad_model_dir": str(DEFAULT_FUNASR_VAD_MODEL_DIR),
                "device": "cpu",
            },
        )

    if "openai_compat" not in providers:
        providers["openai_compat"] = ProviderConfig(
            name="openai_compat",
            kind="openai_compat",
            enabled=False,
            options={
                "base_url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
                "model": "gpt-4o-mini",
                "timeout_ms": 12000,
            },
        )

    if "summary_rule_based" not in providers:
        providers["summary_rule_based"] = ProviderConfig(
            name="summary_rule_based",
            kind="rule_based",
            enabled=True,
            options={},
        )

    if "summary_disabled" not in providers:
        providers["summary_disabled"] = ProviderConfig(
            name="summary_disabled",
            kind="disabled",
            enabled=True,
            options={},
        )

    return DiaryAgentConfig(
        asr_provider=str(raw.get("asr_provider") or "funasr_local"),
        summary_provider=str(raw.get("summary_provider") or "summary_rule_based"),
        providers=providers,
        raw=raw,
        source_path=source_path,
    )


def load_diary_agent_config(config_path: Path | None = None) -> DiaryAgentConfig:
    path = resolve_config_path(config_path)
    raw = load_runtime_config(path)
    return build_diary_agent_config(raw, source_path=path)
