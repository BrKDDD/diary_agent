# diary-agent

一个面向本地语音日记工作流的 CLI agent：负责同步录音、转写、清洗、摘要，并生成更像本人写的日记正文。

## 当前能力

- 扫描/同步原始录音与 transcript
- 调用本地 ASR provider（当前主用 FunASR / SenseVoice）
- 调用 `openai_compat` summary provider 生成日记
- 自动 fallback 到 rule-based summary
- 生成更像大学生本人写的第一人称日记（总分总、少作文味、保留碎碎念）
- 输出 `summary.txt` / `final.md` / `run-report.json`

## 仓库结构

```text
.
├── diary_agent.py
├── config.py
├── diary_types.py
├── providers.py
├── config.example.yaml
├── scripts/
│   ├── transcribe_diary_batch.py
│   └── postprocess_diary_transcripts.py
└── README.md
```

## 环境假设

默认目录可通过环境变量覆盖：

- `DIARY_AGENT_SOURCE_ROOT`：原始录音目录
  - 默认：`~/daily/record`
- `DIARY_AGENT_JOURNAL_ROOT`：日记输出目录
  - 默认：`./journal/2026`（相对当前项目根）
- `DIARY_AGENT_TRANSCRIPTS_ROOT`：转写目录
  - 默认：`~/daily/record/transcripts`

## 配置文件

默认解析顺序：

1. `config.local.yaml`
2. `config.yaml`
3. `config.example.yaml`

建议：

- 提交：`config.example.yaml`
- 本机私有：`config.local.yaml`
- **不要把带真实 key 的 `config.local.yaml` 提交到 GitHub**

## 快速开始

```bash
python3 diary_agent.py doctor
python3 diary_agent.py status
python3 diary_agent.py run-day --date 2026-04-15
```

显式指定私有配置：

```bash
python3 diary_agent.py --config ./config.local.yaml run-day --date 2026-04-15
```

## 常用命令

```bash
python3 diary_agent.py status
python3 diary_agent.py missing --start 2026-04-01 --end 2026-04-15
python3 diary_agent.py sync-source --date 2026-04-15
python3 diary_agent.py doctor
python3 diary_agent.py list-models
python3 diary_agent.py run-day --date 2026-04-15
python3 diary_agent.py run-backlog --start 2026-04-01 --end 2026-04-15
python3 diary_agent.py repair-health --date 2026-04-15
```

## Summary provider

当前已验证过：

- `openai_compat` 可用于 summary 阶段
- 可接 OpenAI-compatible 网关
- 支持 `list-models`
- 错误时可回退到 `summary_rule_based`

默认写作风格：

- 第一人称“我”
- 更像大学生自己写的日记
- 总分总，但不写得太像范文
- 保留一点碎碎念和真实感
- 课上/实验内容会尽量写具体
- 默认带日记头（日期 / 星期 / 天气）

## 已知问题

- 某些 OpenAI-compatible 网关的 `/v1/models` 端点可能不稳定
- 天气字段如果不做程序注入，模型可能偶尔写偏
- 当前仓库仍偏本地自动化工具，后续可继续拆成更标准的 package 结构
