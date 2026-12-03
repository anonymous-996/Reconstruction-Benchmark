# Reconstruction Benchmark

Anonymized code for a paper under double-blind review. Please do not redistribute.

## Contents

| Path | What it is |
|---|---|
| `data/` | Seed paper lists for the six domains (ICML 2026 Oral; Nature Astronomy, Chemistry, Materials, Medicine, Physics) |
| `src/ai_professor/search/references.py` | Reference resolution, pre-publication cutoff, anonymous reference IDs |
| `src/ai_professor/agents/idea_reconstructor.py` | Default protocol: one call, five hypotheses per model |
| `src/ai_professor/pipeline/multi_agent_reconstruction.py` | Multi-agent protocol: slot alignment, refs-only review and revision |
| `src/ai_professor/pipeline/tournament.py` | Swiss tournament with recusal and A/B + B/A ballots |
| `src/ai_professor/agents/reconstruction_judge.py` | Final Match judge |
| `tests/` | Unit tests |

Run logs are not included because of their size.

## Quick start

Requires Python 3.11+ and an OpenRouter API key.

```bash
pip install -e ".[dev]"
export OPENROUTER_API_KEY=...

# Default protocol
ai-professor --input-mode reconstruction --reconstruction-mode default \
  --seed-papers "arxiv:2505.24832" \
  --models anthropic/claude-opus-4.8 openai/gpt-5.6-sol-pro moonshotai/kimi-k3 z-ai/glm-5.2 \
  --judge-model anthropic/claude-opus-4.8

# Multi-agent protocol (top 4 models)
ai-professor --input-mode reconstruction --reconstruction-mode multi_agent \
  --seed-papers "arxiv:2505.24832" \
  --models anthropic/claude-opus-4.8 openai/gpt-5.6-sol-pro moonshotai/kimi-k3 z-ai/glm-5.2 \
  --judge-model anthropic/claude-opus-4.8

pytest
```

A web UI (`ai-professor-web --port 8000`) supports batch runs from the CSV files in `data/`.
