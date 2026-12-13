# NexusOS — Personal AI Operating System

> **Phase 1: Foundation** | Local · Offline · Model-Agnostic

A modular AI operating system that runs entirely on your machine.
The LLM is the reasoning engine. Python does everything else.

---

## Quick Start

### 1. Prerequisites

- Python 3.12+
- LM Studio (with Qwen2.5-0.5B-Instruct or any GGUF model loaded)
- LM Studio local server running on port 1234
- Git

### 2. Clone and Set Up

```bash
# Clone the repo
git clone https://github.com/PVSSP656/NexusOS.git
cd NexusOS

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install PAIOS and dependencies
pip install -e ".[dev]"
```

### 3. Configure Environment

```bash
# Copy the template
copy .env.example .env        # Windows
cp .env.example .env          # macOS/Linux

# Edit .env — set your model name to match what LM Studio shows
# The default is already correct for Qwen2.5-0.5B-Instruct
```

### 4. Start LM Studio

1. Open LM Studio
2. Load the `Qwen2.5-0.5B-Instruct` model
3. Click **Start Server** (Local Server tab, port 1234)

### 5. Run PAIOS

```bash
# Option A: as a module
python -m paios.cli.app

# Option B: as a command (if installed with pip install -e .)
paios
```

---

## Running Tests

```bash
# Unit tests only (no LM Studio required)
pytest tests/unit/ -v

# All tests including integration (requires LM Studio running)
pytest tests/ -v

# With coverage report
pytest tests/unit/ --cov=src/paios --cov-report=term-missing
```

---

## Project Structure

```
paios/
├── src/paios/
│   ├── config/           # pydantic-settings config (settings.py)
│   ├── core/
│   │   ├── domain/       # Data classes (Phase 4+)
│   │   ├── ports/        # Abstract interfaces (llm_provider.py)
│   │   └── services/     # Business logic (Phase 4+)
│   ├── adapters/
│   │   ├── llm/          # LM Studio adapter (lm_studio.py, factory.py)
│   │   └── memory/       # SQLite adapter (Phase 4)
│   ├── observability/    # Structured logging (logger.py)
│   └── cli/              # Terminal interface (app.py)
├── tests/
│   ├── unit/             # Pure logic tests
│   └── integration/      # Live LM Studio tests
├── data/                 # SQLite DB (gitignored)
├── logs/                 # JSON logs (gitignored)
├── .env.example          # Config template
└── pyproject.toml        # Build system + dependencies
```

---

## Architecture Principles

1. **LLM = Reasoning Engine only** — Python does planning, execution, memory, tools
2. **Model-agnostic** — change `LM_STUDIO_MODEL` in `.env` to switch models
3. **Port/Adapter pattern** — business logic depends on interfaces, not implementations
4. **Observability first** — every LLM call and tool execution is logged with correlation IDs
5. **Safety first** — LLM never executes code; all tool calls require Orchestrator approval

---

## Phase Status

| Phase | Name | Status |
|-------|------|--------|
| 0 | Architecture + SRS | ✅ COMPLETE |
| **1** | **Foundation** | ✅ **COMPLETE** |
| 2 | Orchestration | ⏳ Pending approval |
| 3 | Tool System | ⏳ Pending |
| ... | ... | ... |

---

## Project context

NexusOS is an independent personal project exploring modular, local-first AI systems. Phase labels describe the development plan and should not be interpreted as a production-readiness claim.
