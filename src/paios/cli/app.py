"""
cli/app.py — PAIOS terminal interface and main entry point.

Provides:
  - Startup health check (FR-C-06: graceful degradation)
  - Async chat loop with conversation history (FR-C-04)
  - Rich terminal output for a professional feel
  - Structured logging from the first message (FR-C-07)
  - Correlation ID per request (FR-C-07)

Architecture note (v0.8+):
  All user messages are now routed through the Orchestrator instead of
  calling the LLM provider directly.  The Router classifies each message
  into DIRECT_QUERY / SINGLE_AGENT / MULTI_STEP and the Orchestrator
  dispatches accordingly.  Slash commands bypass this path entirely.

Run with:  python -m paios.cli.app
Or:        paios   (if installed via pip)
"""

import asyncio
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text
from rich import print as rprint

from paios.config.settings import get_settings
from paios.core.ports.llm_provider import ConversationHistory, Message
from paios.adapters.llm.factory import get_llm_provider
from paios.observability.logger import configure_logging, get_logger, audit, new_correlation_id

console = Console()
log = get_logger(__name__)

# ── System prompt ────────────────────────────────────────────────────────────
# Kept minimal for Phase 1. Phase 2+ will inject context from Memory and RAG.
_SYSTEM_PROMPT_TEMPLATE = """You are PAIOS — the Personal AI Operating System for {user_name}.

You are an intelligent assistant running entirely on the user's local machine.
You help with study planning, knowledge retrieval, task management, and reasoning.

Core rules:
1. Be direct and concise. {user_name} is a busy student.
2. If you do not know something, say so — do not hallucinate.
3. You are currently in basic chat mode (Phase 1). Advanced features like
   memory, RAG, and tool execution are coming in later phases.
4. Always be honest about your limitations as a local {model} model.
"""


async def run_health_check() -> bool:
    """
    Verify LM Studio is running before entering the chat loop.
    Returns True if healthy, prints a helpful error and returns False otherwise.
    Satisfies FR-C-06.
    """
    cfg = get_settings()
    provider = get_llm_provider()

    with console.status("[bold cyan]Connecting to LM Studio...[/bold cyan]"):
        healthy = await provider.health_check()

    if healthy:
        console.print(
            f"[green]✓[/green] LM Studio connected · model: [bold]{cfg.llm.model}[/bold]"
        )
        return True
    else:
        console.print(
            Panel(
                Text.assemble(
                    ("LM Studio is not reachable.\n\n", "bold red"),
                    ("Make sure:\n", "yellow"),
                    ("  1. LM Studio is open\n", ""),
                    ("  2. A model is loaded (e.g. Qwen2.5-0.5B-Instruct)\n", ""),
                    ("  3. The local server is started (port 1234)\n", ""),
                    (f"\nExpected URL: {cfg.llm.base_url}", "dim"),
                ),
                title="[red]Connection Failed[/red]",
                border_style="red",
            )
        )
        log.error("startup_health_check_failed", base_url=cfg.llm.base_url)
        return False


def print_banner(cfg: object) -> None:
    """Print the PAIOS startup banner."""
    from paios import __version__
    settings = get_settings()
    console.print(
        Panel(
            Text.assemble(
                ("PAIOS", "bold cyan"),
                (" — Personal AI Operating System\n", "cyan"),
                (f"Version {__version__} · Phase 1: Foundation\n", "dim"),
                (f"User: {settings.app.user_name} · Model: {settings.llm.model}", "dim"),
            ),
            border_style="cyan",
            padding=(0, 2),
        )
    )
    console.print("[dim]Type [bold]/help[/bold] for commands · [bold]/quit[/bold] to exit[/dim]\n")


def print_help() -> None:
    """Display available commands."""
    commands = {
        "/help": "Show this help message",
        "/clear": "Clear conversation history",
        "/health": "Re-check LM Studio connection",
        "/history": "Show conversation turn count",
        "/quit or /exit": "Exit PAIOS",
    }
    console.print("\n[bold cyan]Available Commands[/bold cyan]")
    for cmd, desc in commands.items():
        console.print(f"  [bold]{cmd}[/bold] — {desc}")
    console.print()


# ── Component wiring ──────────────────────────────────────────────────────────

async def build_orchestrator():
    """
    Construct and return a fully-wired Orchestrator.

    This coroutine is async because the KnowledgeStore adapter requires
    ``await initialise()`` to create its database schema before use.

    Wiring order:
        1. LLM provider      (shared between Orchestrator, PlannerAgent,
                               and KnowledgeAgent)
        2. ToolRegistry      — all five Phase-3 tools registered
        3. TaskExecutor      — receives the registry
        4. PlannerAgent      — receives the LLM provider
        5. KnowledgeStore    — real adapter, fully initialised via await
        6. KnowledgeAgent    — receives provider + pipeline + store + searcher;
                               pipeline and agent share the same store instance
        7. AgentRegistry     — KnowledgeAgent registered for Domain.KNOWLEDGE
        8. Orchestrator      — receives provider + planner + executor +
                               agent_registry

    All dependencies are injected; no globals are modified.
    Suitable for use in production startup and in unit tests (pass fakes instead).
    """
    from paios.agents.knowledge_agent import KnowledgeAgent
    from paios.agents.planner import PlannerAgent
    from paios.adapters.chunker.factory import get_chunker
    from paios.adapters.ingester.factory import get_ingester
    from paios.adapters.knowledge.factory import get_knowledge_adapter
    from paios.adapters.searcher.factory import get_searcher
    from paios.core.services.knowledge_pipeline import KnowledgePipelineService
    from paios.orchestrator.agent_registry import AgentRegistry
    from paios.orchestrator.orchestrator import Orchestrator
    from paios.orchestrator.router import Domain
    from paios.orchestrator.task_executor import TaskExecutor
    from paios.tools.calculator import CalculatorTool
    from paios.tools.clipboard import ClipboardTool
    from paios.tools.file import FileTool
    from paios.tools.registry import ToolRegistry
    from paios.tools.system import SystemTool
    from paios.tools.timer import TimerTool

    provider = get_llm_provider()

    # ── Tool layer ────────────────────────────────────────────────────────
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(FileTool())
    registry.register(TimerTool())
    registry.register(ClipboardTool())
    registry.register(SystemTool())

    executor = TaskExecutor(registry=registry)
    planner = PlannerAgent(provider=provider)

    # ── Knowledge layer ───────────────────────────────────────────────────
    # get_knowledge_adapter() calls adapter.initialise() internally (async),
    # so the returned store is fully ready — no placeholder needed.
    store = await get_knowledge_adapter()
    pipeline = KnowledgePipelineService(
        ingester=get_ingester(),
        chunker=get_chunker(),
        store=store,
    )
    knowledge_agent = KnowledgeAgent(
        provider=provider,
        pipeline=pipeline,
        store=store,
        searcher=get_searcher(),
    )

    # ── Agent registry ────────────────────────────────────────────────────
    agent_registry = AgentRegistry()
    agent_registry.register(Domain.KNOWLEDGE, knowledge_agent)

    return Orchestrator(
        provider=provider,
        planner=planner,
        executor=executor,
        registry=agent_registry,
    )


async def chat_loop(orchestrator) -> None:
    """
    Main async chat loop.

    Each user message is classified by the Router and dispatched through
    the Orchestrator rather than calling the LLM provider directly.
    Slash commands bypass the Orchestrator entirely.

    Each user input gets a fresh correlation ID for tracing.
    Conversation history is managed by ConversationHistory with a
    configurable rolling window.
    """
    from paios.orchestrator.router import Router

    cfg = get_settings()
    router = Router()

    history = ConversationHistory(max_turns=cfg.llm_behaviour.context_window_turns)
    system = _SYSTEM_PROMPT_TEMPLATE.format(
        user_name=cfg.app.user_name,
        model=cfg.llm.model,
    )
    history.set_system(system)

    audit.session_start(user=cfg.app.user_name)
    turns = 0

    while True:
        # ── Get user input ───────────────────────────────────────────────────
        try:
            user_input = Prompt.ask(
                f"\n[bold green]{cfg.app.user_name}[/bold green]",
                console=console,
            ).strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue

        # ── Handle slash commands ────────────────────────────────────────────
        if user_input.startswith("/"):
            cmd = user_input.lower().split()[0]

            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/help":
                print_help()
                continue
            elif cmd == "/clear":
                history.clear()
                console.print("[dim]Conversation history cleared.[/dim]")
                continue
            elif cmd == "/health":
                await run_health_check()
                continue
            elif cmd == "/history":
                console.print(
                    f"[dim]Conversation turns in context: {history.turn_count} "
                    f"(max: {cfg.llm_behaviour.context_window_turns})[/dim]"
                )
                continue
            else:
                console.print(f"[yellow]Unknown command: {cmd}. Type /help.[/yellow]")
                continue

        # ── Orchestrator path ─────────────────────────────────────────────────
        cid = new_correlation_id()
        log.info("user_input", text=user_input[:200], correlation_id=cid)

        history.add_user(user_input)

        try:
            request = router.route(user_input)
            log.info(
                "router_classified",
                category=request.category.value,
                domain=request.domain.value,
                matched_rule=request.matched_rule,
                correlation_id=cid,
            )

            with console.status("[dim]Thinking...[/dim]", spinner="dots"):
                response = await orchestrator.handle(
                    request=request,
                    messages=history.messages,
                    system=system,
                )

            history.add_assistant(response.content)
            turns += 1

            console.print(f"\n[bold blue]PAIOS[/bold blue]")
            console.print(response.content)
            if response.used_llm:
                console.print(
                    f"\n[dim]({response.total_tokens} tokens · "
                    f"{response.latency_ms:.0f}ms · {response.model})[/dim]"
                )

            log.info(
                "assistant_response",
                turns=turns,
                category=request.category.value,
                domain=request.domain.value,
                used_llm=response.used_llm,
                total_tokens=response.total_tokens,
                latency_ms=round(response.latency_ms, 1) if response.latency_ms else None,
            )

        except ConnectionError as exc:
            console.print(f"\n[red]Connection Error:[/red] {exc}")
            if history.messages:
                history.messages.pop()
        except TimeoutError as exc:
            console.print(f"\n[red]Timeout:[/red] {exc}")
            if history.messages:
                history.messages.pop()
        except Exception as exc:
            console.print(f"\n[red]Error:[/red] {exc}")
            log.error("chat_loop_error", error=str(exc))
            if history.messages:
                history.messages.pop()

    # ── Session end ──────────────────────────────────────────────────────────
    audit.session_end(user=cfg.app.user_name, turns=turns)
    console.print(
        f"\n[dim]Session ended · {turns} turn(s) · goodbye, {cfg.app.user_name}.[/dim]"
    )


async def async_main() -> None:
    """Async entry point: configure logging → health check → chat loop."""
    cfg = get_settings()

    configure_logging(
        level=cfg.logging.level,
        console=cfg.app.debug,  # Only print log lines to console in debug mode
        log_dir=cfg.paths.log_dir,
    )

    log.info("paios_starting", user=cfg.app.user_name, debug=cfg.app.debug)

    print_banner(cfg)

    healthy = await run_health_check()
    if not healthy:
        # FR-C-06: graceful degradation — warn but offer offline mode
        console.print(
            "[yellow]Warning:[/yellow] Running in offline mode. "
            "LLM calls will fail until LM Studio is available.\n"
        )

    # Wire the full component graph — planner + executor + orchestrator.
    # The orchestrator is constructed here but the chat loop currently uses
    # the raw provider directly (Phase 1 chat path).  The orchestrator is
    # ready for the Router/intent-dispatch path that will replace the raw
    # provider call in a future phase.
    orchestrator = await build_orchestrator()
    log.info(
        "orchestrator_wired",
        planner=type(orchestrator._planner).__name__,
        executor=type(orchestrator._executor).__name__,
    )

    await chat_loop(orchestrator)


def main() -> None:
    """Synchronous entry point for the `paios` CLI command."""
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
