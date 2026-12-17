"""Raise one ticket from the terminal and show what the assistant decided and what each viewer would see."""
from rich import box
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from . import config, privacy, tickets
from .pipeline import Assistant

console = Console(highlight=False)


def _ask(label: str, hint: str, required: bool = False) -> str:
    console.print(f"\n[bold]{label}[/] [dim]({'required' if required else 'optional, press Enter to skip'})[/]")
    console.print(f"  [dim]{escape(hint)}[/]")
    while True:
        value = console.input("[cyan]> [/]").strip()
        if value or not required:
            return value
        console.print("  [yellow]Please type something here, this field is required.[/]")


def _ask_module() -> str | None:
    console.print("\n[bold]Step 2 of 4: Which area is it about?[/] [dim](optional)[/]")
    for n, name in enumerate(config.MODULES, 1):
        console.print(f"  [cyan]{n}[/]  {name:<12} [dim]{tickets.MODULE_HELP[name]}[/]")
    console.print("  [dim]Type a number, or press Enter if you are not sure. The assistant works it out.[/]")
    while True:
        value = console.input("[cyan]> [/]").strip().lower()
        if not value:
            return None
        if value.isdigit() and 1 <= int(value) <= len(config.MODULES):
            return config.MODULES[int(value) - 1]
        if value in config.MODULES:
            return value
        console.print(f"  [yellow]Please type a number from 1 to {len(config.MODULES)}, or press Enter to skip.[/]")


def _view_panel(title: str, shown: dict, colour: str) -> Panel:
    solution = shown["solution"] or {"summary": "Sent to a person.", "steps": []}
    lines = [escape(solution["summary"])]
    if solution["steps"]:
        lines.append("")
        lines += [f"{n}. {escape(s)}" for n, s in enumerate(solution["steps"], 1)]
    if "notice" in shown:
        lines += ["", f"[dim]{escape(shown['notice'])}[/]"]
        if "problem_summary" in shown:
            lines.append(f"[dim]{escape(shown['problem_summary'])}[/]")
    fix = shown.get("technical_solution")
    if fix:
        lines += ["", "[bold red]Private developer fix[/]", f"Cause: {escape(fix['root_cause_hypothesis'])}"]
        lines += [f"{n}. {escape(s)}" for n, s in enumerate(fix["fix_steps"], 1)]
    return Panel("\n".join(lines), title=f"[bold]{title}[/]", title_align="left", border_style=colour, padding=(0, 1))


def _result(p: dict) -> Panel:
    def yes(value: bool, good: bool = True) -> str:
        return f"[{'green' if value == good else 'yellow'}]{'Yes' if value else 'No'}[/]"
    cited = "\n".join(f"{c['id']}  [dim]match {c['relevance']:.2f}[/]" for c in p["citations"]) or "[dim]none[/]"
    t = p["telemetry"]
    table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
    table.add_column(style="bold", no_wrap=True)
    table.add_column()
    table.add_row("Can AI handle it", f"{yes(p['solvable_by_ai']['value'])}  [dim]{escape(p['solvable_by_ai']['reason'])}[/]")
    table.add_row("Is it clear", yes(p["clarity"]["is_clear"]))
    table.add_row("Module", p["classification"]["module"])
    table.add_row("Developer needed", yes(p["requires_technical_team"], good=False))
    table.add_row("Sources used", cited)
    table.add_row("Confidence", f"{p['confidence']:.2f}")
    table.add_row("Time and cost", f"{t['latency_ms'] / 1000:.1f} s, ${t['cost_usd']:.5f}  [dim]{escape(t['model'])}[/]")
    return Panel(table, title=f"[bold]Result for {p['ticket_id']}[/]", title_align="left", border_style="cyan")


def _process(assistant: Assistant, ticket: dict) -> dict:
    with console.status("Reading the ticket and searching past solutions..."):
        p = assistant.predict(ticket)
    tickets.save(ticket, p)
    panels = [_result(p), _view_panel("Client sees", privacy.view(p, "client"), "green")]
    if p["requires_technical_team"]:
        panels += [_view_panel("Support staff see", privacy.view(p, "support"), "yellow"),
                   _view_panel("Assigned developer sees", privacy.view(p, "developer", "dev_17", "dev_17"), "red")]
    console.print()
    console.print(Group(*panels))
    return p


def run(assistant: Assistant, subject: str | None = None, description: str | None = None,
        client_id: str | None = None, module: str | None = None) -> dict:
    interactive = not (subject and description)
    if interactive:
        console.print(Panel("Four short questions. Press Ctrl+C to cancel.\n\n[bold]Example of a good ticket[/]\n"
                            "Subject      Bill cannot post\n"
                            "Description  Old month bill is not posting. FIN-AP-217 is shown on the screen.",
                            title="[bold]Raise a support ticket[/]", title_align="left", border_style="cyan"))
        client_id = client_id or _ask("Step 1 of 4: Client ID", "Your company's code, for example C-014")
        module = module or _ask_module()
        subject = subject or _ask("Step 3 of 4: Subject", "The problem in a few words, for example: Bill cannot post",
                                  required=True)
        description = description or _ask("Step 4 of 4: Description", "What were you doing, what happened, and the "
                                          "error code if you saw one", required=True)
    p = _process(assistant, tickets.make(subject, description, client_id, module))
    if interactive and not p["clarity"]["is_clear"]:
        more = _ask("This ticket needs more details. Add them now?",
                    "Useful: " + "; ".join(p["clarity"]["missing_information"]))
        if more:
            p = _process(assistant, tickets.make(subject, f"{description.rstrip('.')}. {more}", client_id, module))
    console.print(f"[dim]Saved to {tickets.PREDICTIONS.relative_to(config.ROOT)}[/]")
    return p


LABELS = {
    "solvability_accuracy": "Scope is right (accuracy)", "clarity_f1": "Unclear tickets found (F1)",
    "technical_routing_f1": "Developer routing (F1)", "citation_hit_rate": "Right source cited",
    "module_accuracy": "Module is right", "first_citation_correct": "First source is right",
    "abstained_when_no_answer": "Said 'no answer' correctly", "avg_cost_usd_per_ticket": "Cost per ticket (USD)",
    "p95_latency_ms": "95% finish within", "llm_failures": "LLM failures (rules used)",
}


def format_metric(name: str, value) -> str:
    if name == "p95_latency_ms":
        return f"{value / 1000:.2f} s"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def metrics_table(title: str, columns: dict[str, dict]) -> None:
    table = Table(title=title, title_justify="left", box=box.SIMPLE_HEAD)
    table.add_column("Metric")
    for name in columns:
        table.add_column(name, justify="right")
    for key, label in LABELS.items():
        table.add_row(label, *(format_metric(key, c[key]) if key in c else "-" for c in columns.values()))
    console.print(table)


def details_table(rows: list[dict]) -> None:
    table = Table(title="Ticket by ticket", title_justify="left", box=box.SIMPLE_HEAD)
    for name in ("Ticket", "Result", "Cited", "Expected"):
        table.add_column(name)
    for r in rows:
        result = f"[yellow]wrong: {', '.join(r['wrong'])}[/]" if r["wrong"] else "[green]ok[/]"
        table.add_row(r["ticket_id"], result, ", ".join(r["cited"]) or "-", ", ".join(r["expected"]) or "-")
    console.print(table)
