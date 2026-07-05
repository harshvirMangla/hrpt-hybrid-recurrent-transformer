import re
import sys
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import AutoTokenizer as GPT2Tok
from model_hrpt import HRPT
from rich.console import Console
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.rule import Rule
from rich.prompt import Prompt
from rich import box

console = Console()
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

FIXED_PROMPTS = [
    "In the mountains, the air was cold and",
    "Deep in the forest, the trees grew so tall that",
    "Once upon a time, there was a brave explorer who",
    "The scientist looked at the data and realized",
    "On a quiet evening, she sat by the window and",
]

def clean(text: str, max_sentences: int = 4) -> str:
    text = re.sub(r"\n+", " ", text).strip()
    text = re.sub(r" {2,}", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cut = " ".join(sentences[:max_sentences]).strip()
    if cut and cut[-1] not in ".!?":
        m = re.search(r"^(.*[.!?])", cut)
        if m:
            cut = m.group(1)
    return cut or text[:300]


def generate_hrpt(model, tokenizer, prompt, max_new_tokens=120,
                  temperature=0.75, top_p=0.88, repetition_penalty=1.35):
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    for _ in range(max_new_tokens):
        if tokens.size(1) > 2048:
            tokens = tokens[:, -2048:]
        with torch.no_grad():
            logits, _ = model(tokens)
        logits = logits[:, -1, :].float()
        logits = torch.clamp(logits, -50, 50)
        for tid in set(tokens[0].tolist()):
            if logits[0, tid] > 0:
                logits[0, tid] /= repetition_penalty
            else:
                logits[0, tid] *= repetition_penalty
        logits = logits / temperature
        sl, si = torch.sort(logits, descending=True)
        cp = torch.cumsum(torch.softmax(sl, dim=-1), dim=-1)
        mask = cp > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sl[mask] = -float("inf")
        next_token = si.gather(-1, torch.multinomial(torch.softmax(sl, dim=-1), 1))
        tokens = torch.cat([tokens, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(tokens[0].cpu(), skip_special_tokens=True)


def generate_small(model, tokenizer, prompt, max_new_tokens=120):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            repetition_penalty=1.2,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def render_pair(prompt: str, out_base: str, out_phase2: str):
    console.print()
    console.print(Rule(f"[bold cyan] {prompt} [/bold cyan]", style="cyan"))

    panel_base = Panel(
        Text(clean(out_base), style="white", overflow="fold"),
        title="[bold green]HRPT-Base[/bold green]",
        border_style="green",
        box=box.ROUNDED,
        padding=(1, 2),
    )
    panel_phase2 = Panel(
        Text(clean(out_phase2), style="white", overflow="fold"),
        title="[bold blue]HRPT-Phase2[/bold blue]",
        border_style="blue",
        box=box.ROUNDED,
        padding=(1, 2),
    )
    console.print(Columns([panel_base, panel_phase2], equal=True, expand=True))


def load_models():
    console.print(Panel(
        "[bold]Loading HRPT models...[/bold]",
        border_style="yellow", box=box.ROUNDED
    ))

    console.print("  [yellow]►[/yellow] HRPT-Base (83M)  ", end="")
    cfg = AutoConfig.from_pretrained("hrpt_small", trust_remote_code=True)
    tok_small = AutoTokenizer.from_pretrained("hrpt_small", trust_remote_code=True)
    mdl_small = AutoModelForCausalLM.from_pretrained(
        "hrpt_small", config=cfg, trust_remote_code=True
    ).to(DEVICE).eval()
    console.print("[green]✓[/green]")

    console.print("  [yellow]►[/yellow] HRPT-Phase2 (345M)", end="")
    tok_hrpt = GPT2Tok.from_pretrained("gpt2")
    if tok_hrpt.pad_token is None:
        tok_hrpt.pad_token = tok_hrpt.eos_token
    mdl_hrpt = HRPT()
    mdl_hrpt.load_state_dict(torch.load("model_only.pt", map_location="cpu"))
    mdl_hrpt.to(DEVICE).eval()
    console.print("[green]✓[/green]")

    console.print()
    return mdl_small, tok_small, mdl_hrpt, tok_hrpt


def main():
    console.print()
    console.print(Panel(
        "[bold white]HRPT Language Model Demo[/bold white]\n"
        "[dim]Hybrid Recurrent Pre-trained Transformer  ·  345M & 83M parameters[/dim]",
        border_style="magenta",
        box=box.DOUBLE_EDGE,
        padding=(1, 4),
    ))

    mdl_small, tok_small, mdl_hrpt, tok_hrpt = load_models()

    console.print(Rule("[bold magenta]Fixed Prompts[/bold magenta]", style="magenta"))
    for prompt in FIXED_PROMPTS:
        with console.status(f"[dim]Generating...[/dim]", spinner="dots"):
            out_base   = generate_small(mdl_small, tok_small, prompt)
            out_phase2 = generate_hrpt(mdl_hrpt, tok_hrpt, prompt)
        render_pair(prompt, out_base, out_phase2)

    console.print()
    console.print(Rule("[bold magenta]Interactive[/bold magenta]", style="magenta"))
    console.print("[dim]Enter your own prompt, or press Enter to skip.[/dim]\n")

    while True:
        prompt = Prompt.ask("[bold cyan]Prompt[/bold cyan] (q to quit)").strip()
        if prompt.lower() in ("q", "quit", "exit", ""):
            break

        model_choice = Prompt.ask(
            "[bold cyan]Model[/bold cyan]",
            choices=["base", "phase2", "both"],
            default="both",
        )

        with console.status("[dim]Generating...[/dim]", spinner="dots"):
            out_base   = generate_small(mdl_small, tok_small, prompt) if model_choice in ("base", "both") else None
            out_phase2 = generate_hrpt(mdl_hrpt, tok_hrpt, prompt)    if model_choice in ("phase2", "both") else None

        if model_choice == "both":
            render_pair(prompt, out_base, out_phase2)
        elif model_choice == "base":
            console.print()
            console.print(Rule(f"[bold cyan] {prompt} [/bold cyan]", style="cyan"))
            console.print(Panel(Text(clean(out_base), style="white", overflow="fold"),
                                title="[bold green]HRPT-Base[/bold green]",
                                border_style="green", box=box.ROUNDED, padding=(1, 2)))
        else:
            console.print()
            console.print(Rule(f"[bold cyan] {prompt} [/bold cyan]", style="cyan"))
            console.print(Panel(Text(clean(out_phase2), style="white", overflow="fold"),
                                title="[bold blue]HRPT-Phase2[/bold blue]",
                                border_style="blue", box=box.ROUNDED, padding=(1, 2)))

    console.print()
    console.print(Panel("[dim]Demo complete.[/dim]", border_style="magenta", box=box.ROUNDED))


if __name__ == "__main__":
    main()
