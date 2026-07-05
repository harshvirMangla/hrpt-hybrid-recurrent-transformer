import torch
from transformers import AutoTokenizer
from model_hrpt import HRPT

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("gpt2")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def load_model(path):
    model = HRPT()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.to(DEVICE).eval()
    return model


def generate(model, prompt, max_new_tokens=150, temperature=0.7, top_p=0.9, repetition_penalty=1.3):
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


print(f"Loading models on {DEVICE}...")
pretrained  = load_model("model_only.pt")
finetuned   = load_model("model_only_finetuned.pt")
print("Both models loaded.\n")

while True:
    print("─" * 70)
    prompt = input("Enter a prompt (or 'q' to quit): ").strip()
    if prompt.lower() in ("q", "quit", "exit"):
        break
    if not prompt:
        continue

    print("\n[PRE-TRAINED]")
    print(generate(pretrained, prompt))

    print("\n[FINE-TUNED]")
    print(generate(finetuned, prompt))
    print()