import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model_hrpt import HRPT

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

model = HRPT()
state_dict = torch.load("model_only.pt", map_location="cpu")
model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

tokenizer = AutoTokenizer.from_pretrained("gpt2")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def generate(
    prompt,
    max_new_tokens=150,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.3,
    max_context=2048,
):
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

    for _ in range(max_new_tokens):

        if tokens.size(1) > max_context:
            tokens = tokens[:, -max_context:]

        with torch.no_grad():
            logits, _ = model(tokens)

        logits = logits[:, -1, :].float()
        logits = torch.clamp(logits, -50, 50)

        # repetition penalty
        for token_id in set(tokens[0].tolist()):
            if logits[0, token_id] > 0:
                logits[0, token_id] /= repetition_penalty
            else:
                logits[0, token_id] *= repetition_penalty

        # temperature
        logits = logits / temperature

        # top-p nucleus sampling only
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumulative_probs > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits[mask] = -float("inf")
        probs = torch.softmax(sorted_logits, dim=-1)
        next_token = sorted_indices.gather(-1, torch.multinomial(probs, 1))

        tokens = torch.cat([tokens, next_token], dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(tokens[0].cpu(), skip_special_tokens=True)


if __name__ == "__main__":
    prompts = [
        "The Roman Empire was one of the largest empires in history. It",
        "Climate change refers to long-term shifts in global temperatures and weather patterns. It",
        "The human brain contains approximately 86 billion neurons. It",
        "Artificial intelligence is the simulation of human intelligence by machines. It",
        "The French Revolution began in 1789 when",
    ]
    for p in prompts:
        print(f"\n--- Prompt: {p!r} ---")
        print(generate(p, max_new_tokens=150))
