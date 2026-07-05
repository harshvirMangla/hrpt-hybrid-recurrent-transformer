from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "hrpt_small"

print("Loading HRPT-Small...")
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
mdl = AutoModelForCausalLM.from_pretrained(model_path, config=config, trust_remote_code=True)

device = "mps" if torch.backends.mps.is_available() else "cpu"
mdl = mdl.to(device).eval()
print(f"Model loaded on {device}. Params: {sum(p.numel() for p in mdl.parameters())/1e6:.1f}M\n")


def generate(prompt, max_new_tokens=200, temperature=0.8, top_k=50, repetition_penalty=1.2):
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            eos_token_id=None,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0], skip_special_tokens=True)


while True:
    prompt = input("Enter a prompt (or 'q' to quit): ").strip()
    if prompt.lower() in ("q", "quit", "exit"):
        break
    if not prompt:
        continue
    print()
    print(generate(prompt))
    print()