from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

model_id = "NNEngine/TinyWay-1.1.0"
save_path = "hrpt_small"

print("Downloading...")
config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
mdl = AutoModelForCausalLM.from_pretrained(model_id, config=config, trust_remote_code=True)

print(f"Saving to ./{save_path}/")
mdl.save_pretrained(save_path)
tok.save_pretrained(save_path)
config.save_pretrained(save_path)
print("Done.")