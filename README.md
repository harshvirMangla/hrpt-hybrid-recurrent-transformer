# HRPT: Hybrid Recurrent Pre-trained Transformer

A 345M-parameter language model trained from scratch, combining a gated linear recurrence with standard causal self-attention in every block. Includes a from-scratch optimizer study (AdamW vs Muon vs Muon+XSAM vs HTMuon+XSAM) that motivated the training recipe used for pre-training.

Trained on 1x H100 NVL (96GB) across two pre-training phases plus a Wikipedia fine-tune, for roughly 34-40 GPU-hours total.

## Highlights

- Custom `RecurrentMixer` block: chunked gated linear recurrence (chunk size 16) run in parallel with causal attention and an MLP in each of 20 layers, inspired by Mamba/RWKV-style state-space models but implemented as a simple gated recurrence.
- Multi-Token Prediction (MTP) auxiliary loss with weight tying between the embedding matrix and both LM heads.
- Implementations of Muon (Newton-Schulz orthogonalized updates), XSAM (sharpness-aware minimization with a dynamic perturbation radius), and HTMuon (heavy-tailed singular value scaling) from scratch in `optimizers.py` / `xsam.py`.
- Full training pipeline: streaming data prep from FineWeb-Edu, gradient checkpointing, torch.compile, flash attention (SDPA), PBS job scripts for HPC cluster training.

## Results

### Optimizer study (CIFAR-100, ResNet-18, 200 epochs)

| Optimizer | Best Val Acc | Final Val Loss | Wall Time |
|---|---|---|---|
| AdamW | 54.59% | 3.726 | 559s |
| Muon | 57.41% | 3.603 | 870s |
| Muon + XSAM | 58.61% | 2.355 | 1557s |
| HTMuon + XSAM | **58.92%** | **2.273** | 13235s |

Muon's orthogonalized updates beat AdamW by 2.8pp despite both optimizers reaching near-identical train accuracy, confirming better generalization rather than better fitting. HTMuon+XSAM edges out Muon+XSAM by 0.3pp but costs 8.5x more wall time, so Muon+XSAM was the better cost/accuracy tradeoff and informed the choice to use plain AdamW for the much larger 345M-parameter pre-training run (HTMuon's SVD step does not scale).

Plots: `logs/plots/`

### HRPT pre-training and fine-tuning (345M params, FineWeb-Edu -> Wikipedia)

| Phase | Tokens | Steps | Val Loss | Perplexity |
|---|---|---|---|---|
| Phase 1 pre-train | 2.0B | 1907 | 4.997 | 148 |
| Phase 2 pre-train | +1.6B (3.6B total) | 3560 | **4.798** | **121** |
| Wikipedia fine-tune | +0.3B | 572 | 4.831 | 125 |

Perplexity dropped 51x over Phase 1 alone (7579 -> 148). Total training covered 3.9B tokens, roughly 51% of the Chinchilla-optimal token budget for a model this size, which explains the moderate final perplexity and partially coherent generations.

Plots: `Phase1HRPTresults/plots/`, `Phase2HRPTPretrainresults/plots/`, `Phase2HRPTFinetuneresults/plots/`

## Architecture

Each of the 20 `HRPTBlock` layers applies three sub-modules in sequence, each scaled by a depth-dependent factor that decreases from 1.0 at the input to 0.7 at the output:

```
x = x + alpha * RecurrentMixer(RMSNorm(x))
x = x + alpha * Attention(RMSNorm(x))
x = x + alpha * FFN(RMSNorm(x))
```

- **RecurrentMixer**: a gated linear recurrence (`h = g*h + (1-g)*Wx`) applied over fixed 16-token chunks, giving O(T/16) sequential steps instead of O(T).
- **Attention**: standard multi-head causal self-attention with RoPE and `scaled_dot_product_attention` (flash SDP).
- **MTP head**: an auxiliary head predicting the token two positions ahead, weighted 0.3x against the main next-token loss, sharing weights with the embedding matrix.

| Param | Value |
|---|---|
| Layers | 20 |
| d_model | 1024 |
| Heads / head dim | 16 / 64 |
| FFN dim | 2730 |
| Context length | 2048 |
| Vocab size | 50304 (GPT-2 BPE) |
| Parameters | 345.1M |

Full code: `model_hrpt.py`

## Repo structure

```
model_hrpt.py               HRPT architecture (RecurrentMixer, attention, MTP head)
optimizers.py                Muon and HTMuon implementations
xsam.py                      XSAM (sharpness-aware minimization) wrapper
train.py                     CIFAR-100 / ResNet-18 optimizer bakeoff
train_hrpt.py                HRPT pre-training / fine-tuning loop
data_hrpt.py                 Streaming FineWeb-Edu dataloader
prepare_data.py               Tokenizes and caches pre-training data to disk
prepare_extra.py              Extends a cached dataset with additional tokens
prepare_finetune.py           Tokenizes Wikipedia for fine-tuning
demo.py                       Interactive rich-CLI generation demo (pretrained vs fine-tuned vs baseline)
model_inference.py            Batch generation script for the pre-trained checkpoint
compare_inference.py          Side-by-side pretrained vs fine-tuned generation
hrpt_base_inference.py        Generation script for the small HF-format baseline model
save_hrpt_small.py            Downloads the small baseline model from Hugging Face
hrpt_small/                   Custom HF `modeling_*.py` for the 83M baseline (low-entropy comparison model)
plot*.py                      Plot generation for each results directory
job*.pbs, setup_and_submit.sh  PBS cluster job scripts (generic; edit paths/env for your cluster)
logs/, Phase1HRPTresults/, Phase2HRPTPretrainresults/, Phase2HRPTFinetuneresults/
                              CSV logs, training state, and rendered plots for every run
```

Model checkpoints (`.pt` / `.safetensors`) are not included in this repo due to size. Everything is reproducible from the scripts above given the data prep steps.

## Setup

```bash
pip install -r requirements.txt
```

Data prep and training (adjust `--data-dir` / `--results-dir` as needed):

```bash
python3 prepare_data.py --data-dir ~/hrpt_data
python3 train_hrpt.py --data-dir ~/hrpt_data --results-dir ~/hrpt_results
```

Fine-tuning on Wikipedia:

```bash
python3 prepare_finetune.py --data-dir ~/hrpt_data/finetune
python3 train_hrpt.py --data-dir ~/hrpt_data/finetune --resume --resume-ckpt <pretrain_ckpt> --model-only --total-tokens 300000000
```

The `job_*.pbs` scripts wrap the same commands for a PBS-managed HPC cluster; they assume a conda env named `hrpt` and a single-GPU node.

## License

MIT, see `LICENSE`.