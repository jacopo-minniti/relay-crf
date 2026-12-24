# Relay CRF for DUO

The same DUO DDiT runs twice on the same noisy token sequence at a fixed time. The first pass supplies token logits and contextual hidden states to parallel linear-chain CRFs. Each CRF covers a contiguous block, ranks its top joint paths, and normalizes their scores over the retained paths. At each position, the carry is the weighted sum of the DUO token embeddings from those paths. The second pass adds the layer-normalized carry to its noisy token embeddings and samples from its own vocabulary softmax.

The defaults are a uniform replacement rate of 0.5, 32 tokens per block, 16 candidate tokens per position, and 4 retained paths per block. The CRF ranks paths exactly within the per-position shortlist. The DDiT still attends across the full sequence.

Training sums two token-averaged losses. Cross-entropy trains the second pass to predict the clean tokens. A block CRF negative log likelihood trains the first pass and the transition head. Its loss lattice adds any missing gold token, while the carry uses the original shortlist. With `bptt_steps=0`, gradients stop at the carry before its layer norm. Setting `bptt_steps=1` lets the second-pass loss reach the selected path scores and their token embeddings.

## Train

With PyTorch installed, run from the checkout or install the package with `python -m pip install -e .`. Save pretokenized sequences with `torch.save(tokens, "train.pt")`, where `tokens` is an int32 or int64 tensor of shape `[rows, length]`. The CLI also accepts a saved dict with `input_ids` and an optional `attention_mask` of the same shape. Each row is one training sequence, typically 1,024 tokens. The file is memory-mapped.

```sh
python -m relay_crf.train --data train.pt --output runs/relay.pt --steps 10000
```

For four BF16-capable GPUs on one Slurm node, put this in your job script after activating your Python environment and changing to the checkout.

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
set -euo pipefail

srun torchrun --standalone --nproc-per-node=4 -m relay_crf.train \
  --data /path/to/train.pt --output /path/to/runs/relay.pt --steps 10000 \
  --batch-size 1 --accumulation-steps 8 --save-every 1000
```

That job uses 32 sequences per optimizer step. Add `--resume` to continue from the latest checkpoint with the same data, rank count, batch settings, and seed. `--steps` is the total number of optimizer updates. The checkpoint stores the model and optimizer and is saved at the requested interval and the final step.

The default model uses DUO-small and a 50,258-token vocabulary. Use `--model-config model.json` for constructor overrides, for example `{"vocab_size": 1024, "duo": {"hidden_size": 64, "n_heads": 4, "n_blocks": 2}}`. For a warm start, `--init-backbone duo.pt` accepts a DUO backbone state dict or a `state_dict` wrapper with `backbone.`-prefixed weights. Run `python -m relay_crf.train --help` for all options.

For a custom loop, call `model.training_loss(batch)` with a batch dict and `model.denoise_step(noisy_tokens)` to sample.

Run the CPU checks with `python -m pip install -e '.[test]'` and `python -m pytest -q`.

The DDiT and CRF transition head are adapted from the local structured-diffusion project. The DDiT originates in [DUO](https://github.com/s-sahoo/duo). The additive layer-normalized carry follows the local RELAY implementation. See [LICENSE](LICENSE) and [LICENSE-APACHE](LICENSE-APACHE).
