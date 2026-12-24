import json
import subprocess
import sys

import torch


def test_cli_resume_matches_uninterrupted_training(tmp_path):
    data = tmp_path / "train.pt"
    config = tmp_path / "model.json"
    tokens = torch.arange(35, dtype=torch.int32).reshape(7, 5) % 11
    torch.save({"input_ids": tokens, "attention_mask": tokens.ne(0)}, data)
    config.write_text(json.dumps({
        "vocab_size": 11,
        "duo": {"hidden_size": 8, "cond_dim": 4, "n_heads": 2, "n_blocks": 1},
        "candidate_k": 3,
    }))
    command = [
        sys.executable, "-m", "relay_crf.train", "--device", "cpu",
        "--data", str(data), "--batch-size", "2", "--accumulation-steps", "2",
    ]

    def run(output, steps, *options):
        subprocess.run(
            [*command, "--output", str(output), "--steps", str(steps), *options],
            check=True,
            capture_output=True,
            text=True,
        )
        return torch.load(output, weights_only=True)

    resumed_path = tmp_path / "resumed.pt"
    first = run(resumed_path, 1, "--model-config", str(config))
    resumed = run(resumed_path, 3, "--resume")
    uninterrupted = run(tmp_path / "full.pt", 3, "--model-config", str(config))
    assert first["step"] == 1
    assert resumed["step"] == uninterrupted["step"] == 3
    torch.testing.assert_close(resumed["model"], uninterrupted["model"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["optimizer"], uninterrupted["optimizer"], rtol=0, atol=0)
