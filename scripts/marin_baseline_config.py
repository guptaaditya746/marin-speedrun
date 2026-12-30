"""Settings, FLOP count and learning-rate schedule of Marin's nano_arch_ablations/00_baseline.

Standard library only, so CI can test the FLOP count without torch.
Every value is copied from Marin commit e28e7ca202303ea701042efd5603ebb53809684a:
  experiments/speedrun/nano_arch_ablations/00_baseline/main.py  (ModelConfig, build_train_config)
  lib/marin/src/marin/speedrun/speedrun.py                       (compute_model_flops)
  lib/levanter/src/levanter/optim/config.py                      (lr_scheduler)
"""

MARIN_COMMIT = "e28e7ca202303ea701042efd5603ebb53809684a"

MODEL = dict(
    vocab_size=128_256,  # Llama 3 tokenizer
    hidden_dim=512,
    num_layers=6,
    num_heads=8,
    num_kv_heads=8,
    max_seq_len=2048,
    layer_norm_eps=1e-5,
    initializer_std=0.02,
    rope_theta=10_000.0,
)
MODEL["head_dim"] = MODEL["hidden_dim"] // MODEL["num_heads"]
MODEL["intermediate_dim"] = 4 * MODEL["hidden_dim"]

TRAIN = dict(
    batch_size=128,  # sequences per step
    seq_len=2048,
    num_train_steps=1000,
    # GrugMuonConfig
    learning_rate=0.02,  # Muon (2D hidden matrices)
    adam_lr=0.0064,  # AdamW (embedding, output projection, norm weights)
    weight_decay=0.0,
    min_lr_ratio=0.1,
    warmup=0,
    decay=0.5,  # linear decay over the last 50% of steps
    momentum=0.95,
    nesterov=True,
    backend_steps=5,
    muon_epsilon=1e-5,
    beta1=0.8,
    beta2=0.95,
    epsilon=1e-15,
    max_grad_norm=1.0,  # applied to the AdamW group only
)

# The public leaderboard entry (speedrun repo data/runs.json, run "nano_arch_ablations/00_baseline")
LEADERBOARD = dict(bpb=1.3159953355789185, model_flops=1.52995325018112e17, model_size=150_215_168)


def flops_per_token(m=MODEL):
    """Forward FLOPs per token, exactly as ModelConfig.flops_per_token in Marin's main.py."""
    d, h, n, kv, s = m["hidden_dim"], m["head_dim"], m["num_heads"], m["num_kv_heads"], m["max_seq_len"]
    mlp = 2 * 2 * d * m["intermediate_dim"]
    qkv_proj = 2 * d * (n * h + 2 * kv * h)
    dense_proj = 2 * d * d
    key_query_logits = 2 * s**2 * n * h
    mask = 3 * s**2 * n
    mask_value = 2 * s**2 * h * n
    attn = (key_query_logits + mask + mask_value) / s
    lm_head = 2 * d * m["vocab_size"]
    return m["num_layers"] * (mlp + qkv_proj + dense_proj + attn) + lm_head


def total_tokens(t=TRAIN):
    return t["batch_size"] * t["num_train_steps"] * t["seq_len"]


def model_flops(m=MODEL, t=TRAIN):
    """speedrun.py: 3 x forward FLOPs per token (forward + backward) x training tokens."""
    return 3 * flops_per_token(m) * total_tokens(t)


def trainable_params(m=MODEL):
    """ModelConfig.total_trainable_params (untied input and output embeddings)."""
    d, h, n, kv = m["hidden_dim"], m["head_dim"], m["num_heads"], m["num_kv_heads"]
    attn = d * h * n + 2 * d * h * kv + h * n * d
    mlp = 2 * d * m["intermediate_dim"]
    return m["num_layers"] * (attn + mlp + 2 * d) + d + 2 * m["vocab_size"] * d


def lr_factor(step, t=TRAIN):
    """Levanter lr_scheduler with warmup=0, decay=0.5, linear, min_lr_ratio=0.1.

    Constant for the first half, then linear from 1.0 to min_lr_ratio over the second half.
    """
    n = t["num_train_steps"]
    decay_steps = int(round(t["decay"] * n))
    stable = n - t["warmup"] - decay_steps
    if step < stable:
        return 1.0
    frac = min(step - stable, decay_steps) / decay_steps
    return 1.0 + (t["min_lr_ratio"] - 1.0) * frac


if __name__ == "__main__":
    print(f"flops/token {flops_per_token():.0f}, params {trainable_params()}, model FLOPs {model_flops():.6e}")
