"""PyTorch port of Marin's speedrun entry nano_arch_ablations/00_baseline, scored on Paloma c4_en val.

Steps (each one a subcommand):
  prep       tokenize the FineWeb-Edu training text and Paloma c4_en val with the Llama 3.1 tokenizer
  train      train one seed (checkpoints every --ckpt-every steps, resumes automatically), evaluate on the way
  summarize  collect the per-seed runs into results/leaderboard_baseline.json

Data and checkpoints live in DATA (outside the repo). Needs torch >= 2.8 (flex attention, mm out_dtype),
numpy, pyarrow, tokenizers and transformers (prep only). See docs/experiment-log.md for the commands.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from marin_baseline_config import (  # noqa: E402
    LEADERBOARD, MARIN_COMMIT, MODEL, TRAIN, flops_per_token, lr_factor, model_flops, total_tokens, trainable_params)

BOS, EOS = 128000, 128001  # Llama 3.1 <|begin_of_text|>, <|end_of_text|>
REVISIONS = dict(
    tokenizer=("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    fineweb_edu=("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"),
    paloma=("allenai/paloma", "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"),
)
FWE_FILE = "sample/10BT/000_00000.parquet"
DATA_SEED = 42  # Marin's default_speedrun sets data_seed=42 for every speedrun


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- data


def bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet (Llama 3 uses the same one): byte -> printable char."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def exact_byte_table(tok):
    """True UTF-8 byte length of every token (byte-level BPE: each char of the token string is one byte)."""
    inverse = {c: b for b, c in bytes_to_unicode().items()}
    table = np.zeros(MODEL["vocab_size"], dtype=np.int32)
    added = tok.get_added_tokens_decoder()
    special = set(added)
    for i in range(MODEL["vocab_size"]):
        if i in special:
            continue
        s = tok.id_to_token(i)
        table[i] = len(bytes(inverse[c] for c in s))
    return table


def marin_byte_table(tok_dir):
    """Levanter's byte_length_of_token (utils/hf_utils.py), copied: decode('.' + token) minus one byte.

    Special tokens count 0 bytes. Tokens that are an incomplete UTF-8 sequence decode to U+FFFD (3 bytes),
    so this table can differ from the exact one."""
    import re

    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(tok_dir)
    special = set(t.all_special_ids)
    extra = t(".", add_special_tokens=False)["input_ids"][0]
    table = np.zeros(MODEL["vocab_size"], dtype=np.int32)
    for i in range(MODEL["vocab_size"]):
        rep = t.convert_ids_to_tokens(i)
        if i in special:
            table[i] = 0
        elif m := re.match(r"<0x([0-9A-Fa-f]+)>", rep):
            table[i] = len(bytes.fromhex(m.group(1)))
        else:
            table[i] = len(t.decode([extra, i]).encode("utf-8")) - 1
    return table, sorted(special)


def prep(args):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    data = Path(args.data)
    tok = Tokenizer.from_file(str(data / "tok" / "tokenizer.json"))
    meta = dict(revisions={k: dict(repo=r, revision=s) for k, (r, s) in REVISIONS.items()})

    # Paloma c4_en val: [BOS] text [EOS] per document, files in name order (as Marin tokenizes val*.jsonl.gz)
    files = sorted((data / "paloma" / "c4_en" / "val").glob("val*.jsonl.gz"))
    texts = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            texts += [json.loads(line)["text"] for line in fh]
    enc = tok.encode_batch(texts, add_special_tokens=False)
    exact = exact_byte_table(tok)
    stream = []
    for t, e in zip(texts, enc):
        ids = e.ids
        assert int(exact[ids].sum()) == len(t.encode("utf-8")), "exact byte table must reproduce the UTF-8 length"
        stream += [BOS, *ids, EOS]
    np.array(stream, dtype=np.uint32).tofile(data / "paloma_c4_en_val.u32")
    marin, special = marin_byte_table(str(data / "tok"))
    np.save(data / "bytes_marin.npy", marin)
    np.save(data / "bytes_exact.npy", exact)
    meta["paloma_c4_en_val"] = dict(
        files=[f.name for f in files], file_sha256={f.name: sha256(f) for f in files}, documents=len(texts),
        utf8_bytes=sum(len(t.encode("utf-8")) for t in texts), tokens_with_bos_eos=len(stream))
    meta["byte_tables"] = dict(marin_special_ids=special, tokens_where_tables_differ=int((marin != exact).sum()))
    print("paloma", meta["paloma_c4_en_val"]["documents"], "docs", len(stream), "tokens", flush=True)

    # FineWeb-Edu sample-10BT, first file, documents in file order until 128,000 x 2048 tokens are reached
    need = total_tokens()
    path = data / "fwe" / FWE_FILE
    pf = pq.ParquetFile(path)
    out = open(data / "fwe_train.u32", "wb")
    n_tok = n_doc = 0
    groups = 0
    for g in range(pf.metadata.num_row_groups):
        rows = pf.read_row_group(g, columns=["text"])["text"].to_pylist()
        groups += 1
        for e in tok.encode_batch(rows, add_special_tokens=False):
            arr = np.array([BOS, *e.ids, EOS], dtype=np.uint32)
            arr.tofile(out)
            n_tok += len(arr)
            n_doc += 1
            if n_tok >= need:
                break
        if n_tok >= need:
            break
        if g % 50 == 0:
            print("fwe row group", g, n_tok, flush=True)
    out.close()
    meta["fineweb_edu"] = dict(file=FWE_FILE, file_sha256=sha256(path), row_groups_read=groups, documents=n_doc,
                               tokens_written=n_tok, tokens_used=need)
    meta["train_tokens_sha256"] = sha256(data / "fwe_train.u32")
    meta["paloma_tokens_sha256"] = sha256(data / "paloma_c4_en_val.u32")
    (data / "prep.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


# ----------------------------------------------------------------------------- model

def _torch():
    import torch
    return torch


def mm32(a, b):
    """a @ b with float32 output. bf16 inputs on GPU keep bf16 tensor cores but return fp32 (no rounding)."""
    torch = _torch()
    if a.dtype == torch.bfloat16 and a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


def make_linear_ce():
    """Cross-entropy of (h @ W) computed in chunks, so the full logits never exist at once.

    forward returns the weighted SUM of per-token losses (nats) and stores the gradients for backward.
    Same maths as Levanter's fused_linear_softmax_cross_entropy_loss (logits accumulated in fp32)."""
    torch = _torch()

    class LinearCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h, w, targets, weights, chunk):
            wc = w.to(h.dtype)
            gh = torch.empty_like(h)
            gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            total = torch.zeros((), dtype=torch.float32, device=h.device)
            for i in range(0, h.shape[0], chunk):
                hc, t, wt = h[i:i + chunk], targets[i:i + chunk], weights[i:i + chunk].float()
                logits = mm32(hc, wc)
                tgt = logits.gather(1, t[:, None])[:, 0]
                mx = logits.amax(dim=-1, keepdim=True)
                p = logits.sub_(mx).exp_()  # in place: no second logits-sized buffer
                z = p.sum(dim=-1, keepdim=True)
                lse = (mx + z.log())[:, 0]
                total += ((lse - tgt) * wt).sum()
                p.div_(z)  # softmax
                p[torch.arange(len(t), device=t.device), t] -= 1.0
                p.mul_(wt[:, None])
                pc = p.to(h.dtype)
                gh[i:i + chunk] = mm32(pc, wc.t()).to(h.dtype)
                gw += mm32(hc.t(), pc)
                del logits, p, pc
            ctx.save_for_backward(gh, gw)
            return total

        @staticmethod
        def backward(ctx, g):
            gh, gw = ctx.saved_tensors
            return gh * g.to(gh.dtype), gw * g, None, None, None

    return LinearCE.apply


def per_token_loss(h, w, targets, chunk):
    """Per-token cross-entropy in nats (no gradient), chunked like the training loss."""
    torch = _torch()
    wc = w.to(h.dtype)
    out = []
    with torch.no_grad():
        for i in range(0, h.shape[0], chunk):
            logits = mm32(h[i:i + chunk], wc)
            tgt = logits.gather(1, targets[i:i + chunk, None])[:, 0]
            mx = logits.amax(dim=-1, keepdim=True)
            lse = (mx + logits.sub_(mx).exp_().sum(dim=-1, keepdim=True).log())[:, 0]
            out.append(lse - tgt)
    return torch.cat(out)


def bits_per_byte(loss_nats_sum, n_bytes):
    """BPB = total bits / total bytes (not a mean of per-batch ratios)."""
    return loss_nats_sum / math.log(2) / n_bytes


def build_model(seed, device, use_flex=True):
    torch = _torch()
    from torch import nn

    m = MODEL
    D, V, I, H, Dh = m["hidden_dim"], m["vocab_size"], m["intermediate_dim"], m["num_heads"], m["head_dim"]
    std = m["initializer_std"]
    gen = torch.Generator().manual_seed(seed)

    def w(*shape):
        t = torch.empty(*shape)
        # jax.random.truncated_normal(-3, 3) * std; torch's version samples with the global RNG, so fork it
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(torch.randint(0, 2**62, (1,), generator=gen)))
            nn.init.trunc_normal_(t, mean=0.0, std=std, a=-3 * std, b=3 * std)
        return nn.Parameter(t)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.rms_attn = nn.Parameter(torch.ones(D))
            self.w_q, self.w_k, self.w_v, self.w_o = w(D, H * Dh), w(D, H * Dh), w(D, H * Dh), w(H * Dh, D)
            self.rms_mlp = nn.Parameter(torch.ones(D))
            self.mlp_up, self.mlp_down = w(D, I), w(I, D)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embed = w(V, D)
            self.output_proj = w(D, V)
            self.blocks = nn.ModuleList([Block() for _ in range(m["num_layers"])])
            self.final_norm = nn.Parameter(torch.ones(D))
            S = m["max_seq_len"]
            half = Dh // 2
            inv = 1.0 / (m["rope_theta"] ** (torch.arange(half, dtype=torch.float32) / half))
            ang = torch.arange(S, dtype=torch.float32)[:, None] * inv[None, :]
            self.register_buffer("cos", ang.cos(), persistent=False)
            self.register_buffer("sin", ang.sin(), persistent=False)

    model = Transformer().to(device)
    bf = torch.bfloat16
    eps = m["layer_norm_eps"]

    def rms(x, weight):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (xf * weight.to(bf).float()).to(x.dtype)

    def rope(x):  # x: B S H Dh, split-half rotation as in Marin
        S = x.shape[1]
        cos, sin = model.cos[None, :S, None, :], model.sin[None, :S, None, :]
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

    if use_flex:
        from torch.nn.attention.flex_attention import flex_attention
        flex = torch.compile(flex_attention, dynamic=False)

    def attend(q, k, v, mask):
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # B H S Dh
        if use_flex:
            o = flex(q, k, v, block_mask=mask)
        else:
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return o.transpose(1, 2)

    def body(tokens, mask):
        """tokens (B, S) -> final-normed hidden states (B*S, D) in bf16; parameters cast to bf16 (p=f32, c=bf16)."""
        B, S = tokens.shape
        x = model.token_embed.to(bf)[tokens]
        for blk in model.blocks:
            h = rms(x, blk.rms_attn).view(B * S, D)
            q = (h @ blk.w_q.to(bf)).view(B, S, H, Dh)
            k = (h @ blk.w_k.to(bf)).view(B, S, H, Dh)
            v = (h @ blk.w_v.to(bf)).view(B, S, H, Dh)
            q, k = rope(q), rope(k)
            a = attend(q, k, v, mask).reshape(B * S, D)
            x = x + (a @ blk.w_o.to(bf)).view(B, S, D)
            h = rms(x, blk.rms_mlp).view(B * S, D)
            x = x + (torch.relu(h @ blk.mlp_up.to(bf)) @ blk.mlp_down.to(bf)).view(B, S, D)
        return rms(x, model.final_norm).view(B * S, D)

    return model, body


def doc_mask(tokens, use_flex=True):
    """Causal attention that does not cross documents: a new document starts after each EOS (Levanter's
    block_cross_document_attention=True)."""
    torch = _torch()
    B, S = tokens.shape
    starts = torch.zeros_like(tokens)
    starts[:, 1:] = (tokens[:, :-1] == EOS).long()
    seg = starts.cumsum(1)
    if not use_flex:
        causal = torch.ones(S, S, dtype=torch.bool, device=tokens.device).tril()
        return (causal[None] & (seg[:, :, None] == seg[:, None, :]))[:, None]
    from torch.nn.attention.flex_attention import create_block_mask

    def mod(b, h, q, kv):
        return (q >= kv) & (seg[b, q] == seg[b, kv])

    return create_block_mask(mod, B, None, S, S, device=tokens.device)


def targets_and_weights(tokens):
    """Labels are tokens shifted left; the last position of each window has weight 0 (Levanter causal_loss_mask)."""
    torch = _torch()
    tgt = torch.roll(tokens, -1, dims=1)
    wt = torch.ones_like(tokens, dtype=torch.float32)
    wt[:, -1] = 0.0
    return tgt.reshape(-1), wt.reshape(-1)


# ----------------------------------------------------------------------------- optimizer

NS_QUINTIC = [(4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
              (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012)]


def newton_schulz(g, steps, eps):
    x = g.float()
    x = x / (x.norm() + eps)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.t()
    for i in range(steps):
        a, b, c = NS_QUINTIC[i % len(NS_QUINTIC)]
        A = x @ x.t()
        x = a * x + (b * A + c * A @ A) @ x
    return x.t() if tr else x


class GrugMuon:
    """Levanter GrugMuonConfig: Muon for 2D hidden matrices, Adam for embedding, output projection and norms.

    Muon: buf = m*buf + g; nesterov update m*buf + g; Newton-Schulz (quintic, 5 steps);
    scale sqrt(max(1, fan_out/fan_in)); no clipping, no weight decay.
    Adam: clip the Adam group's global gradient norm to 1, Adam(0.8, 0.95, eps 1e-15) with bias correction."""

    def __init__(self, muon_params, adam_params):
        torch = _torch()
        self.muon, self.adam = muon_params, adam_params
        self.buf = [torch.zeros_like(p) for p in self.muon]
        self.m = [torch.zeros_like(p) for p in self.adam]
        self.v = [torch.zeros_like(p) for p in self.adam]
        self.t = 0

    def step(self, step_index):
        torch = _torch()
        T = TRAIN
        f = lr_factor(step_index)
        lr, alr = T["learning_rate"] * f, T["adam_lr"] * f
        with torch.no_grad():
            for p, buf in zip(self.muon, self.buf):
                buf.mul_(T["momentum"]).add_(p.grad)
                u = buf * T["momentum"] + p.grad if T["nesterov"] else buf
                u = newton_schulz(u, T["backend_steps"], T["muon_epsilon"])
                fan_in, fan_out = p.shape
                p.add_(u, alpha=-lr * math.sqrt(max(1.0, fan_out / fan_in)))
            grads = [p.grad for p in self.adam]
            norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
            clip = torch.where(norm < T["max_grad_norm"], torch.ones_like(norm), T["max_grad_norm"] / norm)
            self.t += 1
            b1, b2 = T["beta1"], T["beta2"]
            c1, c2 = 1 - b1**self.t, 1 - b2**self.t
            for p, g, m, v in zip(self.adam, grads, self.m, self.v):
                g = g * clip
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.add_((m / c1) / ((v / c2).sqrt() + T["epsilon"]), alpha=-alr)
        return float(norm)

    def state_dict(self):
        return dict(buf=self.buf, m=self.m, v=self.v, t=self.t)

    def load_state_dict(self, s):
        for dst, src in ((self.buf, s["buf"]), (self.m, s["m"]), (self.v, s["v"])):
            for a, b in zip(dst, src):
                a.copy_(b)
        self.t = s["t"]


# ----------------------------------------------------------------------------- train / eval


def evaluate(body, model, val, tables, micro, chunk, use_flex, device, max_windows=None):
    """Paloma c4_en val: concatenated documents cut into 2048-token windows (remainder dropped)."""
    torch = _torch()
    S = MODEL["max_seq_len"]
    n = len(val) // S
    if max_windows:
        n = min(n, max_windows)
    windows = torch.from_numpy(val[: n * S].astype(np.int64)).view(n, S)
    loss_sum = 0.0
    tok = 0.0
    byte_sum = {k: 0.0 for k in tables}
    batches = []  # Marin-style per-batch (128 windows) running mean, weighted by tokens (issue 10968)
    cur = dict(loss=0.0, tok=0.0, bytes=0.0)
    with torch.no_grad():
        for i in range(0, n, micro):
            x = windows[i:i + micro].to(device)
            tgt, wt = targets_and_weights(x)
            h = body(x, doc_mask(x, use_flex))
            lt = per_token_loss(h, model.output_proj, tgt, chunk) * wt
            l, c = float(lt.double().sum()), float(wt.sum())
            loss_sum += l
            tok += c
            for k, t in tables.items():
                byte_sum[k] += float((t[tgt].double() * wt).sum())
            cur["loss"] += l
            cur["tok"] += c
            cur["bytes"] += float((tables["marin"][tgt].double() * wt).sum())
            if (i + micro) % 128 == 0 or i + micro >= n:
                batches.append(dict(cur))
                cur = dict(loss=0.0, tok=0.0, bytes=0.0)
    mean = tot = 0.0
    for b in batches:  # Levanter RunningMean of per-batch bpb with token weights
        tot += b["tok"]
        mean += (b["loss"] / b["bytes"] / math.log(2) - mean) * b["tok"] / tot
    return dict(windows=n, target_tokens=tok, loss_nats_per_token=loss_sum / tok,
                bpb=bits_per_byte(loss_sum, byte_sum["marin"]),
                bpb_exact_bytes=bits_per_byte(loss_sum, byte_sum["exact"]),
                bpb_marin_batch_mean=mean,
                bytes_marin=byte_sum["marin"], bytes_exact=byte_sum["exact"])


def train(args):
    torch = _torch()
    from gpu import one_gpu

    torch.set_num_threads(args.threads)
    gpu = one_gpu()
    if args.mem_gib:
        torch.cuda.set_per_process_memory_fraction(args.mem_gib / gpu["memory_gib"])
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    data = Path(args.data)
    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    S, B = TRAIN["seq_len"], TRAIN["batch_size"]
    steps = args.steps or TRAIN["num_train_steps"]
    n_win = total_tokens() // S
    stream = np.memmap(data / "fwe_train.u32", dtype=np.uint32, mode="r")
    windows = stream[: n_win * S].reshape(n_win, S)
    order = np.random.default_rng(DATA_SEED).permutation(n_win)
    val = np.fromfile(data / "paloma_c4_en_val.u32", dtype=np.uint32)
    tables = {k: torch.from_numpy(np.load(data / f"bytes_{k}.npy").astype(np.float64)).to(device)
              for k in ("marin", "exact")}

    model, body = build_model(args.seed, device, use_flex=not args.no_flex)
    if not args.no_compile:
        body = torch.compile(body, dynamic=False)
    blocks = list(model.blocks)
    muon = [p for b in blocks for p in (b.w_q, b.w_k, b.w_v, b.w_o, b.mlp_up, b.mlp_down)]
    adam = [model.token_embed, model.output_proj, model.final_norm] + [p for b in blocks for p in (b.rms_attn, b.rms_mlp)]
    assert sum(p.numel() for p in muon + adam) == trainable_params()
    opt = GrugMuon(muon, adam)
    ce = make_linear_ce()

    log = dict(train=[], evals=[], wall=[])
    start = 0
    ck = run / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        start, log = s["step"], s["log"]
        print(f"resumed at step {start}", flush=True)

    def save(step):
        tmp = run / "ckpt.tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, log=log, seed=args.seed), tmp)
        os.replace(tmp, ck)

    def do_eval(step):
        t0 = time.time()
        r = evaluate(body, model, val, tables, args.micro, args.chunk, not args.no_flex, device, args.eval_windows)
        r.update(step=step, model_flops=3 * flops_per_token() * step * B * S, seconds=time.time() - t0)
        log["evals"].append(r)
        print(f"eval step {step}: bpb {r['bpb']:.4f} (exact bytes {r['bpb_exact_bytes']:.4f}, "
              f"Marin batch-mean {r['bpb_marin_batch_mean']:.4f}) {r['seconds']:.0f}s", flush=True)

    eval_at = set(args.eval_at) | {steps}
    total_w = float(B * (S - 1))
    t_seg = time.time()
    for step in range(start, steps):
        if args.stop_at and time.time() > args.stop_at:
            save(step)
            print(f"stop time reached, saved at step {step}", flush=True)
            return
        t0 = time.time()
        idx = np.sort(order[step * B:(step + 1) * B])
        batch = torch.from_numpy(windows[idx].astype(np.int64))
        loss_sum = 0.0
        for i in range(0, B, args.micro):
            x = batch[i:i + args.micro].to(device, non_blocking=True)
            tgt, wt = targets_and_weights(x)
            h = body(x, doc_mask(x, not args.no_flex))
            l = ce(h, model.output_proj, tgt, wt, args.chunk) / total_w
            l.backward()
            loss_sum += float(l.detach())
        gnorm = opt.step(step)
        for p in muon + adam:
            p.grad = None
        torch.cuda.synchronize()
        dt = time.time() - t0
        log["train"].append(dict(step=step, loss=loss_sum, adam_grad_norm=gnorm, seconds=dt,
                                 tokens_per_s=B * S / dt))
        if step % 10 == 0 or step < 5:
            print(f"step {step} loss {loss_sum:.4f} gnorm {gnorm:.3f} {dt:.2f}s {B * S / dt:,.0f} tok/s "
                  f"max mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if not math.isfinite(loss_sum):
            raise RuntimeError("loss is not finite")
        if step + 1 in eval_at:
            do_eval(step + 1)
        if (step + 1) % args.ckpt_every == 0 or step + 1 == steps:
            save(step + 1)
    log["wall"].append(time.time() - t_seg)
    out = dict(seed=args.seed, steps=steps, gpu=gpu, torch=torch.__version__, micro_batch=args.micro,
               loss_chunk=args.chunk, flex_attention=not args.no_flex, compiled=not args.no_compile,
               max_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), log=log)
    (run / "run.json").write_text(json.dumps(out))
    print("done", json.dumps(log["evals"][-1]), flush=True)


def summarize(args):
    data = Path(args.data)
    prep_meta = json.loads((data / "prep.json").read_text())
    runs = []
    for d in sorted((data / "runs").glob("seed*")):
        f = d / "run.json"
        if f.exists():
            r = json.loads(f.read_text())
        elif (d / "ckpt.pt").exists():  # stopped before the end: keep its learning curve, marked partial
            import torch
            c = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
            if not c["log"]["evals"]:
                continue
            first = json.loads(next((data / "runs").glob("seed*/run.json")).read_text())
            r = dict(seed=c["seed"], steps=c["step"], gpu=first["gpu"], torch=torch.__version__,
                     micro_batch=first["micro_batch"], max_memory_gib=None, log=c["log"], partial=True)
        else:
            continue
        tr = r["log"]["train"]
        tps = [t["tokens_per_s"] for t in tr[5:]] or [t["tokens_per_s"] for t in tr]
        runs.append(dict(
            seed=r["seed"], steps=r["steps"], partial=r.get("partial", False), gpu=r["gpu"], torch=r["torch"], micro_batch=r["micro_batch"],
            max_memory_gib=r["max_memory_gib"], final=r["log"]["evals"][-1],
            learning_curve=[dict(step=e["step"], model_flops=e["model_flops"], bpb=e["bpb"]) for e in r["log"]["evals"]],
            train_loss_every_10=[round(t["loss"], 4) for t in tr[::10]],
            median_tokens_per_s=float(np.median(tps)), train_seconds=float(sum(t["seconds"] for t in tr)),
        ))
    full = [x for x in runs if x["steps"] == TRAIN["num_train_steps"]]
    bpbs = [x["final"]["bpb"] for x in full]
    target = LEADERBOARD["bpb"]
    summary = dict(n_full_seeds=len(full))
    if bpbs:
        mean = float(np.mean(bpbs))
        summary.update(mean_bpb=mean, min_bpb=min(bpbs), max_bpb=max(bpbs),
                       std_bpb=float(np.std(bpbs, ddof=1)) if len(bpbs) > 1 else None,
                       mean_minus_leaderboard=mean - target,
                       within_0_015=abs(mean - target) <= 0.015,
                       decision=("rule met" if abs(mean - target) <= 0.015 else "rule not met") if len(bpbs) >= 3
                       else "preliminary: fewer than 3 seeds, the decision rule is not evaluated")
    lb = json.loads(Path(args.runs_json).read_text())
    board = [dict(run_name=x["run_name"], model_flops=x["model_flops"], bpb=x["eval_paloma_c4_en_bpb"],
                  model_size=x["model_size"]) for x in lb if x.get("eval_paloma_c4_en_bpb") is not None]
    res = dict(
        task="Reproduce Marin speedrun entry nano_arch_ablations/00_baseline in PyTorch",
        marin_commit=MARIN_COMMIT,
        leaderboard_entry=dict(run_name="nano_arch_ablations/00_baseline", bpb=target,
                               model_flops=LEADERBOARD["model_flops"], model_size=LEADERBOARD["model_size"]),
        our_config=dict(model=MODEL, train=TRAIN, flops_per_token=flops_per_token(), model_flops=model_flops(),
                        trainable_params=trainable_params(), training_tokens=total_tokens(), data_seed=DATA_SEED),
        metric="Paloma c4_en val bits per byte = total bits / total bytes; bytes from Levanter's per-token byte table",
        data=prep_meta,
        decision_rule="works if the mean of 3 seeds is within 0.015 BPB of 1.3160",
        summary=summary, runs=runs,
        leaderboard_runs_json=dict(source="github.com/marin-community/speedrun data/runs.json",
                                   commit=args.runs_commit, sha256=args.runs_sha256, runs=board),
    )
    Path(args.result).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("data")
    a = sub.add_parser("train")
    a.add_argument("data")
    a.add_argument("out")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps", type=int, default=0, help="0 = the full 1,000 steps")
    a.add_argument("--micro", type=int, default=8, help="sequences per micro-batch (gradient accumulation)")
    a.add_argument("--chunk", type=int, default=2048, help="tokens per chunk of the output-layer loss")
    a.add_argument("--eval-at", type=int, nargs="*", default=[50, 100, 200, 300, 400, 500, 600, 700, 800, 900])
    a.add_argument("--eval-windows", type=int, default=0, help="0 = all of Paloma c4_en val")
    a.add_argument("--ckpt-every", type=int, default=50)
    a.add_argument("--threads", type=int, default=3)
    a.add_argument("--mem-gib", type=float, default=9.0, help="hard cap on this process's GPU memory")
    a.add_argument("--stop-at", type=float, default=0, help="unix time: save and stop before this")
    a.add_argument("--no-flex", action="store_true")
    a.add_argument("--no-compile", action="store_true")
    a = sub.add_parser("summarize")
    a.add_argument("data")
    a.add_argument("result")
    a.add_argument("--runs-json", required=True)
    a.add_argument("--runs-commit", required=True)
    a.add_argument("--runs-sha256", required=True)
    args = p.parse_args()
    dict(prep=prep, train=train, summarize=summarize)[args.cmd](args)


if __name__ == "__main__":
    main()
