#!/usr/bin/env python3
"""共享层：模型单例 + embedding 磁盘缓存。

被 run_sample.py / run_probe.py 复用。核心思想：
  - 模型只加载一次（6.3s），之后每次前向只要 0.3s
  - embedding 按 (report_hash, side, key) 缓存到磁盘，重复任务直接命中
  - 同一报告的 test 序列全局唯一、每个 train 样本唯一 → 缓存命中率极高
"""
import hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

CACHE_ROOT = Path(os.environ.get(
    "TTAV_CACHE_ROOT",
    str(Path(os.environ.get("TTAV_ROOT", "/mnt/nvme0n1/shinan/eif_7b")) / "cache/embeddings")))
_MODELS = {}          # adapter_path -> (model, tokenizer)


def get_model(base_path, adapter_path, dtype_name="bfloat16", device="cuda:0"):
    """模型单例：同一 adapter 只加载一次。"""
    key = str(adapter_path)
    if key in _MODELS:
        return _MODELS[key]
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[dtype_name]
    print(f"[model] loading {Path(adapter_path).name} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval().to(device)
    tok = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    _MODELS[key] = (model, tok)
    return model, tok


def tokens_to_ids(tokenizer, toks):
    """严格反向编码：单 id + 往返校验 + 字节碎片拦截。任何失败都抛错，不静默。"""
    out = []
    for i, s in enumerate(toks):
        if "�" in s:
            raise ValueError(f"token[{i}]={s!r} 含 \\ufffd(�) 字节碎片，无法安全还原 id")
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"token[{i}]={s!r} 编码得 {len(ids)} 个 id（应为1）: {ids}")
        if tokenizer.decode(ids) != s:
            raise ValueError(f"token[{i}]={s!r} 往返校验失败: {tokenizer.decode(ids)!r}")
        out.append(int(ids[0]))
    return out


def _cache_key(adapter_path, token_ids):
    h = hashlib.sha1()
    h.update(str(adapter_path).encode())
    h.update(np.array(token_ids, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def embed_tokens(model, tokenizer, tokens, adapter_path, use_cache=True):
    """算一段 token 的 last-layer hidden state，带磁盘缓存。返回 (emb[n,3584], ids)。"""
    ids = tokens_to_ids(tokenizer, tokens)
    ck = _cache_key(adapter_path, ids)
    cf = CACHE_ROOT / f"{ck}.npy"
    if use_cache and cf.exists():
        return np.load(cf), ids
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    with torch.no_grad():
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp),
                    output_hidden_states=True, use_cache=False)
    emb = out.hidden_states[-1][0].float().cpu().numpy()
    if use_cache:
        cf.parent.mkdir(parents=True, exist_ok=True)
        np.save(cf, emb)
    return emb, ids


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def resolve_paths(report_path, models_dir):
    """从报告推导 model_name / base_sample_id / adapter 路径。"""
    rep = json.load(open(report_path, encoding="utf-8"))
    em = rep["experiment_meta"]
    model_name = em["model_name"]
    return rep, model_name, f"{model_name}_{em['task_id']}", str(Path(models_dir) / model_name)
