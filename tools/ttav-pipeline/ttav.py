#!/usr/bin/env python3
"""TTAV bundle 生成流水线 —— 统一入口。

场景 1：新报告进来，生成普通 bundle（UMAP）
    ttav.py sample --report <json>              # 单个
    ttav.py sample --all                        # 扫描 inbox 里所有未处理的

场景 2：生成 probe bundle（PCA，按 test_target_index + train_sample_id）
    ttav.py probe --report <json> --test-target 102 --train 4763
    ttav.py probe --report <json> --top 3       # 每个 test 组自动取 cos_sim top-3
    ttav.py probe --report <json> --list        # 只列出有哪些 (test组, train) 组合，不计算

场景 3：查看状态 / 传输
    ttav.py status                              # 有哪些报告、已生成什么、缺什么
    ttav.py push                                # 打印传输命令（密码认证需人工执行）
"""
import argparse, itertools, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from embed_cache import (get_model, embed_tokens, cosine, resolve_paths, CACHE_ROOT)

def _env(name, default):
    """路径可用环境变量覆盖；默认值是生成机 shinan@ubuntu 上的位置。
    换机器时 export TTAV_ROOT=... 等即可，无需改代码。"""
    return Path(os.environ.get(name, default))


ROOT = _env("TTAV_ROOT", "/mnt/nvme0n1/shinan/eif_7b")
INBOX = _env("TTAV_INBOX", "/home/shinan/eif_corre")        # 新报告投递处
SAMPLES = _env("TTAV_SAMPLES", str(ROOT / "samples"))        # 标准化后的报告库
BASE_MODEL = _env("TTAV_BASE_MODEL", str(ROOT / "model/Qwen2.5-Coder-7B-Instruct"))
MODELS_DIR = _env("TTAV_MODELS_DIR", str(ROOT / "model/go_single/models"))
DELIVER = _env("TTAV_DELIVER", "/home/shinan/eif_bundles_out")            # 普通 bundle 交付
DELIVER_PROBE = _env("TTAV_DELIVER_PROBE", "/home/shinan/eif_bundles_probe_v2")  # probe 交付
REMOTE = os.environ.get("TTAV_REMOTE", "root@1.94.115.154")
REMOTE_BUNDLES = os.environ.get(
    "TTAV_REMOTE_BUNDLES", "/root/project/Empirical-Influence-Function/ttav_bundles_real/")
REMOTE_PROGRESS = os.environ.get("TTAV_REMOTE_PROGRESS", "/root/project/progress/")

PROBE_CLASSES = ["train_context", "train_source", "train_target",
                 "test_context", "test_source", "test_target"]
PREFIX = {0: "TC", 1: "TS", 2: "TT", 3: "XC", 4: "XS", 5: "XT"}


def sanitize(s):
    return s.replace("\r", "").replace("\n", "\\n").replace("\t", "\\t")


def short_label(prefix, i, readable):
    s = f"{prefix}{i}: {sanitize(readable)[:15]}"
    return s[:17] + "…" if len(s) > 18 else s


# ─────────────────────────── 场景 1：普通 bundle ───────────────────────────

def build_sample(report_path, force=False):
    rep, model_name, base_sid, adapter = resolve_paths(report_path, MODELS_DIR)
    out = DELIVER / base_sid / "bundle_payload.json"
    if out.exists() and force:
        print(f"[overwrite] {base_sid} 将被覆盖")
    if out.exists() and not force:
        print(f"[skip] {base_sid} 已存在（--force 可覆盖）")
        return out
    tb = rep["test_sample_baseline"]
    tokens, prompt_len = tb["full_tokens"], int(tb["prompt_len"])
    n = len(tokens)
    model, tok = get_model(BASE_MODEL, adapter)
    emb, ids = embed_tokens(model, tok, tokens, adapter)

    if n >= 6:
        import umap
        proj = umap.UMAP(n_components=2, n_neighbors=min(15, n - 1),
                         min_dist=0.1, random_state=42).fit_transform(emb)
    else:
        from sklearn.decomposition import PCA
        proj = PCA(n_components=2, random_state=0).fit_transform(emb)

    disp = lambda t: t.replace("Ċ", "\n").replace("Ġ", " ").replace("ĉ", "  ")
    labels = [0 if i < prompt_len else 1 for i in range(n)]
    text_list = [f"{'P' if i < prompt_len else 'O'}{i}: {disp(t)[:15]}" for i, t in enumerate(tokens)]
    token_list = [disp(t) for t in tokens]
    payload = {
        "sample_id": base_sid, "vis_method": "TimeVis", "vis_id": "1", "overwrite": True,
        "bundle": {
            "model": model_name, "checkpoint_path": str(Path(adapter).resolve()),
            "embedding_type": "contextual", "embedding_note": "contextual_hidden_state_layer_-1",
            "embedding_dtype": "bfloat16", "classes": ["prompt", "output"],
            "sample_index": int(rep["experiment_meta"]["test_sample_index"]),
            "prompt_len": prompt_len, "labels": labels,
            "text_list": text_list, "text_data": text_list, "token_list": token_list,
            "raw_tokens": tokens, "reconstructed_text": "".join(token_list),
            "token_ids": ids, "index": {"train": list(range(n)), "test": []},
            "embeddings": emb.tolist(), "projection": np.asarray(proj, float).tolist(),
        },
    }
    b = payload["bundle"]
    assert all(len(b[k]) == n for k in
               ["labels", "text_list", "token_list", "raw_tokens", "token_ids",
                "embeddings", "projection"]), "数组长度不一致"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[ok] {base_sid}  n={n}  {out.stat().st_size/1e6:.1f}MB")
    return out


# ─────────────────────────── 场景 2：probe bundle ───────────────────────────

def collect_pairs(rep, test_target, train_id, test_source=None):
    pairs = []
    for ptr in rep["per_token_results"]:
        if int(ptr["target_token_index"]) != int(test_target):
            continue
        for p in ptr.get("correlation_pairs", []):
            if test_source is not None and \
               int(p["test_correlation"]["source_token_index"]) != int(test_source):
                continue
            if str(p["train_sample_id"]) == str(train_id):
                pairs.append({
                    "id": p.get("id") or f"p{len(pairs)}",
                    "cos_sim": p.get("cos_sim"),
                    "trainSourceIndex": p["train_correlation"]["source_token_index"],
                    "trainTargetIndex": p["train_correlation"]["target_token_index"],
                    "testSourceIndex": p["test_correlation"]["source_token_index"],
                    "testTargetIndex": p["test_correlation"]["target_token_index"],
                })
    return pairs


def build_probe(report_path, test_target, train_id, force=False,
                test_source=None, focus_pair_ids=None):
    rep, model_name, base_sid, adapter = resolve_paths(report_path, MODELS_DIR)
    spart = f"_s{test_source}" if test_source is not None else ""
    sid = f"{base_sid}_t{test_target}{spart}_train{train_id}_probe"
    out = DELIVER_PROBE / sid / "bundle_payload.json"
    if out.exists() and force:
        print(f"[overwrite] {sid} 将被覆盖")
    if out.exists() and not force:
        print(f"[skip] {sid} 已存在")
        return out
    pairs = collect_pairs(rep, test_target, train_id, test_source)
    if not pairs:
        raise ValueError(f"t{test_target}{spart}/train{train_id} 没有 pair")
    # focus 集合：默认全部 pair；指定 focus_pair_ids 时只高亮这些（跟前端"已选"一致）
    all_ids = [p["id"] for p in pairs]
    if focus_pair_ids:
        bad = [i for i in focus_pair_ids if i not in all_ids]
        if bad:
            raise ValueError(f"focus pair id 不存在于该组: {bad}")
        focus_set = set(focus_pair_ids)
    else:
        focus_set = set(all_ids)
    fpairs = [p for p in pairs if p["id"] in focus_set]

    test_tokens = rep["test_sample_baseline"]["full_tokens"]
    train_tokens = rep["train_sample_details"][str(train_id)]["full_tokens"]
    model, tok = get_model(BASE_MODEL, adapter)
    train_emb, train_ids = embed_tokens(model, tok, train_tokens, adapter)
    test_emb, test_ids = embed_tokens(model, tok, test_tokens, adapter)

    # 角色(高亮)只看 focus pair；pair_ids/crossPairCosine 仍覆盖全部 pair
    tr_src = {p["trainSourceIndex"] for p in fpairs}
    tr_tgt = {p["trainTargetIndex"] for p in fpairs}
    te_src = {p["testSourceIndex"] for p in fpairs}
    te_tgt = {p["testTargetIndex"] for p in fpairs}
    tr_pid, te_pid = defaultdict(list), defaultdict(list)
    for p in pairs:
        tr_pid[p["trainSourceIndex"]].append(p["id"]); tr_pid[p["trainTargetIndex"]].append(p["id"])
        te_pid[p["testSourceIndex"]].append(p["id"]); te_pid[p["testTargetIndex"]].append(p["id"])

    labels, text_list, text_data, token_list, rows, recs = [], [], [], [], [], []
    pi = 0
    for side, toks, ids_, emb, src, tgt, pid, base in [
            ("train", train_tokens, train_ids, train_emb, tr_src, tr_tgt, tr_pid, 0),
            ("test", test_tokens, test_ids, test_emb, te_src, te_tgt, te_pid, 3)]:
        for i in range(len(toks)):
            lab = base + (2 if i in tgt else (1 if i in src else 0))
            role = PROBE_CLASSES[lab].split("_")[1]
            d = short_label(PREFIX[lab], i, toks[i])
            labels.append(lab); text_list.append(d)
            text_data.append(f"{side} {role} #{i}: {sanitize(toks[i])}")
            token_list.append(toks[i]); rows.append(emb[i])
            recs.append({"point_index": pi, "side": side, "role": role, "token_index": i,
                         "token_id": ids_[i], "token": toks[i], "token_display": d,
                         "is_focus": role != "context", "pair_ids": pid.get(i, [])})
            pi += 1
        if side == "train":
            train_count = pi
    total = pi

    from sklearn.decomposition import PCA
    emb_all = np.vstack(rows).astype(np.float32)
    proj = PCA(n_components=2, random_state=0).fit_transform(emb_all).astype(np.float32)

    focus = sorted(tr_src | tr_tgt)
    payload = {
        "sample_id": sid, "vis_method": "TimeVis", "vis_id": "1", "overwrite": True,
        "selected_indices": [r["point_index"] for r in recs if r["role"] != "context"],
        "target_index": next((r["point_index"] for r in recs if r["role"] == "target"), None),
        "comparison_summary": {
            "focusTokens": [{"tokenIndex": t, "token": train_tokens[t],
                             "tokenDisplay": sanitize(train_tokens[t])[:15], "pointIndex": t}
                            for t in focus],
            "pairwiseCosine": [{"leftIndex": a, "leftToken": train_tokens[a],
                                "leftTokenDisplay": sanitize(train_tokens[a])[:15],
                                "rightIndex": b, "rightToken": train_tokens[b],
                                "rightTokenDisplay": sanitize(train_tokens[b])[:15],
                                "cosine": cosine(train_emb[a], train_emb[b])}
                               for a, b in itertools.combinations(focus, 2)],
            "crossPairCosine": [{"pairId": p["id"],
                                 "trainSourceIndex": p["trainSourceIndex"],
                                 "testSourceIndex": p["testSourceIndex"],
                                 "sourceCosine": cosine(train_emb[p["trainSourceIndex"]],
                                                        test_emb[p["testSourceIndex"]]),
                                 "trainTargetIndex": p["trainTargetIndex"],
                                 "testTargetIndex": p["testTargetIndex"],
                                 "targetCosine": cosine(train_emb[p["trainTargetIndex"]],
                                                        test_emb[p["testTargetIndex"]])}
                                for p in pairs]},
        "bundle": {
            "model": model_name, "checkpoint_path": str(Path(adapter).resolve()),
            "embedding_type": "contextual", "embedding_note": "train_probe_layer_-1",
            "embedding_dtype": "bfloat16", "classes": PROBE_CLASSES,
            "sample_index": int(rep["experiment_meta"]["test_sample_index"]),
            "prompt_len": train_count, "labels": labels, "text_list": text_list,
            "text_data": text_data, "token_list": token_list,
            "index": {"train": list(range(train_count)), "test": list(range(train_count, total))},
            "embeddings": emb_all.tolist(), "projection": proj.tolist(),
            "probe_metadata": {
                "kind": "train_correlation_probe", "base_sample_id": base_sid,
                "train_sample_id": int(train_id), "test_target_index": int(test_target),
                "test_source_index": (int(test_source) if test_source is not None else None),
                "focus_pair_ids": sorted(focus_set),
                "context_radius": 1, "include_full_train": True, "include_full_test": True,
                "pair_signature": pairs, "focus_train_indices": focus, "point_records": recs},
        },
    }
    b = payload["bundle"]
    lens = {k: len(b[k]) for k in ["labels", "text_list", "text_data", "token_list",
                                   "embeddings", "projection"]}
    lens["point_records"] = len(b["probe_metadata"]["point_records"])
    assert all(v == total for v in lens.values()), f"长度不一致 {lens}"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[ok] {sid}  {total}点(train {train_count}+test {total-train_count})  "
          f"pairs={len(pairs)}  {out.stat().st_size/1e6:.1f}MB")
    return out


def list_edges(report_path, top=None, target=None):
    """按 (test_target, test_source) 边分组，每条边给出 best_cos 排序的 train（同前端）。"""
    rep = json.load(open(report_path, encoding="utf-8"))
    tsd = rep.get("train_sample_details", {})
    out = []
    for ptr in rep["per_token_results"]:
        ti = int(ptr["target_token_index"])
        if target is not None and ti != int(target):
            continue
        edges = defaultdict(lambda: defaultdict(list))
        for p in ptr.get("correlation_pairs", []):
            si = int(p["test_correlation"]["source_token_index"])
            edges[(si, p["test_correlation"]["source_token"])][str(p["train_sample_id"])].append(p)
        for (si, stok), bytrain in sorted(edges.items()):
            ranked = sorted(bytrain.items(),
                            key=lambda kv: -max(x.get("cos_sim", 0) for x in kv[1]))[:10]
            if top:
                ranked = ranked[:top]
            for tid, plist in ranked:
                out.append({
                    "target_index": ti, "target_token": ptr.get("target_token", ""),
                    "source_index": si, "source_token": stok,
                    "train_id": tid, "n_pairs": len(plist),
                    "best_cos": max(x.get("cos_sim", 0) for x in plist),
                    "coarse": tsd.get(tid, {}).get("coarse_cos_sim"),
                })
    return out


def list_combos(report_path, top=None):
    """列出 (test_target, train_id) 组合，按该组合的最高 cos_sim 排序。"""
    rep = json.load(open(report_path, encoding="utf-8"))
    result = []
    for ptr in rep["per_token_results"]:
        ti = int(ptr["target_token_index"])
        best = defaultdict(lambda: -9)
        for p in ptr.get("correlation_pairs", []):
            tid = str(p["train_sample_id"])
            best[tid] = max(best[tid], p.get("cos_sim", 0))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        if top:
            ranked = ranked[:top]
        for tid, cs in ranked:
            result.append((ti, ptr.get("target_token", ""), tid, cs))
    return result


# ─────────────────────────── 场景 3：status / push ───────────────────────────

def cmd_status():
    inbox = sorted(INBOX.glob("*.json")) if INBOX.exists() else []
    samples = sorted(SAMPLES.glob("*.json"))
    print(f"inbox({INBOX}): {len(inbox)} 份")
    new = [f for f in inbox if not (SAMPLES / f.name).exists()]
    if new:
        print("  未收录:", *[f"    {f.name}" for f in new], sep="\n")
    print(f"samples: {len(samples)} 份报告")
    done = {d.name for d in DELIVER.glob("*/") if (d / "bundle_payload.json").exists()}
    print(f"普通 bundle 已生成: {len(done)}")
    missing = []
    for f in samples:
        sid = f.name.replace("correlation_matching_results_", "").replace("_all_tokens.json", "")
        if sid not in done:
            missing.append(sid)
    if missing:
        print("  缺:", *[f"    {m}" for m in missing], sep="\n")
    probes = {d.name for d in DELIVER_PROBE.glob("*/") if (d / "bundle_payload.json").exists()}
    print(f"probe bundle 已生成: {len(probes)}")
    for p in sorted(probes):
        print(f"    {p}")
    cached = len(list(CACHE_ROOT.glob("*.npy"))) if CACHE_ROOT.exists() else 0
    print(f"embedding 缓存: {cached} 条")


def _dir_size(d):
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def cmd_push(only=None, kind="all", since=None, dry=False, no_readme=False):
    """打印传输命令。可按名称/类型/时间精确挑选要传的目录。"""
    import time
    items = []   # (dir_path, kind)
    if kind in ("all", "sample"):
        items += [(d, "sample") for d in sorted(DELIVER.glob("*/"))
                  if (d / "bundle_payload.json").exists()]
    if kind in ("all", "probe"):
        items += [(d, "probe") for d in sorted(DELIVER_PROBE.glob("*/"))
                  if (d / "bundle_payload.json").exists()]

    if only:
        pats = [o.strip() for o in only.split(",") if o.strip()]
        items = [(d, k) for d, k in items if any(pat in d.name for pat in pats)]
    if since:
        cutoff = time.time() - float(since) * 3600
        items = [(d, k) for d, k in items
                 if (d / "bundle_payload.json").stat().st_mtime >= cutoff]

    if not items:
        print("没有匹配的目录。用 ttav.py status 看有哪些，或放宽 --only/--since 条件。")
        return

    total = sum(_dir_size(d) for d, _ in items)
    print(f"将传输 {len(items)} 个目录，合计 {total/1e6:.1f} MB：\n")
    for d, k in items:
        sz = _dir_size(d) / 1e6
        print(f"  [{k:6}] {d.name}  ({sz:.1f} MB)")
    print()

    if dry:
        print("(--dry 模式，只列出不生成命令)")
        return

    print("=" * 72)
    print("目标服务器是密码认证，以下命令需你手动执行：")
    print("=" * 72 + "\n")

    # 全量传某一类时用整目录 rsync（更高效，且能增量跳过已传的）
    whole_sample = (kind in ("all", "sample") and not only and not since)
    whole_probe = (kind in ("all", "probe") and not only and not since)

    if whole_sample and any(k == "sample" for _, k in items):
        print(f"# 普通 bundle（{sum(1 for _, k in items if k == 'sample')} 个，整目录同步）")
        print(f"rsync -avz --progress --exclude='README*' --exclude='*.tar.gz' \\\n"
              f"  {DELIVER}/ {REMOTE}:{REMOTE_BUNDLES}\n")
    if whole_probe and any(k == "probe" for _, k in items):
        print(f"# probe bundle（{sum(1 for _, k in items if k == 'probe')} 个，整目录同步）")
        print(f"rsync -avz --progress \\\n  {DELIVER_PROBE}/ {REMOTE}:{REMOTE_BUNDLES}\n")

    # 精确挑选时逐个列出（--relative 保留目录结构）
    if only or since:
        for root, k in [(DELIVER, "sample"), (DELIVER_PROBE, "probe")]:
            sel = [d for d, kk in items if kk == k]
            if not sel:
                continue
            names = " ".join(f"'{d.name}'" for d in sel)
            print(f"# {k} bundle（{len(sel)} 个，精确指定）")
            print(f"cd {root} && rsync -avz --progress --relative \\\n"
                  f"  {names} \\\n  {REMOTE}:{REMOTE_BUNDLES}\n")

    if not no_readme and (DELIVER / "README_FOR_VISUALIZER_SERVER.md").exists():
        print("# 说明文档（给对方 AI 看）")
        print(f"scp {DELIVER}/README_FOR_VISUALIZER_SERVER.md {REMOTE}:{REMOTE_PROGRESS}\n")


def main():
    ap = argparse.ArgumentParser(description="TTAV bundle 流水线")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="生成普通 bundle")
    s.add_argument("--report"); s.add_argument("--all", action="store_true")
    s.add_argument("--force", action="store_true")

    p = sub.add_parser("probe", help="生成 probe bundle")
    p.add_argument("--report", required=True)
    p.add_argument("--test-target", type=int); p.add_argument("--train")
    p.add_argument("--test-source", type=int, help="test source token index（对齐前端点选的 Top Correlation）")
    p.add_argument("--focus-pairs", help="只高亮这些 pair id，逗号分隔；不传则全部高亮")
    p.add_argument("--by-source-top", type=int,
                   help="每个 (target,source) 边取 best_cos top-N 的 train")
    p.add_argument("--top", type=int, help="每个 test 组取 cos_sim top-N")
    p.add_argument("--list", action="store_true", help="只列组合不计算")
    p.add_argument("--force", action="store_true")

    sub.add_parser("status", help="查看状态")
    pu = sub.add_parser("push", help="打印传输命令")
    pu.add_argument("--only", help="只传名字含这些子串的目录，逗号分隔，如 't102,t99'")
    pu.add_argument("--kind", choices=["all", "sample", "probe"], default="all",
                    help="只传某一类（默认 all）")
    pu.add_argument("--since", help="只传最近 N 小时内生成的，如 --since 2")
    pu.add_argument("--dry", action="store_true", help="只列出将传什么，不生成命令")
    pu.add_argument("--no-readme", action="store_true", help="不带 README")
    a = ap.parse_args()

    if a.cmd == "status":
        cmd_status()
    elif a.cmd == "push":
        cmd_push(a.only, a.kind, a.since, a.dry, a.no_readme)
    elif a.cmd == "sample":
        if a.all:
            # 先把 inbox 里的新报告收录进 samples
            SAMPLES.mkdir(parents=True, exist_ok=True)
            for f in sorted(INBOX.glob("*.json")):
                tgt = SAMPLES / f.name
                if not tgt.exists():
                    tgt.write_bytes(f.read_bytes()); print(f"[收录] {f.name}")
            seen = {}
            for f in sorted(SAMPLES.glob("*.json")):
                try:
                    _, _, sid, _ = resolve_paths(f, MODELS_DIR)
                except Exception as e:
                    print(f"[warn] 跳过无法解析的 {f.name}: {e}"); continue
                if sid in seen:
                    print(f"[warn] {f.name} 与 {seen[sid]} 推导出相同 sample_id={sid}，跳过重复")
                    continue
                seen[sid] = f.name
                build_sample(f, a.force)
        else:
            build_sample(Path(a.report), a.force)
    elif a.cmd == "probe":
        rp = Path(a.report)
        if a.by_source_top:
            edges = list_edges(rp, a.by_source_top, a.test_target)
            print(f"将生成 {len(edges)} 个 probe（按 (target,source) 边各取 best_cos top-{a.by_source_top}）")
            for e in edges:
                build_probe(rp, e["target_index"], e["train_id"], a.force,
                            test_source=e["source_index"])
            return
        if a.list and a.test_source is None and a.test_target is not None:
            edges = list_edges(rp, None, a.test_target)
            print(f"{'tgt':>5} {'token':14} {'src':>5} {'src_token':14} {'train':>8} "
                  f"{'pairs':>6} {'best_cos':>9} {'coarse':>8}")
            for e in edges:
                print(f"{e['target_index']:>5} {repr(e['target_token'])[:14]:14} "
                      f"{e['source_index']:>5} {repr(e['source_token'])[:14]:14} "
                      f"{e['train_id']:>8} {e['n_pairs']:>6} {e['best_cos']:>9.4f} "
                      f"{(e['coarse'] or 0):>8.4f}")
            print(f"\n共 {len(edges)} 个 (target,source,train) 组合（每边前10）")
            return
        if a.list or a.top:
            combos = list_combos(rp, a.top)
            if a.list:
                print(f"{'test_idx':>8} {'token':16} {'train_id':>9} {'best_cos':>9}")
                for ti, tok, tid, cs in combos:
                    print(f"{ti:>8} {repr(tok)[:16]:16} {tid:>9} {cs:>9.4f}")
                print(f"\n共 {len(combos)} 个组合")
                return
            for ti, _, tid, _ in combos:
                build_probe(rp, ti, tid, a.force)
        else:
            if a.test_target is None or a.train is None:
                ap.error("需要 --test-target 和 --train，或用 --top / --by-source-top / --list")
            fp = [x.strip() for x in a.focus_pairs.split(",")] if a.focus_pairs else None
            build_probe(rp, a.test_target, a.train, a.force,
                        test_source=a.test_source, focus_pair_ids=fp)


if __name__ == "__main__":
    main()
