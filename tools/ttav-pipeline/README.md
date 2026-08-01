# TTAV Pipeline · 从这里开始

把归因报告变成 TTAV 前端能读的 embedding 可视化数据。

---

## 1. 拿代码

```bash
git clone https://github.com/Takagi-v/Empirical-Influence-Function.git
cd Empirical-Influence-Function
git checkout feat/ttav-pipeline
cd tools/ttav-pipeline
```

> 主线分支是 `feat/visualizer-embedding`（前端 + EIF 后端），本目录的生成端代码在 `feat/ttav-pipeline`。

---

## 2. 三份文档，按顺序读

| 文档 | 讲什么 | 什么时候读 |
|---|---|---|
| **[docs/01-背景与任务.md](docs/01-背景与任务.md)** | 研究目标、两个仓库分工、数据流、两个任务分别在干什么、三种容易混淆的相似度、前端怎么读图 | **第一天通读**，建立整体认知 |
| **[docs/02-操作手册.md](docs/02-操作手册.md)** | 环境准备、命令速查、完整实例、性能实测、故障排查、环境踩坑史 | 干活时查 |
| **[docs/03-数据格式规格.md](docs/03-数据格式规格.md)** | `bundle_payload.json` 每个字段的定义与含义 | 需要核对输出格式、或对接下游时查 |

第 3 份同时是**给下游 visualizer 服务器的交接说明**——那边的人/AI 拿到数据后读它就知道怎么用。

---

## 3. 五分钟跑通

```bash
# 环境（每次开新终端都要，用现成环境，不要自己装 —— 原因见 02 文档）
EIFPY=/mnt/nvme1n1/wenhao/Empirical-Influence-Function/.micromamba/envs/eif-bench/bin/python
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# ① 看现状（纯只读，安全）
$EIFPY ttav.py status

# ② 挑一份报告，看有哪些 probe 可做（不加载模型，秒出）
R=/mnt/nvme0n1/shinan/eif_7b/samples/correlation_matching_results_ce_saliency_codesearchnet_go_test_bef1c88b706c1bfe_all_tokens_salr5-8.json
$EIFPY ttav.py probe --report "$R" --test-target 136 --list

# ③ 真跑一个（约 12 秒）
$EIFPY ttav.py probe --report "$R" --test-target 136 --test-source 60 --train 781

# ④ 拿传输命令（只打印，不执行 —— 目标服务器密码认证，需人工跑）
$EIFPY ttav.py push --since 1
```

跑通说明环境没问题，可以干活了。

---

## 4. 这个工具做什么（一句话版）

```
┌──────────────────────────────┐        ┌─────────────────────────┐
│ shinan@ubuntu（生成端，本机）  │ rsync  │ 1.94.115.154（可视化端） │
│ 8×RTX 5880，跑 7B 模型         │ ─────► │ 内存小，跑不动 7B         │
│ 报告 json → embedding → bundle │        │ 只读预生成 json，前端画图 │
└──────────────────────────────┘        └─────────────────────────┘
```

**两个任务**：
1. **普通 bundle** — 给一个样本的所有 token 算 embedding + UMAP 降维，看 token 在表示空间怎么分布
2. **probe bundle** — 把训练样本和测试样本的 token 放进**同一个 PCA 空间**，验证归因声称的"这两条边相似"是否真的成立

详见 [01-背景与任务](docs/01-背景与任务.md)。

---

## 5. 代码

| 文件 | 作用 |
|---|---|
| `ttav.py` | 统一入口：`sample`（普通 bundle）/ `probe`（probe bundle）/ `status` / `push` |
| `embed_cache.py` | 模型单例 + embedding 磁盘缓存 + token 反向编码严格校验 |

**路径可配置**：默认值是生成机 `shinan@ubuntu` 上的位置，换机器时用环境变量覆盖，无需改代码：

```bash
export TTAV_ROOT=/your/workspace          # 模型、样本、缓存的根目录
export TTAV_INBOX=/your/inbox             # 新报告投递处
export TTAV_DELIVER=/your/out             # 普通 bundle 交付目录
export TTAV_DELIVER_PROBE=/your/out_probe # probe 交付目录
export TTAV_REMOTE=user@host              # 目标服务器
```

完整变量列表见 `ttav.py` 顶部。

---

## 6. 数据在哪（生成机上）

```
/mnt/nvme0n1/shinan/eif_7b/
  model/            27G  Qwen2.5-Coder-7B 底座 + ce_only/ce_saliency 两个 LoRA
  samples/               归因报告库
  cache/embeddings/      embedding 缓存（自动管理，勿手删）
  _deprecated/           早期脚本，已被 ttav.py 取代，保留备查

/home/shinan/
  eif_corre/                新报告投递处
  eif_bundles_out/          普通 bundle 交付
  eif_bundles_probe_v2/     probe bundle 交付
```
