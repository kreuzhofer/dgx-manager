# DeepSeek-V4.1-Flash-1214 on one Spark or two Sparks (TP2)

**Research date:** 2026-12-21 · **Asked as:** *"Can `deepseek-ai/DeepSeek-V4.1-Flash-1214` (rev
`8108c1f4`) be served on one GB10 or two GB10 at TP2? Which community recipes exist, which
quantizations fit and which are best, and which runtime should we use? We want to test on one node
or TP2 before we commit all four Sparks, and we may have to write our own recipe."*

**Method.** Builds on [`deepseek-v41-flash-serving-requirements.md`](deepseek-v41-flash-serving-requirements.md)
(2026-09-14, base V4.1-Flash), and does not repeat it. Sources: the HF API at the pinned revision
(file lists, LFS SHA-256s, `config.json`, `model.safetensors.index.json`, chat template), the
`?blobs=true` sizes of 30+ derived repos, their model cards, the GitHub API (antirez/ds4,
spark-arena/*, llama.cpp, vLLM, MiaAI-Lab, christopherowen, gpdev-Pilcothink), the Docker Hub
registry API (one image config), and the NVIDIA Developer Forums Discourse JSON API (seven DGX Spark
threads read in full). I ran nothing on a Spark. Every speed and quality figure below was **measured
by someone else** and is attributed and dated. My own arithmetic is marked `[inference]`. Quality
figures from different harnesses **cannot be compared across rows**. Each publisher uses its own
corpus, token mask and reference engine.

---

## BOTTOM LINE

**2026-12-21. The September verdict "TP2 does not fit" is out of date. It was true only of the
native checkpoint held fully resident in memory.** Three things have changed since then. Expert
streaming from NVMe is now a working technique. 2–3 bpw expert quants exist for 1214. And
Engram-on-disk is standard in every Spark-class runtime. **Both one Spark and two Sparks now serve
1214, with published recipes and measured numbers from the last seven days.** Speed and quality
differ a lot between the paths:

- **TP2 is the sweet spot.** Nine independent 2-Spark recipes exist. The best measured at TP2
  are **~42–56 tok/s single-stream on generic decode benchmarks** (Flare TP2 cores, and a vLLM
  0.35 fork serving the **unquantized** weights) and **64–69 tok/s** on Mia's TensorFold stack.
  Prefill is 3–7 K tok/s. These are quants of about 2.35–3.07 bpw, or native weights with
  streamed experts. GPQA-Diamond on the two GB10 Flare TP2 cores is 90.9 % and 91.4 %. For
  comparison, the native TP3 Flare core scores tool-eval-bench 94–96, and the 2.8–3.07 bpw quants
  score 92–97.
- **One Spark works, but costs speed or quality.** Either way you pay. Option one is a 1.55 bpw
  EXL3 quant (Mia's TensorFold recipe, 34 tok/s). Its KL to the source is 5× that of the 2.9 bpw
  version, and it needs a headless node, the `spark-attic` daemon and the `kho=off` kernel
  parameter. Option two is the native weights with experts streamed from SSD (vLLM fork, **~17
  tok/s**).

**1214 is a pure weight refresh of V4.1-Flash.** The config, the tensor names and the byte total
are identical. But every shard changed, the Engram tables included. So **every quant and Engram
shard built from base V4.1 or 1017 is the wrong model for 1214.** **Recommended first test: TP2 on
two Sparks with a published GB10 TP2 Flare core (TrellisMX 2.35 bpw QAD) through the sparkrun-flare
plugin, plus a lossless native-weights vLLM TP2 run on the same two nodes as the quality control
arm** (§7).

| Claim / question | Verdict |
|---|---|
| **1214 has the same architecture as base V4.1-Flash** | **Yes.** `config.json` and `inference/config.json` are byte-identical. The index has the same 96,085 tensor names and the same `total_size` 510,286,023,000 B (475.24 GiB). (§1) |
| **1214 has the same weights** | **No.** All 48 shard SHA-256s differ, **including the Engram shards 47/48**. 256 vision tensors moved to other shards. (§1) |
| **Base or 1017 quants are usable for 1214** | **No.** They come from a different checkpoint. The same applies to "reuse the old shards 47/48 for disk Engram" (warpgrid warns about this explicitly). (§1) |
| **Fits on 1× Spark** | **Yes, two ways.** EXL3 1.55 bpw (108.5 GiB) on TensorFold, or native weights with NVMe expert streaming on a vLLM fork. A third, VQ ~106 GiB on ds4-dfm-rs, is lower quality (§2, §3) |
| **Fits at TP2** | **Yes.** Nine recipes: Flare ×3, TensorFold ×2, vLLM-native ×2, ds4, warpgrid. (§3) |
| **Fastest measured, 1 node** | ~38–43 tok/s (VQ, ds4-dfm-rs) or 34 tok/s (EXL3 1.55, TensorFold, 1M ctx). (§3.1) |
| **Fastest measured, TP2** | 64–69 tok/s C1 on TensorFold (with lossy `EXPERT_TOPP=0.85`). On Flare TP2: 48–56 tok/s C1 and up to **7.4 K tok/s prefill**. (§3.2) |
| **Best quality that fits, 1 node** | Native weights, which are lossless but run at ~17 tok/s. Among quants, EXL3 1.55 bpw (KL 0.050, top-1 93.4 %, Mia's harness). (§5) |
| **Best quality that fits, TP2** | Native weights (vLLM fork, ~42 tok/s), then EXL3 2.8–3.07 bpw and TrellisMX 2.35–2.65 QAD. (§5) |
| **llama.cpp supports V4.1** | **Yes, on mainline** since [#31086](https://github.com/ggml-org/llama.cpp/pull/31086) (2026-10-25). It has `--ple` for an external Engram table ([#31185](https://github.com/ggml-org/llama.cpp/pull/31185), 2026-11-09). **No GB10 measurement found**, and there is no multi-node TP. (§4) |
| **ds4 / DwarfStar supports 1214** | **Yes, text only on CUDA.** Q2 streams from SSD on 1 Spark at ~9–11 tok/s, and runs resident across 2 Sparks at ~22–24 tok/s. Vision is Metal-only. (§4) |
| **Flare TP1 / TP2 core for GB10** | **TP1: none, and none would fit.** **TP2: three community-signed cores.** The official spark-arena/sparkarena cores are TP3/TP4 only. (§4) |
| **Stock upstream vLLM on GB10** | **Not shown.** [#56461](https://github.com/vllm-project/vllm/issues/56461) is still open. Both GB10 vLLM paths are custom images. (§4) |
| **spark-arena registries have a 1–2 node recipe** | **No.** recipe-registry has only TP3 and TP4 (Flare, SGLang) recipes, eugr-recipes has 3x and 4x vLLM, and community-recipe-registry has nothing. (§3) |

---

## §1 — 1214 vs base V4.1-Flash

| | base `DeepSeek-V4.1-Flash` | `DeepSeek-V4.1-Flash-1214` |
|---|---|---|
| created / modified | 2026-09-10 / 2026-10-16 | 2026-12-12 / **2026-12-14** (`sha 8108c1f4`) |
| `config.json`, `inference/config.json` | — | **identical** (`diff` empty) |
| index `total_size` / tensor count | 510,286,023,000 / 96,085 | **same / same**, with no tensor added or removed |
| shard SHA-256 (LFS) | — | **all differ**, e.g. shard 47 `824db488…` → `d2f2b00b…` |
| tensor → shard map | — | 256 `vision.*` tensors moved. Shard 1 shrank from 970 MB to 148 MB, and the others grew ~25.7 MB each |
| Engram (`layers.{1,14}.engram.embed`) | shards 47/48 | still in shards 47/48 with the same sizes, **but the weights are new** |
| chat template | — | adds a `thinking=` alias. OpenAI `reasoning_effort` values map as `none`→thinking off, `minimal`/`low`→50, `medium`/`xhigh`→75. Tool arguments must be dicts |

Sources: [HF API, rev 8108c1f4](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/8108c1f477ea07125394e8be834696f6f9b13cfe?blobs=true) and the
[base API](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash?blobs=true). Baekpica's card says the same independently: *"`config.json`, the tokenizer and DeepSeek's reference `inference/` code … are byte-identical. All 48 weight shards changed, the two Engram tables included."*
([card](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF)).

**What changed, according to the [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).**
1214 follows base → 1017 (2026-10-17) → 1214. It is post-training only, with *"parallel tool calling
to substantially reduce tool-call round trips"*. DeepSeek reports these scores against 1017:
Terminal-Bench 4.1 39.2 → **61.1**, OSWorld V2.1 74.9 → 83.3, THU-ResearchMath 42.7 → 65.7. Recommended
sampling is `temperature 1.0`, `top_p 1.0`, `max_tokens ≥ 256K`. There is no new tech report. The
`DeepSeek_V41_Tech_Report.pdf` and `evaluation/` directory exist only in the base repo.

**Consequence.** The quant table in the September doc (§4.2) lists only base-V4.1 artifacts. **None
of them applies to 1214.** The memory arithmetic in that doc's §3 still holds byte for byte, because
the sizes are identical.

---

## §2 — Quantized 1214 variants and what fits

Sizes are measured from HF `?blobs=true` on 2026-12-21. "Main" means everything except Engram.
The two 1214 Engram tables are 188.83 GiB as native FP8 (MXFP8). **Every artifact below keeps
Engram on disk or reads it from the base shards. None makes Engram resident.**

**Budget `[inference]`.** One Spark shows **121.7 GiB** to Linux. Mia, aliasocracy and Tech2Wild
measured 121.6–121.7 GiB independently. The largest weight load anyone has run on one Spark is
**107.6 GiB** (Mia), and that needed `spark-attic` and a headless node, leaving 3.8 GiB free at worst.
So **~105 GiB of resident weights is the practical ceiling per node** and ~210 GiB at TP2. Anything
larger must stream experts from NVMe.

### 2.1 Candidates that plausibly fit 1 or 2 Sparks

| repo (all base `…-1214`) | format · runtime | main weights | Engram | 1 Spark | TP2 |
|---|---|---:|---|---|---|
| [`Mia-AiLab/…-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | EXL3 `mul1` **1.55 bpw**, DSpark 1.50 bpw, BF16 vision · TensorFold | **108.5 GiB** | base shards 47/48 on NVMe (`O_DIRECT`) | **yes**, measured. Zero margin | — |
| [`Baekpica/…-VQ-GGUF`](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF) | 8-dim VQ experts, q4_K skeleton · ds4-dfm-rs (Rust) | ~106 GiB (40×2.6 GiB parts) | 189.1 GiB FP8 on disk | **yes**, measured (forum, §3.1) | — |
| [`jayleaton/…-EXL3-2.25bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) | EXL3 2.25 bpw · TensorFold | 154.6 GiB | external | no | yes, 77 GiB/rank `[inference]` |
| [`micachi/…-EXL3-2.8bpw`](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | EXL3 2.8 bpw · TensorFold | 189.8 GiB | external | no | **yes**, measured (§3.2) |
| [`Mia-AiLab/…-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | EXL3 2.92 bpw · TensorFold / ExLlamaV3 | 198.3 GiB | base shards 47/48 | no | **yes**, measured |
| [`cglab-org/…-EXL3-3.07bpw`](https://huggingface.co/cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw) | integer EXL3 3.07 bpw · warpgrid / ExLlamaV3 | 207.7 GiB | base shards 47/48 | no | **yes**, measured |
| [`superbolt-labs/…-EXL3`](https://huggingface.co/superbolt-labs/DeepSeek-V4.1-Flash-1214-EXL3) | EXL3-SC 3.05 bpw | 205.5 GiB | 188.8 GiB file | no | yes, as a Flare core ↓ |
| [`allenc87/…-TrellisMX-2.35bpw-FLARE-GB10`](https://huggingface.co/allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10) | **signed Flare core, GB10 TP2**, TrellisMX 2.35 bpw + QAD | **90.93 GiB/rank** fixed GPU | 8 native shards, disk | — | **yes**, measured |
| [`aliasocracy/…-EXL3-v3-2.9bpw-Flare-GB10-TP2`](https://huggingface.co/aliasocracy/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Flare-GB10-TP2) | **signed Flare core, GB10 TP2** (Mia 2.92 weights) | **103.9 GiB/rank** | bundled FP8, disk | — | **yes**, measured. ~4–7 GiB free |
| [`superbolt-labs/…-EXL3-Flare-2xGB10`](https://huggingface.co/superbolt-labs/DeepSeek-V4.1-Flash-1214-EXL3-Flare-2xGB10) | **signed Flare core, GB10 TP2**, EXL3 3.05 | 106.8 GiB/rank | bundled FP8, NVMe | — | **yes**, measured |
| [`unsloth/…-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) `UD-IQ1_S` / `IQ1_M` | GGUF · llama.cpp / Unsloth | **114.0 / 130.2 GiB** | IQ4_NL 103.0 GiB (lossy) | only with MoE LRU streaming | yes `[inference]`, but llama.cpp has no TP |
| unsloth `UD-IQ2_XXS` / `UD-Q2_K_XL` | GGUF | **153.9 / 185.9 GiB** | Q5_K 125.9 GiB | no | 77 / 93 GiB per node `[inference]` (RPC layer split only) |
| unsloth `UD-IQ3_XXS` | GGUF | 217.5 GiB | Q6_K 150.2 GiB | no | 108.7/node, too tight `[inference]` |
| [`antirez`/ds4 `ds41f-q2`](https://github.com/antirez/ds4/blob/main/docs/MODELS.md#deepseek-v41-flash) (also [`AtomicChat/…-DwarfStar-GGUF`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-DwarfStar-GGUF), [`nazeshinjite/…-ds4-GGUF`](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1214-ds4-GGUF)) | IQ2_XXS gate/up + Q2_K down, imatrix · ds4 | **152 GiB** (341 GiB file) | 189 GiB in-file, read row-wise | SSD streaming only | **yes**: 80.56 GiB/rank + ~8 GiB @32K (antirez) |
| [`ggml-org/…-GGUF`](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF) `Q2_K_S` / `Q2_K` | GGUF, single-file (Engram included) | 277.5 / 311.8 GiB total | in-file | no | ? |
| **native checkpoint** `deepseek-ai/…-1214` | FP8 dense + MXFP4 experts · vLLM forks with `expert_offload` | 475 GiB on disk, experts streamed | disk | **yes**, measured (streamed) | **yes**, measured (streamed) |

### 2.2 Do not reach for these (on 1–2 Sparks)

- **NVFP4** ([LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4), [canada-quant](https://huggingface.co/canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4)) is **399.5 GiB**. [`intel-ai/…-MXFP4-AutoRound`](https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound) is **475.5 GiB**, the size of the native model. Neither shrinks anything. This is the September "quant ≥ native" trap again.
- **Uncensored, abliterated, DERISKED, steered and pruned builds** (many dozen on HF, e.g. WARMIND,
  Obliterated, `-E312`, `-REAP-256E`) are different models. They are out of scope for a faithful test.
- **unsloth `UD-Q8_K_XL`** ships the MXFP8 Engram table, which *"mainline llama.cpp cannot load"*.
  Builds b12233–b12817 *"read it as a different type (F8_E4M3) and give **wrong output without an
  error**"* ([engram/README](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/README.md)).
  This fails silently.

---

## §3 — Community recipes and reports (all ≤ 7 days old)

None of these is in a spark-arena registry. I searched the git trees of `recipe-registry`,
`community-recipe-registry` and `eugr-recipes` on 2026-12-21. Their only 1214 recipes are the
official TP3/TP4 Flare ones. The `dsv41-native-prepare` SGLang mod hard-requires `TP_SIZE=4`, `NNODES=4`.

### 3.1 One Spark

| source (date) | runtime · weights | decode C=1 | prefill | context | notes |
|---|---|---:|---:|---|---|
| [Mia card](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) + [recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) (2026-12-16/17) | TensorFold `dsv41-serve` + 102 patches · EXL3 1.55 bpw | **34.0** (C4 agg 59.8) | 2,145 @8K → 1,750 @256K | **1M**, 4 slots, 5-bit KV | needs headless boot, [`spark-attic`](https://github.com/bertholomus/spark-attic) (+2 GiB display carveout), `kho=off`, nothing else running, ~600 GiB NVMe. Default `EXPERT_TOPP=0.85` prunes experts at runtime, which is lossy |
| [forum 392718](https://forums.developer.nvidia.com/t/deepseek-v4-1-flash-1214-on-a-single-dgx-spark-43tps-deployment-recipe-and-screenshot-tool-use-results/392718) (interactivetech 2026-12-17, gutscho 2026-12-19) | [ds4-dfm-rs](https://github.com/interactivetech/DeepSeek-V4.1-Flash-1214-DGX-Spark) (Rust) · Baekpica VQ ~106 GiB | **38–43** sustained, median 36–37 | 1,690–1,828 | 212 K demonstrated | 5.6 GiB min free. Needs an admission-fix fork commit. VQ quality is the weakest here (§5) |
| [forum 392742 #15](https://forums.developer.nvidia.com/t/let-s-optimize-deepseek-v4-1-flash-1214-for-2x-dgx-spark/392742) (PILCOTHINK 2026-12-21) | vLLM 0.35.0 fork · **native weights**, experts streamed | **16.0–16.9** (llama-benchy), 17–24 (SpeedBench) | 187–517 | 262 K | lossless. Stock 4 KiB kernel. ~464 GiB slot cache on NVMe |
| [spark-ds41f README](https://github.com/christopherowen/spark-ds41f) (Owen, `1209` ref) | vLLM main + 19 patches · native weights | 18.4 (C4 68.7 agg) | 2,740 @131K | 262 K | **needs a 64 KiB-page kernel + "memory saver" kernel module** |
| [ds4 QA](https://github.com/antirez/ds4/blob/main/QA_BEFORE_RELEASES.md) (antirez) and [forum 392270](https://forums.developer.nvidia.com/t/xmas-came-early-deepseek-v4-1-flash-1214/392270) | ds4 · Q2 SSD streaming | ~9.3 (QA), "10/11" (forum user) | ~100 @3.2K, 384 @32K | 32–64 K tested | slowest. Text only |

### 3.2 Two Sparks (TP2, RoCE)

| source (date) | runtime · weights | decode C=1 | aggregate | prefill | KV / ctx | quality reported |
|---|---|---:|---:|---:|---|---|
| [allenc87 Flare core](https://huggingface.co/allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10) (2026-12-17) | Flare ≥0.7.5 · TrellisMX 2.35 bpw, 201 M-token QAD | **48–52**, coding peak 74 | 266–270 @C16 | **6.4–7.4 K** | **10.2 M** tok, 1M ctx | **GPQA-D 91.41 %** (temp 0, n=198), TEB-hardmode 91 |
| [aliasocracy Flare core](https://huggingface.co/aliasocracy/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Flare-GB10-TP2) (2026-12-16/17) | Flare · EXL3 2.92 (Mia) | **52–56** | 218–220 @C16 | 3.9–4.5 K | 1.2–2.1 M tok | **GPQA-D 90.91 %**, WikiText-2 PPL 2.96 |
| [superbolt Flare core](https://huggingface.co/superbolt-labs/DeepSeek-V4.1-Flash-1214-EXL3-Flare-2xGB10) (2026-12-16) | Flare 0.7.5 · EXL3 3.05 | 42 | 126–132 @C8 | 3.6–4.0 K | 3.66 M | own KLD 0.041 (6-domain) |
| [Mia 2× recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (pushed 2026-12-20) | TensorFold · EXL3 2.92 | **64.5–66.2** prose, 86–93 code | 117.9–129.6 @C4 | 2.4–3.0 K | 1.5 M pool, 1M ctx | `EXPERT_TOPP=0.85` is lossy (author: *"not unpruned bit-exact"*) |
| [forum 392531](https://forums.developer.nvidia.com/t/deepseek-v4-1-1214-for-2-dgx-sparks-miaai-stack-micachi-2-8-bpw-quant/392531) (0rand 2026-12-16) | TensorFold fork · micachi EXL3 2.8 | **69.3** | 102.8 @C4 | 1.87 K | 2.1–4 M | TEB-hardmode 94–97 (temp 0.4). Coding bench 98.5 |
| [forum 392547](https://forums.developer.nvidia.com/t/deepseek-v4-1-flash-1214-exl3-3-07-bpw-on-2x-dgx-spark-with-warpgrid/392547) (CG/lab 2026-12-16/17, vendor) | warpgrid (C++) · EXL3 3.07 | (image only) | — | 4.1 K (v0.9.0) | 8×300 K | KL 0.031, top-1 95.9 %, TEB 92–94 |
| [forum 392742](https://forums.developer.nvidia.com/t/let-s-optimize-deepseek-v4-1-flash-1214-for-2x-dgx-spark/392742) (PILCOTHINK 2026-12-21) | **vLLM 0.35.0 fork · native weights, unquantized** | **41–43** (llama-benchy), 45–60 (SpeedBench) | — | 1.0–3.3 K | 2 GiB KV, 256 K | **lossless**, TEB-hardmode 94 |
| [spark-ds41f](https://github.com/christopherowen/spark-ds41f) (Owen, `1209` ref) | vLLM main + patches · native | 41.1 (C8 135.1) | — | 4.9 K @131K | 1M | 64 KiB kernel required |
| [ds4 DGX_SPARK.md](https://github.com/antirez/ds4/blob/main/docs/DGX_SPARK.md) (antirez, 1214) | ds4 · Q2 resident TP | 21.8–24 | ~28 @8 sessions | 411 @32K | 32–64 K | DSpark was *slower* on the 1214 test (22 vs 24) |

For scale: the native-weight Flare **TP3** core scored TEB-hardmode 94–96 (jetspark,
[392531 #45](https://forums.developer.nvidia.com/t/deepseek-v4-1-1214-for-2-dgx-sparks-miaai-stack-micachi-2-8-bpw-quant/392531)),
and the official 4-node Flare core measures 115.9 tok/s C1 coding and 16 K prefill
([LIL card](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE)).
**TP2 therefore costs about half the single-stream speed and 2–4× less prefill than the 4-node
target.**

---

## §4 — Runtimes for 1–2 GB10

| runtime | V4.1/1214 support | sm_121 | TP1 | TP2 | what our recipe would need |
|---|---|---|---|---|---|
| **Flare / Hyperflare** (`sparkrun-flare`) | yes, cores pinned to 1214 `8108c1f4` | yes, `gb10` revisions | **no core, and none fits**: native MXFP4 core is ~290 GiB, and even the TrellisMX 2.35 source is ~159 GiB | **3 community cores** (§3.2). Not from spark-arena | `runtime: flare`, `model:` core repo + `model_revision:` full SHA, `tensor_parallel/min_nodes/max_nodes: 2` ([plugin README](https://github.com/spark-arena/sparkrun-flare)). sparkrun ≥0.4.4 + plugin (we pin `sparkrun>=0.3.3`). Flare ≥0.7.5. Publisher-trust prompt on first use |
| **vLLM** | in-tree since 2026-09-11; v0.35.0 released 2026-12-08 | **stock: unproven.** [#56461](https://github.com/vllm-project/vllm/issues/56461) still open | fork only | fork only | Custom image [`pilcothink/vllm_spark:0.35.0-ds41-1214-v2`](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/tree/main/0.35/DeepSeek-V4.1-Flash-1214) (arm64, 8.9 GiB). Its **`ENTRYPOINT ["vllm","serve"]`** needs our one-layer overlay for dgxrun. Uses non-upstream `--engram-config '{"table_memory":"disk"}'` and `--additional-config {"expert_offload":…}`, TileLang backends, and sysctl swappiness 150 + zRAM, which our node-prep disables |
| **TensorFold** (Zig/CUDA, [ashhart/TensorFold](https://github.com/ashhart/TensorFold)) | yes (`dsv41-serve`) | yes, with 102–118 Mia patches | **yes** (1.55 bpw) | **yes** (2.8–2.92 bpw) | Mia's `start.sh`, not sparkrun. Needs its own Docker build, Engram packing (+189 GiB on TP1 / +94 GiB per node on TP2) and AOT assets |
| **ds4 / DwarfStar** (`ghcr.io/spark-arena/dgx-ds4`, sparkrun `ds4` runtime) | **yes**, 1214 Q2 and MXFP4. Images track ds4 through 2026-12-19 | yes, `make cuda-spark` | SSD streaming only, ~9–11 tok/s | resident, ~22–24 tok/s (RDMA) | Easiest to run, but slowest. Text only (vision is Metal-only). TP sessions run in order below 5 sessions. The full 341 GiB GGUF is needed on both nodes |
| **llama.cpp** | **mainline** (#31086 on 2026-10-25, `--ple` on 2026-11-09). 15+ follow-up `deepseek41` PRs | CUDA, but no GB10 numbers found | IQ1_S/IQ1_M only, via `--load-mode mmap --lazy-mode on` + Engram on CPU/mmap | **no TP**, only RPC layer split ([#32122](https://github.com/ggml-org/llama.cpp/issues/32122) shows RPC indexer bugs on another model) | Not recommended: no Spark data and no tensor parallelism |
| **SGLang** | b12x lane | yes | none found | none found | Only TP4 recipes exist (recipe-registry) |
| **warpgrid** (C++, CG/lab) | yes | yes | — | yes (3.07 bpw) | vendor-posted. New engine, little independent use |

---

## §5 — Quality cost of the quants

**Read each block only within itself.** Each publisher measures against its own reference with its
own text. [LIL notes](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE)
that two unmodified native engines already differ by **~0.06–0.08 KLD**, because 384-expert top-6
routing flips experts on 1-ULP GEMM differences.

**Unsloth, 1214 GGUFs vs their lossless BF16 GGUF** (~418 K tokens, 10 areas, [guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash), 2026-12-14):

| quant | main GiB | Engram | avg KLD | top-1 | tool-calling KLD |
|---|---:|---|---:|---:|---:|
| UD-IQ1_S | 114.0 | IQ4_NL | 0.1609 | 88.51 % | 0.0407 |
| UD-IQ1_M | 130.2 | IQ4_NL | 0.1033 | 91.03 % | 0.0341 |
| UD-IQ2_XXS | 153.9 | Q5_K | 0.0635 | 92.93 % | 0.0261 |
| UD-Q2_K_XL | 185.9 | Q5_K | 0.0369 | 94.52 % | 0.0167 |
| UD-IQ3_XXS | 217.5 | Q6_K | 0.0200 | 95.98 % | 0.0087 |

Unsloth's task benchmarks were run on **1017**, not 1214 (avg of 6, reference UD-Q8_K_XL 87.68).
Scores: Q2_K_XL 87.49, IQ2_XXS 86.63, IQ1_M 85.55, IQ1_S **83.53**. Lower bits also lengthen
reasoning: the truncated share rose from 1.48 % to 4.15 %.

**EXL3, measured by Mia** (123 held-out 4 K conversations, assistant tokens, vs FP8/MXFP4 source):
2.9 bpw KL **0.0101**, top-1 97.13 %. 2.5 bpw 0.0153 / 96.40 %. **1.55 bpw 0.0504 / 93.43 %.** On the
task suite (619 problems), 1.55 bpw on one Spark scored a 76.28 % macro average, against 77.20 % for
2.9 bpw on two ([card](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark)).
**Not covered by those KL numbers:** the runtime `EXPERT_TOPP=0.85` pruning that both Mia recipes
enable by default.

**LIL, same-engine "zero-floor", PyTorch TP8** ([2.65 card](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE), 2026-12-18):
OOD15 KL: TrellisMX 2.654 QAD **0.032**, diffbot EXL3 3.00 0.026, Mia EXL3 2.50 0.044. ZF-2K KL:
2.654 0.089, 2.35 QAD 0.089, Mia 2.50 0.147, eidonix PRQ 2.45 0.240. On **SWE-bench Verified-100**,
2.654 QAD resolved 71/100 against **72/100 native** (McNemar p = 1.0). This is the only
agentic-coding A/B against native that I found. **The 2.65 core exists only for gb202 (RTX PRO
6000).** A GB10 TP2 export would have to be built from its `source` branch `[inference]`.

**Baekpica VQ** (single-Spark ds4-dfm-rs build): generated-position KL **0.206**, top-1 85 %, and
on tool-call (DSML) text KL **0.58**, top-1 76.6 %. Measured on Runpod. The card says it *"has not
yet been served on a DGX Spark"* (2026-12-15). That makes it the weakest single-node option for an
agentic workload, despite the forum speed numbers.

**Verdict `[inference]`.** At TP2, the 2.8–3.07 bpw EXL3 builds and the 2.35–2.65 QAD TrellisMX
builds have no measurable loss on the tasks people ran (GPQA ~91, TEB 92–97, SWE-V100 −1). Native
weights with streamed experts are lossless by construction. On one Spark, the best measured option
is **EXL3 1.55 bpw** (KL 5× the 2.9 bpw build's, −0.9 pt on Mia's suite). IQ1_S/IQ1_M and VQ trail
it on every published metric.

---

## §6 — Gaps and open questions

- **Nothing here was measured on our hardware.** Every number is third-party, in most cases a
  single run by the author. Several TP2 Flare cores show **0 HF downloads** and come from a single
  publisher each. The Flare signature check proves who published a core, not that it is correct.
- **No figures against a native-1214 reference on our workload.** Our own memory notes that NVFP4
  quality had to be re-measured per model on one node. The same applies here.
- **llama.cpp on GB10 is unmeasured.** I found no forum post or issue with V4.1 numbers on a Spark.
- **Stock vLLM 0.35.0 on sm_121 is unverified.** I did not check whether the 0.35 release fixes
  #56461's warmup failures without patches.
- **Disk per node `[inference]`:** Flare TP2 core ~300–400 GiB. vLLM native TP2 needs 510 GB of
  checkpoint plus ~229 GiB of slot cache (~740 GB per node). TP1 needs ~975 GB. Mia TP1 needs ~600 GiB.
  **Local NVMe only:** our `/mnt/tank` NFS is wrong for Engram and expert streaming (September doc §3.5).
- **Host tuning conflicts with ours.** Mia TP1 needs a headless node, so not spark-03 with its GUI
  capture. It also needs `kho=off` and spark-attic. The vLLM fork wants swappiness 150 + zRAM.
  Owen's needs a 64 KiB kernel. Each of these touches node-prep.
- **The fabric:** every TP2 report used a **direct dual-rail CX7 link**. Owen also qualified
  `tp2-switched`.
- **Our sparkrun pin** (`sparkrun>=0.3.3`) and whether the agent can install the flare plugin are
  unchecked.

---

## §7 — Recommended first test

**Two Sparks, TP2, two arms on the same pair:**

1. **Primary arm: Flare TP2, [`allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10`](https://huggingface.co/allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10) @ `44d5f0b9643f47d48ec926b7c986d8cf27098f5e`.**
   This is the same runtime as the official TP3/TP4 recipes, so whatever we learn carries over to
   the 4-node commitment. No build is needed. It leaves the most headroom (90.9 GiB/rank, ~5–7 GiB
   free) and has the most KV (10 M). It has the best TP2 prefill (7 K tok/s), 48–52 tok/s C1, and
   GPQA 91.4. If quality falls short, the higher-bpw fallback is the aliasocracy EXL3-2.92 core
   (`gb10` branch `793dca9df84936dd407153af8b21f187456c03fa`): 52–56 tok/s, 103.9 GiB/rank, only ~4–7 GiB free.
2. **Control arm: native weights, lossless, through the vLLM fork** (`pilcothink/vllm_spark:0.35.0-ds41-1214-v2`,
   TP2, ~42 tok/s). It gives our own quality baseline (GPQA longgen + a TEB/agentic slice) to score
   the quant against, on the same nodes.

Sketch of the primary recipe (sparkrun-flare, modelled on the official TP3 file, with flags from the
allenc87 card):

```yaml
recipe_version: "2"
min_sparkrun_version: "0.4.4"      # + `sparkrun plugins add https://github.com/spark-arena/sparkrun-flare --enable`
runtime: flare
model: allenc87/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE-GB10
model_revision: 44d5f0b9643f47d48ec926b7c986d8cf27098f5e   # main, 2026-12-18
min_nodes: 2
max_nodes: 2
defaults:
  tensor_parallel: 2
  served_model_name: deepseek-v4.1-flash-1214
  max_num_seqs: 16
  memory_limit: "-6GiB"
  kv_cache_limit: memory
  scheduler_policy: balanced
  mtp_draft_tokens: 5
  mtp_adaptive_verification: true
  mtp_adaptive_verification_alpha: 1.0
  embedding_table_storage: disk
  embedding_table_workers: 1        # card: 1 beat 2/4/8 on io_uring
  embedding_table_cache_size: 2GiB
  embedding_table_resident_scales: true   # card: +29 % cold prefill on unified memory
```

**Single node, only if one Spark has to be the test.** Use Mia's TensorFold 1.55 bpw. It is the
best quality and speed available on one node, but needs a dedicated headless node with spark-attic
and `kho=off`, and its `EXPERT_TOPP` should be set to off for a fair quality read. Do not use a
single node as a proxy for the 4-node experience: it runs at ~⅓ of TP4 speed and ~⅛ of TP4 prefill.
