# GLM-5.2 on Intel Gaudi 2 with vLLM (int4 AutoRound MoE, 8 HPUs)

`gaudi2-glm-5.2` · [all Gaudi 2 recipes](https://github.com/LiquidLava1990)

Build and serving recipes for GLM-5.2 on one node of eight Intel Gaudi 2 (HL-225, 96 GB) cards with vLLM. The model uses int4 MoE experts quantized with AutoRound (`GLM-5.2-int4-experts-AutoRound`). The repo holds the champion serving config, about 220 experiment configs, build and quantization scripts, and an optimization project (`mmel/`) with written reports.

## Status

GLM-5.2 is an older generation, superseded by [gaudi2-glm-5.3-flash](https://github.com/LiquidLava1990/gaudi2-glm-5.3-flash). This repo is kept as a reference and is not actively developed. Host paths in the configs are specific to the original machine and need adjusting.

## Best known config

Champion: `configs/glm52-champion-ablid-maxctx-offload.env`, with bucket file `configs/glm52-champion-448k-64c.buckets`. Hardware is 8x Gaudi 2 HL-225 (96 GB) and about 500 GB host RAM. The file sets:

| Setting | Value |
|---|---|
| Image / container | `vllm-gaudi:next` / `vllm-glm52-champion-ablid-maxctx-offload` |
| Model | `GLM-5.2-int4-experts-AutoRound`, served as `glm52` |
| Parallelism | `--tensor-parallel-size 8 --enable-expert-parallel` |
| Context / slots | `--max-model-len 131072`, `--max-num-seqs 64`, `--max-num-batched-tokens 2048` |
| Block size / scheduler | `--block-size 128`, `--async-scheduling` |
| KV cache dtype | `--kv-cache-dtype fp8_inc`, with `HPU_FP8_KV_BF16_ATTN=1` |
| Hot KV | `--num-gpu-blocks-override 3500` (3500 x 128 = 448,000 tokens); `--gpu-memory-utilization 0.80` |
| Cold KV | `OffloadingConnector`, `cpu_bytes_to_use` 300 GB host RAM, LRU, `store_threshold` 1 |
| Prefix caching | enabled |
| MoE path | monolithic fused int4-to-fp8: `HPU_MOE_FUSED_MONOLITHIC=1`, `HPU_MOE_FUSED_MONO_INT4FP8=1`, `HPU_MOE_ROUTED_K=8` |
| Layer skip | `HPU_SKIP_LAYERS=35,36,40,41` (a full 8-layer skip broke tool-call formatting, per the file header) |
| Weights graft | `ABLITERATED=1`, `HPU_FP8_OTHER_GRAFT=/models/glm52-fp8-other-abliterated` |
| Parsers | `--reasoning-parser qwen3`, `--tool-call-parser glm47`, `--enable-auto-tool-choice` |
| Chat defaults | `enable_thinking` true, `reasoning_effort` max |
| Speculative decoding | none: this file has no `--speculative-config`, so MTP is off |
| Warmup | `VLLM_BUCKETING_FROM_FILE` with the 448k-64c bucket file, `VLLM_SKIP_WARMUP=false` |

The bucket file lists 20 prompt graphs and 24 decode graphs (per its header), compiled before the API opens. Decode covers batch sizes up to 32 plus batch-64 block-table tiers. The header says the 8192 entry bucket is needed when 56 or more requests share cached prefix blocks. The file also notes that 4000 blocks (500K tokens) ran out of memory under long-context load, which is why the pool is 3500.

## Results

Measured on the champion container (production run, 2026-07-12). At the time it ran a 153,600-token hot KV pool; the current file sets 448K hot KV.

| Concurrency | Decode, aggregate |
|---|---|
| 1 (single stream) | 14.77 tok/s |
| 56 | 275.3 tok/s |
| 64 | 303.2 tok/s |

A later re-measure on a 448K hot pool (August 2026, after a stress run) gave about the same: 14.75 tok/s single stream, 277.7 at 56 and 310.2 at 64. That run may have used a six-resident-expert variant of the champion, not this exact file.

Earlier experiments on other configs, for comparison:

| Measurement (other configs) | Value | Source |
|---|---|---|
| Single stream, no MTP / native MTP | 14.5 / 15.3 tok/s | `GLM52_MAXING_ROADMAP.md` |
| Concurrency 16, MTP off / on (2048 context) | 47.2 / 69.2 tok/s aggregate | `mmel/GLM_MTP_CONC_RESULT.md` |
| Concurrency 32, MTP off / on (2048 context) | 89.6 / 127.2 tok/s aggregate | `mmel/GLM_MTP_CONC_RESULT.md` |
| Concurrency 128, int4 / with routed-BSGT1 | about 247 / 264 tok/s aggregate | `GLM52_MAXING_ROADMAP.md` |

## Quick start

Configs are launched with `containers.sh` from [gaudi2-common](https://github.com/LiquidLava1990/gaudi2-common), run from the directory that holds the launcher and models:

```bash
cd $HOME/AI
./containers.sh on glm52-champion-ablid-maxctx-offload
./containers.sh off glm52-champion-ablid-maxctx-offload
```

Before the first run:

1. Build `vllm-gaudi:next` and apply the patches from gaudi2-common. The champion mounts patched `hpu_model_runner.py`, `utils.py`, `hpu_attn.py` and KV-offload files from `$HOME/AI/vllm-gaudi-patch` and `$HOME/AI/_src`.
2. Quantize the model with `glm52/quant/` (or supply the quantized checkpoint) at the path `MODEL_PATH` expects, and provide the abliterated fp8 graft at `/models/glm52-fp8-other-abliterated`.
3. Create the MoE repack cache. `configs/glm52-base.env` says to run `./containers.sh on glm52-mint` first. The champion mounts that cache at `/repack_rw`.
4. Place `glm52-champion-448k-64c.buckets` in `$HOME/AI/models/`, where the env file mounts it from.
5. Edit the host paths in `EXTRA_MOUNTS`. Shared settings such as host and API-key behavior come from `common.env` in gaudi2-common.

## Repo map

| Path | Contents |
|---|---|
| `configs/` | The champion `.env` and `.buckets` files, plus experiment variants (see below). |
| `glm52/` | Build and validation scripts: `build_glm52.sh`, `quant/`, `bench/`, `async_spec/`, `multi_cand/`, `leakmap*.sh`, `sweep_depth.sh`, `validate_all.sh`. `README_TRAY_READINESS.md` describes the precision scheme (int4 experts, fp8 non-expert linears, bf16 for indexer, router, norms and embeddings). |
| `GLM52_MAXING_ROADMAP.md` | What limits single-stream and concurrent speed. Start here. |
| `mmel/` | Optimization project: designs, readiness checks, A/B scripts, kernel prototypes, verdict reports. Useful: `GLM_MTP_CONC_RESULT.md`, `STACK_COLLAPSE_MAP.md`, `MEGAKERNEL_CONSOLIDATION_VERDICT.md`, `TREEVERIFY_READINESS.md`, `EVAL_QUALITY.md`. |

Experiments in `configs/` (other configs, not the champion):

| Pattern | Explores |
|---|---|
| `glm52-base`, `glm52-conc*` | int4 baseline and concurrency settings |
| `glm52-async*`, `glm52-coalesce*` | async scheduling and coalescing |
| `glm52-dp2tp4*`, `glm52-dpattn` | data/tensor parallel splits |
| `glm52-eagle*` | EAGLE speculative decoding |
| `glm52-champion-k5/k6-*` | depth-skip screening of the champion |

## Lessons learned

- A full 8-layer skip broke tool-call formatting; the champion keeps a four-layer subset.
- A first-hit prompt shape can allocate memory after HBM fragments. Precompiling a bounded bucket file at startup avoids this (champion file header).
- A 3500-block hot pool was the robust ceiling with the offload connector; 4000 blocks ran out of memory.
- The roadmap attributes the single-stream limit to the float-only matrix engine (int4 always dequantizes) and the serial 78-layer chain.

## Related repos

- [gaudi2-common](https://github.com/LiquidLava1990/gaudi2-common): shared kernels, patches, base Dockerfiles, `serve.sh` and `containers.sh`.
- [gaudi2-glm-5.3-flash](https://github.com/LiquidLava1990/gaudi2-glm-5.3-flash): the successor model repo.

## License

Apache License 2.0. See [LICENSE](LICENSE). Model weights are not included and keep their own licenses.
