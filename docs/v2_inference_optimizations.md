# V2 native inference optimizations

This `OpenDDE_V2` fork ports the optimized V1 inference path to the V2 model.
Optimized V1 is maintained separately in
[OpenDDE](https://github.com/1326093445a/OpenDDE). These changes do not convert
V1 weights into V2 weights: select `opendde_v2` and load its released checkpoint.

## Environment and defaults

Use a separate V2 environment. V2 requires Python 3.12–3.14 and Torch
2.12–2.15; the V1 `opendde` environment with Torch 2.7.1 is not the supported
V2 environment. This port was exercised with Torch 2.13.0+cu130, Triton 3.7.1,
cuEquivariance 0.10.0 and opt_core 0.5.228.0 on H200.

For native inference on Linux x86_64 with CUDA 13:

```bash
uv venv --python 3.12 .venv-v2
uv pip install --python .venv-v2/bin/python --torch-backend cu130 -e '.[native-gpu]'
source .venv-v2/bin/activate
```

The `native-gpu` extra installs cuEquivariance and opt_core, without the separate
OpenDDE-Kernel model-patching package. It does not change an existing V1 env.
The smaller `flashpairformer` extra installs opt_core alone for an environment
that already has matching CUDA/cuEquivariance packages. CPU/MPS users should
select `--trimul_kernel torch --triatt_kernel torch` explicitly.

| Setting | Default in this branch |
| --- | --- |
| Model / precision | `opendde_v2` / BF16 mixed precision |
| LayerNorm | Torch (`LAYERNORM_TYPE=torch`) |
| Triangle multiplication / attention | FlashPairformer TMK3 / cuEquivariance |
| Recycles / diffusion steps | 10 / 200 |
| Samples / diffusion chunk / confidence chunk | 5 / 5 / 5 |
| Designs per forward | 1 |
| Padding ratio / pair-token budget | 0 / 0 (limits disabled) |
| Diffusion shared caches / projection fusion | On |
| Native projection-cache budget | 2048 MiB, additionally bounded by available memory |
| Diffusion pair-conditioning row chunk | Off by default |
| Serial diffusion projection cache | Off by default |
| TF32 | Off |
| Efficient diffusion attention / CUDA replay | Off; opt-in |
| First-sample screening / batch refill | Off; opt-in |
| Protein MSA / templates / RNA MSA | On / off / off |

The existing length-dependent mixed-precision policy is retained: for at most
2560 residue tokens, diffusion and confidence run in FP32 while the trunk uses
BF16. `--dtype fp32` disables BF16 autocast. TMK3 falls back to cuEquivariance
for FP32 computation, short sequences and unsupported configurations; training
uses the differentiable path. Stable sorted atom aggregation replaces unordered
CUDA inference atomics; CPU and gradient-enabled paths retain the original
reduction. That change can change results relative to unmodified upstream V2.

## Batch designs separately from samples

`--batch_size 2 --sample 5` predicts two independent designs, each with five
samples. Residue and structural-token networks are batched; atom topology,
chains, RNG streams, confidence summaries and output files stay per design.
V2 distance-constraint embeddings and masked-feature sanitization are retained.
Protein MSAs are sampled and embedded separately for each design, so MSA depths
may differ. Templates, RNA MSA, TFG guidance and the disk trunk cache are not
supported by native batching and fail validation before loading weights.

From the repository root, using the downloaded V2 checkpoint:

```bash
OPENDDE_KERNEL=0 LAYERNORM_TYPE=torch opendde pred \
  -i examples/cofold/native_batch_v2.json -o output/v2_batch \
  -n opendde_v2 --use_msa false \
  --batch_size 2 --batch_max_padding_ratio 1.0 \
  --cycle 10 --step 200 --sample 5
```

The example contains two named copies of the repository's 7r6r complex with
different seeds, so both residue and structural counts match. Set `--use_msa
true` to use the included precomputed protein MSA. Normal inputs can contain
different sequences, chains and lengths; no MSA is required for batching.

**Set the padding policy deliberately for batches larger than one.** A ratio
of `1.0` requires exact equality of both residue and structural-token counts.
It avoids cross-design padding; it does not promise bitwise equivalence to a
serial run. Larger ratios allow padding. The ratio is estimated as
`B * max(length)^3 / sum(length^3)` independently in the two token spaces.
`--batch_max_pair_tokens` additionally limits `B * max(length)^2` in both spaces.
Zero disables each limit. Inputs retain source order, and the scheduler flushes
when a candidate exceeds a limit, changes precision bucket, or fills the batch.
It logs why it flushed. A cap can therefore produce batches smaller than requested.

BF16 output can depend on batch shape and padding even when masks are correct.
Hold grouping, order, precision and seeds fixed for comparisons; V1 padding
measurements are not V2 accuracy measurements. Ordinary forward/warmup OOMs split
multi-job batches and retry; this can change grouping. Singleton failures are
reported. A capture failure is fatal to the worker and is never split/retried.

Multiple GPUs run independent batches, with no NCCL collective in this native
path. Batch size is **per GPU**:

```bash
OPENDDE_KERNEL=0 LAYERNORM_TYPE=torch torchrun --standalone --nproc_per_node=2 \
  -m runner.batch_inference pred \
  -i your_designs.json -o output/v2_multi_gpu \
  -n opendde_v2 --use_msa false \
  --batch_size 2 --batch_max_padding_ratio 1.0 --sample 5
```

Provide enough designs to fill each rank. Each design and all its seeds belong
to one rank. This is separate from OpenDDE-Kernel's context parallelism, which
spreads one complex over GPUs. Native batching skips that package's automatic
activation; `OPENDDE_KERNEL=1` with native batching is rejected. Legacy serial
inference retains upstream auto-activation when the package is installed; use
`OPENDDE_KERNEL=0` to ensure the module path described here.

## Optional features

- `--diffusion_cuda_graph true` captures the native denoiser. Random sampling
  stays eager. Shapes and conditioning are owned by each request; changing the
  sample chunk can cause another capture. This also routes CLI batch size 1
  through the native path. Replay is not a general speedup guarantee.
- `--diffusion_attention_backend efficient` uses the flattened 4D SDPA layout.
  It works with serial and batched native inference and can change floating-point
  results.
- `--diffusion_conditioning_row_chunk_size 128` builds the shared diffusion pair
  cache in chunks of 128 structural-token rows. Chunking bounds the temporary
  tensors for projection and concatenation. The completed cache still occupies
  device memory. This option requires shared diffusion caching, which is enabled
  by default.
- `--serial_diffusion_projection_cache true` reuses fixed single and pair
  projections in unguided serial inference, within the configured projection-cache
  budget. It requires shared diffusion caching.
- `--early_stop_ipsae_threshold 0.05 --diffusion_chunk_size 1
  --confidence_chunk_size 1` enables first-generated-sample screening. Zero or
  below-threshold ipSAE can stop generation; unavailable/nonfinite scores do not.
  In a fixed batch, generation stops only if all members meet the stop rule.
- Add `--batch_refill true --batch_size 2` to retire screened jobs separately
  and refill slots. Refill requires exact residue and structural counts,
  retains each survivor's RNG, and writes completion/sample metadata. It does
  not retry an active session by shrinking its width. Leave screening/refill
  off to generate all five samples.

Unguided diffusion reuses atom-to-token sort order and segment lengths within
each request. Efficient diffusion attention, pair-conditioning row chunking,
and the serial projection cache use native OpenDDE inference and conflict with
`OPENDDE_KERNEL=1`.

Compilation experiments from V1 are not enabled or exposed as production flags.
Fused LayerNorm remains opt-in through `LAYERNORM_TYPE=fast_layernorm`; the V2
port's validation used Torch LayerNorm.

## Grouped ipSAE

For an antigen plus heavy/light chains, add this field to the job:

```json
"ipsae_interface": [["A"], ["B", "C"]]
```

Use the actual output chain labels, including individual copies of count
entities. Validation rejects unknown/non-protein or overlapping chain selections
before prediction. The model maps labels to asym IDs and the writer maps them
back; confidence still belongs to its original design/sample. The scalar pools
CA tokens on each side and excludes within-side and unlisted pairs. All pair
records remain available. Without this field, the scalar is defined for exactly
two protein chains and otherwise null. Pooling is an extension of the two-chain
ipSAE definition, not the published per-pair score.

## Validation on 2026-12-02

Validation used the released `opendde_v2.pt`, SHA-256
`7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492`.
The temporary validation environment inherited packages from the existing
Torch 2.13 environment; neither the V1 nor Mol-1 environment was modified.
This was not a clean installation from the dependency lock/pins.

- Real 7r6r/7pzb unequal batch: 245/600 residues, 475/1122 structural tokens,
  two recycles, four diffusion steps, three samples. TMK3 matched cuEquivariance
  bitwise across all compared prediction fields, including confidence. Repeat,
  reversed-order and replay results also matched bitwise. TMK3 served 496 calls
  per batch; 16 FP32 confidence calls fell back.
- Real 7r6r native singleton: ten recycles, 200 steps, five samples. Replay and
  eager matched bitwise across coordinates and confidence. One capture and 200
  replays, with no eager fallback. Single forward timings were 26.32 s eager
  and 27.36 s replay, including graph setup: no replay speedup established.
  These were validation passes, not a warmed, alternating speed benchmark.
- Eight-design batch of 7r6r copies: one recycle, three steps, one sample.
  Eager and replay matched bitwise across all compared outputs; one capture,
  three replays, no eager fallback. This is a shape/execution smoke test.
- Two-rank CLI with protein MSA: four copies of 7r6r, two designs per GPU,
  one recycle, three steps, two samples. Both ranks completed 2/2 designs and
  wrote separate outputs. All four identical jobs matched across each sample's
  confidence JSON. Reduced-step runs validate execution, not structure quality.
- Main repository test run: 531 passed, 28 skipped, one expected failure. This includes
  batching, constraints, per-job MSA, grouped ipSAE, screening/refill, scheduler
  OOM splitting, fatal capture propagation and upstream training checks.
- CUDA aggregation, projection-cache and graph tests: 54 passed on Torch 2.13.
  Failure tests inject capture/warmup errors; they do not exhaust GPU memory.
- Additional attention/mask tests: 99 passed with CUDA enabled, including
  eight ragged jobs with five samples and sample chunks of 2, 3 and 5.

Reproduce the checks in the chosen V2 environment:

```bash
python -m pytest tests --ignore=tests/benchmarks --ignore=tests/smoke -q
OPENDDE_RUN_GRAPH_TESTS=1 OPENDDE_RUN_BATCH_KERNEL_TESTS=1 python -m pytest \
  tests/test_atom_aggregation.py tests/test_denoiser_graph.py \
  tests/test_diffusion_projection_cache.py tests/test_diffusion_attention_execution.py -q
```

Parity above compares backends within the ported native path. It does not
assert parity with unmodified upstream, legacy serial inference, different
padding/grouping, fused LayerNorm, or the separate OpenDDE-Kernel package.
Large-complex replay, clean comparative speed benchmarks and the design-optimized
`opendde_v2_co.pt` checkpoint remain unmeasured in this port.
