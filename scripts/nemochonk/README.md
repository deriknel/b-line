# Experimental NemoChonk Nano 95B A7B Preview

This build serves one text sequence on two Arc Pro B60 GPUs and has an experimental dual-B70 option. It requires Linux, the Intel SYCL toolchain with OpenMP, OpenSSL development headers and a host with room for mapped weights. The mixed checkpoint is specific to Mistral revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`. The server uses the B-Line model interface, scheduler, sampler and HTTP implementation. GGUF is only a tensor container here.

## Download the mixed checkpoint

The [experimental prerelease](https://github.com/TanWeiXuan/b-line/releases/tag/nemo-nano-b60-int4-v1) includes the tokenizer, model metadata, all 40 signed INT4 stacks, the other text weights and the license. Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md), including section 2, before downloading or using the model. Keep LICENSE.md with copies.

**Attribution notice: 2026 - Mistral**

From the branch root, use Python 3.11+ on Linux with at least 55 GiB free on a filesystem supporting sparse files. Use a fresh directory outside the repository.

```bash
export MODEL="$HOME/models/nemo-b60-v1"
python3 scripts/nemochonk/download.py "$MODEL"
# Optional offline recheck
python3 scripts/nemochonk/download.py "$MODEL" --verify-only
```

The 53.13 GiB transfer omits 31.875 GiB of superseded expert tensors. The installer verifies each asset against a pinned SHA-256 manifest. Run the same command to resume at the last complete asset. The last step installs a sparse `base.gguf` at the offsets expected by this loader. It has holes at the omitted tensors. Use it only with this branch and the accompanying `int4/` directory. A generic GGUF loader would see zeros for those weights. Preserve sparse files when copying (for example, `cp -a --sparse=always`). The `base_sha256` config field identifies the complete source GGUF. Use the manifest for checking the installed files.

## Optional 12 expert blocks per B60

Start with the mixed download above. The offline converter can move four more target
MoE blocks to the GPUs, for 12 per card and four remaining on the CPU. It reads
the original MXFP4 projections for layers 4, 5, 23 and 24 and builds eight signed
INT4 g128 stacks. Layers 3, 7, 20 and 22 retain their original CPU experts.
This changes the numerical representation and can affect generated tokens.

Use a separate output directory, Python 3.11+ and a recent g++ with OpenMP.
Allow 6.19 GiB plus temporary space. Existing extra stacks in the input
`int4/` directory are linked after SHA-256 verification. Repeating the same
command verifies completed stacks and resumes missing ones. Keep both directories.

```bash
export MIXED="$HOME/models/nemo-b60-v1"
export MODEL="$HOME/models/nemo-b60-24"
OMP_NUM_THREADS=8 python3 scripts/nemochonk/bake_b70.py "$MIXED" "$MODEL" --gpu-blocks 24
export XEN_NEMO_INT8=1 XEN_NEMO_MTP_GPU=0
```

Use the build and run section below with this `MODEL` and replace `--kv fp16`
with `--kv int8-v4`. The offline equivalent is `XEN_NEMO_KV=int8-v4`. For
native MTP, use the separate sidecar with depth 2 and CPU draft experts.
Each GPU needs about 3.11 GiB more than the original placement at the same
precision. Check both cards for adequate free memory. `--plan` uses the selected dense
precision and counts the FP32 row scales, including native MTP when supplied. To revert the
placement, set `MODEL="$MIXED"`.

## Testing a pair of B70s

Experimental. Use two matching Arc Pro B70s with 32 GiB each. The runtime uses a contiguous layer split and stages the boundary through system RAM. Peer access is unnecessary. First try the mixed download above. It runs 10 target expert blocks on each card and eight on the CPU across both stages. Use the same build and launch commands as for B60.

To place all **28 target expert blocks** on the two B70s (14 per card), run the offline upgrade below from the branch root. It reads only the eight retained MXFP4 blocks from the mixed base and writes 16 new projections. No second GGUF download is needed. Allow an extra 12.375 GiB plus temporary space. Use Linux, Python 3.11+ and a recent g++ with OpenMP and `_Float16` support.

```bash
export MIXED="$HOME/models/nemo-b60-v1"
export ALL="$HOME/models/nemo-b70-int4"
python3 scripts/nemochonk/download.py "$MIXED" --verify-only
OMP_NUM_THREADS=8 python3 scripts/nemochonk/bake_b70.py "$MIXED" "$ALL"
```

The second directory links to the mixed weights, metadata and license. Keep both directories in place. The converter searches 21 clipping thresholds per group of 128, rounds the scale to FP16 and uses signed codes from −7 to 7. It checks each new stack against its pinned SHA-256 before renaming it. Re-run the same command to resume. If a hash fails, keep the original files and report the compiler and CPU. The loader accepts the pinned 20- and 24-block layouts on either matched pair. The 28-block layout requires two B70s.

After building, run the server command below with `--plan` first, once with `MODEL="$MIXED"` and once with `MODEL="$ALL"`. Compare the estimate with free memory **on each GPU**. The plan uses the selected dense precision and excludes driver overhead. The embedding remains host mapped. Optional MTP has independent expert placement. Leave MTP off for the first comparison. The additional eight blocks change precision as well as placement, so generated tokens can differ.

For comparable profiles, use the same prompt file, BF16 defaults and 32K allocation for both runs. See the timing section for the tokenizer dependency. These commands use fresh output directories.

```bash
python3 scripts/nemochonk/bench_jobs.py "$MIXED" --long > b70.jobs
for layout in mixed all; do
  model="$MIXED"
  if [ "$layout" = all ]; then model="$ALL"; fi
  mkdir "profile-$layout" || exit 1
  XEN_NEMO_PROFILE=1 build/xenithium-nemochonk "$model" 32768 b70.jobs "profile-$layout" \
    > "profile-$layout/timing.log" 2> "profile-$layout/profile.log" || exit 1
done
```

Please include the commit, CPU, kernel, Intel compute-runtime version, PCIe link speed and width per card, available VRAM per device, timing lines and stage profiles. The all-INT4 run has no CPU target expert routes to tally. For the 32K stress job, distinguish throughput through the first EOS from throughput over all 512 generated tokens.

## Optional preparation from existing inputs

Skip this section when using the download.

The original full text base was locally converted from Mistral revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` using llama.cpp `14e7c7adc73efa66de842a1f89802fa03d6c34a6` with a streaming expert writer, `--mistral-format --outtype bf16` and no MTP. The full base SHA-256 is `3ab2a4c131d728ff6e4f20505a727510b805766bec7771d92d83584a42f71da1`. Similar file sizes or quantization labels do not establish compatible tensor offsets.

Use a local text GGUF of exactly 58,024,733,888 bytes with the SHA-256 in `prepare.py`, the release's `tekken.json`, and the signed INT4 overlays from the mixed experiment. The preparation script needs Python 3.11+ with gguf-py. It creates symlinks, a config and an offset index. Keep the inputs in place. Re-run preparation after moving or changing an input. The loader checks the index digest plus the overlay hashes. The base content and tokenizer hashes are checked at preparation time.

* The 40-block tensor order has 32 GDP blocks and eight indexed attention blocks. Blocks 0–19 live on device 0, the rest and output head on device 1. In the original mixed layout, host expert blocks are 3, 4, 5, 7, 20, 22, 23 and 24. The embedding is host mapped.
* The remaining 20 routed blocks each have `blk.N.ffn_{up,down}_exps.weight.i4`. Each file contains 512 expert matrices in row order. Each group along the input axis contains a little-endian FP16 scale and 64 bytes of signed, two's-complement nibble pairs, low nibble first. Each file is 792 MiB. The hash list contains one tensor name without the .i4 extension followed by its SHA-256 per line. This preparation step produces the mixed layout.
* A stock GGUF, SafeTensors directory, or Qwen bake alone cannot be used. This patch contains neither weights nor the original conversion pipeline.

```bash
python scripts/nemochonk/prepare.py --base "$BASE" --int4 "$OVERLAYS" \
  --hashes "$HASHES" --tekken "$TEKKEN" --output "$MODEL"
```

## Build and run

Run from the source root in an initialized Intel environment. Set MODEL to the directory installed above.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j4
ctest --test-dir build -R '^nemochonk-host$' --output-on-failure
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
build/xenithium-server --host 127.0.0.1 --port 19184 --served-model-name nemochonk-native \
  --model "$MODEL" --slots 1 --context 32768 --kv fp16 --drafter 0 --graphs 0 \
  --prefix-cache-gib 1 --prefill-chunk 128 --warmup 1 --threads 8 --temperature 0
```

Add `--plan` for a host-only estimate. The device selector must expose exactly the two matching B60s or B70s. By default the two stages exchange residuals through the host in prompt chunks of up to 128 tokens. The larger scheduler windows below can use two alternating device buffers. By default each layer processes up to 32 prompt tokens with batched projections, ordered GDP updates and causal attention. GPU expert tiles group up to four routes to the same expert by default. CPU projections sort routes by expert with eight threads per active stage. Greedy selection runs on GPU 1. Sampling and explicit logit requests can still fetch the whole row. The server supports a single text slot. See the optional two-card settings below for tensor parallelism.

* `--context` accepts up to 262,144. The example uses 32,768, the largest size run on a pair of B60s. A pair of B70s with all 28 expert blocks on the cards returned a three-key lookup at 65,024, 130,560 and 250,000 tokens (one prompt each, INT8 dense, `int8-v4`, native MTP). Check `--plan` against free memory on each GPU before raising it. Each attention block keeps one cache row per token.
* Use `--kv int8-v4` for the server or `XEN_NEMO_KV=int8-v4` for the offline runner to compress target and native MTP attention. The offline default is `fp16`. Each 256-dimensional MQA row uses signed INT8 keys with one FP32 scale and signed INT4 values with one BF16 scale per 32 dimensions. The separate 128-dimensional sparse index stays FP16. This uses 660 bytes per token per attention block including the index, down from 1280. The change is lossy and can change generation. No weight conversion is needed. Build `xenithium-test-nemochonk-kv` and run `ctest --test-dir build -R '^nemochonk-kv$' --output-on-failure` to compare device bytes and decoded rows against the QSA CPU reference.
* `XEN_NEMO_BATCH=1` forces one-row projections. `XEN_NEMO_SERIAL=1` disables overlap. `XEN_NEMO_HOST_PICK=1` restores host greedy selection.
* The server reuses the current slot’s common token prefix by default, including with native MTP. Use `--prefix-cache 0` for cold runs. K/V and index keys stay in place. Host snapshots save GDP state and convolution history. The smaller of 32 snapshots or the amount allowed by `--prefix-cache-gib` is used, at 30.19 MiB per snapshot for the target alone or 30.20 MiB with MTP. This cache is volatile.
* `XEN_NEMO_PROFILE=1` prints aggregate host wall times and CPU route counts by layer on exit. Stage times include submission and blocking. Readback includes waiting on earlier queue work. The stages overlap and the second stage can leave queued work, so these times do not add up to end-to-end latency. Treat the rankings as workload-specific.
* `XEN_NEMO_EVENTS=1` enables the host profile plus SYCL kernel timing on the model and peer queues. Use eager execution (`--graphs 0`). On exit, stderr includes `NemoChonk kernel` lines with phase, card, operation, calls and total device milliseconds. Target verification and accepted-prefix repair count toward decode. Recursive MTP proposals have a separate draft phase, including their use of the shared output head. The draft host line reports CPU expert work and waits for those proposals.
* With tensor-parallel backbone or expert weights, event profiling stages cross-card transfers through host memory and waits on each side. This avoids copy-engine faults observed on dual B60s with profiling enabled. It changes overlap and wall time. Leave event profiling off to use the normal asynchronous peer copies. The host-only timer switch `XEN_NEMO_PROFILE=1` retains the normal transfer path.
* These are selected kernel durations, aggregated across every job including warm-up. The collector uses each marked call’s returned event, so split operations can be undercounted. Memory copies and unmarked kernels are excluded. GPU queues, CPU work and device waits overlap. Measure throughput in a separate process with profiling off.

Use `/v1/chat/completions` with `reasoning_effort` set to `low` for the diagnostics. The default is high. Allow enough output tokens for reasoning. Calls are returned to the client and are never executed by this backend.

For offline scoring, invoke `build/xenithium-nemochonk "$MODEL" 32768 JOBS OUT_DIRECTORY`. The job format is documented in `tools/nemochonk.cpp`. Use a fresh output directory. Mode 1 continues through EOS for capacity testing. Mode 2 outputs one FP32 vocabulary row per prompt token, so use short inputs. Mode 3 checks the full logit vector against single-token execution at every prompt chunk boundary, then verifies the device pick against the CPU argmax.

To check parity offline with synthetic token IDs, run the following commands.

```bash
mkdir -p results-nemo
python3 - <<'PYTHON' > results-nemo/check.jobs
for n in (2, 5, 9, 17, 28, 31, 32, 33, 63, 127, 128, 129, 2077):
    print('check' + str(n), n, 1, 3, 1, *(1000 + i % 64 for i in range(n - 1)))
PYTHON
build/xenithium-nemochonk "$MODEL" 32768 results-nemo/check.jobs results-nemo
```

## Optional native multi-token prediction

The v1 mixed download contains the target only. For MTP, use the original Mistral snapshot pinned above, including the prediction weights. Use the conversion environment from [llama.cpp revision 14e7c7a](https://github.com/ggml-org/llama.cpp/tree/14e7c7adc73efa66de842a1f89802fa03d6c34a6) with its bundled gguf-py. Set LLAMA to that checkout and SOURCE to the snapshot. Allow 7 GiB of temporary space in addition to the source and target. Keep the license with the local files.

```bash
export MTP="$HOME/models/nemo-b60-mtp"
export PYTHONPATH="$LLAMA/gguf-py"
HF_HUB_OFFLINE=1 python "$LLAMA/convert_hf_to_gguf.py" "$SOURCE" \
  --mistral-format --mtp --outtype bf16 --outfile "$HOME/models/nano-mtp.gguf"
python scripts/nemochonk/prepare_mtp.py "$HOME/models/nano-mtp.gguf" "$MTP"
```

The extractor keeps only the 27 tensors of block 40. The loader verifies the SHA-256 of both the index and the 1,872,648,192-byte payload. The intermediate GGUF can be removed after extraction. The native NextN block reuses the target's input embeddings and output head. Its routed experts use CPU MXFP4 by default. Its projections and independent indexed attention run on the second GPU. The INT8 option applies to eligible draft projections as well as the target.

For the server, add `--mtp "$MTP" --mtp-depth 2 --lookup 0` to the command above and export `XEN_NEMO_INT8=1` for the tested precision. Keep `--drafter 0 --graphs 0`. Leave prefix caching enabled for repeated prompts and tool calls. The example sets a 1 GiB host budget, enough for all 32 snapshots. Omitting the MTP directory preserves direct decoding. Depths 1 through 3 propose a chain with one recursive prediction block. The scheduler can shorten drafts. The offline runner requests fixed depths until the output cap approaches.

With native MTP, a prefix of N committed target tokens contains N − 1 complete draft pairs. Each snapshot also saves the final target hidden row (3,072 FP32 values, 12 KiB). On reuse, the model rewinds the draft attention and index to N − 1 and pairs the saved row with the first new token. Speculative rows beyond the committed prefix are discarded. Measure reuse with `usage.prompt_tokens_details.cached_tokens` and check `vllm:spec_decode_num_accepted_tokens_total` in `/metrics`. A changed prompt can reuse the shared prefix up to a saved boundary.

Check the server defaults and explicit cache opt-out with the host-only memory planner. The second test uses a prepared MTP sidecar.

```bash
XEN_NEMO_TEST_SERVER=build/xenithium-server XEN_NEMO_TEST_MODEL="$MODEL" XEN_NEMO_TEST_MTP="$MTP" \
  python -m unittest discover -s scripts/nemochonk -p test_prefix_plan.py
```

To test restoration with local weights, use the same device selector and inference environment as the server. Stop other workloads on the pair first. The test checks live reuse, divergent continuations, partial verification rollback, snapshot recycling and the sparse-attention boundary. It skips when both model paths are unset. Use absolute paths for any shortlist or hot map because CTest runs in the source tree.

```bash
cmake --build build --target xenithium-test-nemochonk-prefix
XEN_NEMO_TEST_MODEL="$(realpath "$MODEL")" XEN_NEMO_TEST_MTP="$(realpath "$MTP")" \
  XEN_NEMO_KV=int8-v4 ctest --test-dir build -R '^nemochonk-prefix$' --output-on-failure
```

To place the prediction block’s routed experts on GPU 1, export `XEN_NEMO_MTP_GPU=1` before running either the server or offline runner with MTP. This uses the same verified sidecar. The two 512-expert stacks keep their original packed MXFP4 representation and take another 1.594 GiB on that card, plus 190 KiB of device scratch. The host staging allocation is released after upload. Check `--plan` with the flag set, especially on B70s with all target experts on the GPUs. A device allocation failure aborts loading. Unset the flag or use `0` to return to CPU drafting experts. The target’s expert placement is unchanged.

The GPU kernel computes a single routed row at each proposal. Run `cmake --build build --target xenithium-test-nemochonk-mtp` and `ctest --test-dir build -R '^nemochonk-mtp$' -V` to compare with the CPU reference on synthetic MXFP4 data without the checkpoint. Small floating-point differences can change proposals. The target still verifies each token.

The target verifies the current token and up to three proposals together. It saves intermediate GDP states on each GPU. On rejection it restores the last committed state and rewinds the indexed attention cache. Draft KV is rebuilt from committed target hidden states paired with their following input tokens. The first prediction after a prompt comes from the target.

```bash
mkdir results-mtp
python3 scripts/nemochonk/bench_jobs.py "$MODEL" --mtp --long > results-mtp/jobs
XEN_NEMO_INT8=1 build/xenithium-nemochonk "$MODEL" 32768 results-mtp/jobs results-mtp "$MTP" > results-mtp/stdout.log
python3 scripts/nemochonk/check_mtp.py results-mtp
```

The optional final argument enables one extra integer before the input IDs in each job. Depth 0 runs the target alone. Mode 4 forces commits of one through four rows and compares full target logits, the next step and freshly primed draft picks. The generated check crosses token 2,048. The `spec` line gives job, depth, target calls, proposed tokens, confirmed proposals and counts of one- through four-row commits. The `draft_ms` line gives the job, total proposal time and milliseconds per proposal, including the shared output head, greedy pick and any pending queue work. Decode includes drafting, verification and cache repair. It excludes the first token. Compare the saved token IDs as well as throughput. For fixed-budget runs, `to_eos` gives job, first EOS position, elapsed decode seconds and tokens/s through that EOS.

## Reproduce the timing jobs

The optional fixture generator uses synthetic Python files and `mistral-common==1.13.1`. Run it with the downloaded Tekken tokenizer in a separate Python environment. The downloaded weights are sufficient for inference. The fixture generator needs no network once the dependency is installed.

```bash
mkdir -p results-timing
python3 scripts/nemochonk/bench_jobs.py "$MODEL" --long > results-timing/jobs
build/xenithium-nemochonk "$MODEL" 32768 results-timing/jobs results-timing
```

Omit `--long` to skip both lookups. The job file contains one warm-up, three 512+64 runs and one 4,096+128 run, each with fresh model state. The optional 7,680-token lookup stops at EOS. The 32,256-token lookup forces 512 output tokens to stress capacity. Grade its answer through the first EOS only. The generator contains both answer keys. Report median throughput over the three 512-token jobs, and label the longer jobs as single observations. Prefill here includes prediction of the first token. Decode counts the remaining output tokens.

For GPU diagnostics use `--graphs 1` on the server or `XEN_NEMO_GRAPHS=1` on the offline runner. The graph covers contiguous GPU-only GDP runs during decode. Host expert blocks and position-dependent indexed attention stay eager. The example uses eager execution. The graphs added no consistent throughput benefit in the initial dual-B60 test.

`XEN_NEMO_INT8=1` is a separate, quality-changing experiment. It compresses aligned BF16 projections including the output head at load time, except indexer and shared expert projections. It uses the engine's symmetric per-output-row INT8 packing with FP32 scales, BF16 activations and FP32 accumulation. The underlying model files stay unchanged. Leave it unset for the reference mixed configuration and published parity checks. The memory planner remains conservative and budgets the BF16 version.

See [dual B60 measurements, limitations and contribution ideas](RESULTS.md).

## Optional two-card experiments

These switches are off by default. Set them in the environment of both the launcher and the runner, including when using `--plan`. Use `--graphs 0` for the two-card backbone. Compare changes separately with identical prompts, scheduling and output caps. A match on a few greedy prompts does not establish quality parity.

| Variable | Effect |
|---|---|
| `XEN_NEMO_VERIFY_TIMING=1` | Offline runner only. Emit `verify_ms JOB ROWS MS` for each speculative step, grouped by width after generation. Wall time includes target verification and reading picks. It excludes drafting, emitting tokens and accepted-prefix repair. |
| `XEN_NEMO_TIERS=1` | Schedule one, two or four BF16 rows per INT4 bin. With `XEN_NEMO_EVENTS=1`, the per-layer histograms at shutdown count bins with one through four live slots. Narrow batches include prompt tails. |
| `XEN_NEMO_ROUTER_ROWS=wide` | Reuse FP32 weights for up to eight prompt rows when the batch exceeds four rows. Use `1` to include two-, three- and four-row batches. |
| `XEN_NEMO_FUSE_GDP=1` | Group the Q, K, V and gate projections in one dispatch for one to four rows under `XEN_NEMO_INT8=1`. Wider batches share the input cast. Requires the original K splits and unsharded projections. |
| `XEN_NEMO_VERIFY_DEVICE=1` | During MTP verification, queue device copies of residuals and split-head inputs using producer events. Requires the shared context used by TP backbone, TP experts or the 1024-token window. Serial, graph and event profiling modes keep host staging. The startup log reports which path ran. |
| `XEN_NEMO_TP_HEAD=1` | Each card holds half the shared vocabulary. Both score the full set of hidden rows, returning one FP32 winner per shard and row. Greedy ties prefer the lower global token ID. Full logits are gathered on demand. Requires device picks. |
| `XEN_NEMO_TP_BACKBONE=1` | Shard large aligned attention, dense and shared expert projections by output row. Keep recurrent and attention state local to the original layer owner. Use `XEN_NEMO_TP_GDP` for fusion on this path. |
| `XEN_NEMO_TP_EXPERTS=1` | By default, shard both matrices of GPU INT4 routed experts and exchange hidden halves before down projection. See `XEN_NEMO_EP` below for whole experts. Always use row tiers on this path. |
| `XEN_NEMO_HOT_MAP=FILE` | Load selected experts from CPU MXFP4 layers on their owning GPU. Each line is a zero-based layer ID and expert ID. Each pair of matrices costs 3.1875 MiB before scratch. **Can change outputs** due to activation and reduction rounding. |
| `XEN_NEMO_HOT_CPU_ACT=1` | With a hot map, use host tanh and final reduction and exchange additional intermediate activations. Compare greedy output with the host-only reference. |
| `XEN_NEMO_DRAFT_IDS=FILE` | Gather an additional MTP-only head on GPU 1. Supply distinct IDs in [0, 262144) and a count divisible by 256 and smaller than the vocabulary. Requires device picks. The target still scores the entire vocabulary. |
| `XEN_NEMO_DRAFT_MARGIN=2` | Stop proposing descendants when the top two draft logits differ by less than the chosen threshold. The proposal is still verified. Zero disables this policy. Requires device picks. |

The fixed-depth MTP path uses the released NextN block. Neither draft switch requires a new trained drafter. The margin applies to the selected vocabulary, so shortlisting can change acceptance and the stopping decision. Compare accepted proposals, committed tokens per step, elapsed time and output IDs.

### Preparing optional inputs

Use a separate representative prompt set for calibration. Keep the same model placement when generating and using a map. `XEN_NEMO_PROFILE=1` writes CPU routing counts to stderr. The helper ignores decode counts. The shortlist helper uses the model's Tekken ranks and favors ASCII code pieces. It never reads benchmark answers.

```bash
python scripts/nemochonk/hot_map.py calibration.stderr --count 64 > hot.txt
python scripts/nemochonk/draft_ids.py "$MODEL" --size 32768 > ids.txt
```

Set `XEN_NEMO_HOT_MAP` or `XEN_NEMO_DRAFT_IDS` to the resulting path for the desired trial. The TP backbone and expert paths require both GPUs in the same Level Zero context. Test transfer correctness before using the backbone. The probe measures synchronous copies including driver overhead. A successful device copy does not identify the physical transport.

```bash
icpx -O2 -std=c++20 -fsycl scripts/nemochonk/probe_links.cpp -o probe_links
ONEAPI_DEVICE_SELECTOR=level_zero:0,1 ./probe_links
```

Check the printed device names against the intended pair. Run the offline MTP rollback jobs and the `nemochonk-` CTest cases before using a candidate. Run speed measurements with host and event profiling disabled.

### Testing the three optional paths together

Use the same INT8 target and `int8-v4` KV for both arms. Keep `--graphs 0`, the model directory, draft settings, context and inputs fixed. No new weights are needed. These switches affect the native CLI and server. Set them before running `--plan` too.

```bash
export XEN_NEMO_INT8=1 XEN_NEMO_KV=int8-v4 XEN_NEMO_TP_BACKBONE=1 XEN_NEMO_TP_EXPERTS=1
export XEN_NEMO_TP_GDP=1 XEN_NEMO_EP=1 XEN_NEMO_ATTN_HEADS=auto
```

* `XEN_NEMO_TP_GDP=1` shares one activation cast, one peer input copy and one return copy across Q, K, V and gate. Each rank fuses the four INT8 projections for one to four rows. Wider batches keep separate GEMMs. The original K-splits preserve the reduction order. The extra scratch is 18 MiB per card. Requires INT8 and the TP backbone.
* `XEN_NEMO_EP=1` changes the layout used by `XEN_NEMO_TP_EXPERTS=1`. In each GPU expert layer, IDs 0–255 run both projections on the owner and 256–511 on its peer. Only the latent rows, route IDs and a full set of result slots cross devices. The owner selects the correct slot for each route and accumulates in the original order. This avoids the hidden activation exchange. The extra scratch is about 66 MiB per card for 24 GPU layers. Uneven routing can reduce utilisation.
* `XEN_NEMO_ATTN_HEADS=auto` shares packed KV reads across two heads before indexed attention starts. For indexed attention, one or two query rows use four heads per work group and larger batches use all 16. Each head keeps independent scores, normalisation and outputs. Use `2` for fixed pairs or `1` for the single-head default. This applies to `int8-v4` including the MTP layer. FP16 keeps its existing kernel.

For the server, set `--kv int8-v4` explicitly. Unset the three switches in the second export for the control. Enable them individually before combining them. Compare the emitted token files against the control and check the rollback results from the same `bench_jobs.py --mtp` input. The `nemochonk-kv` GPU test compares paired and adaptive outputs with single-head outputs without a checkpoint. Use the real-model `nemochonk-prefix` test above for cache restoration.

### Wider prefill and CPU overlap

The following experiments are independent and off by default. Set the environment before loading the model and before running `--plan`. Use the same weights, routing policy, MTP settings and attention mode in every comparison.

| Switch | Behavior |
| --- | --- |
| `XEN_NEMO_BATCH=64` | Physical rows per stage, 1–1,024, default 32. Above 32, each in-order queue shares transient buffers across layers. KV, recurrence, snapshot state and the two stages remain independent. Set the outer window at least as large as the batch and larger for overlap. |
| `XEN_NEMO_OVERLAP_EP=1` | With whole experts, route the incoming residual before attention. Each pipeline stage runs INT4 experts on a dedicated pair of queues and waits for their ordered reduction before routed normalization. Applies during prefill and decode. Serial and detailed profiling modes keep the original schedule. |
| `XEN_NEMO_DIRECT_EP=1` | For whole experts (`XEN_NEMO_EP=1` with `XEN_NEMO_TP_EXPERTS=1`), dispatch one INT4 projection tile per route and output tile on 1–4 decode rows. This skips bin formation on both ranks, trading reuse on repeated IDs for smaller accumulators. Prefill, bin statistics and detailed event profiling keep grouped execution. |
| `XEN_NEMO_BIN_ROWS=8` | Up to 4 (default), 8, 16 or 32 routes to the same GPU expert share packed INT4 loads with BF16 activations. Above 128 prompt rows, each GPU builds compact bins using one work group per expert. The 32-route kernel shares loads across up to four DPAS passes. Small groups use smaller tiles. Batches of at most four rows keep the original width. |
| `XEN_NEMO_BIN_STATS=1` | Print counts of bins by number of live routes on shutdown. Each GPU expert layer prints narrow and wide histograms. Use this in a diagnostic pass, then unset for timing. |
| `XEN_NEMO_FUSE_STREAMS=1` | Read the updated attention residual streams for the FFN in the same kernel that writes them. Keeps the original RMS normalization. |
| `XEN_NEMO_HOST_WORKER=1` | Use a persistent CPU submitter per stage with host experts. Start waiting for route data before submitting attention. Join before merging the expert result. Host NextN shares the second stage worker. The hot CPU activation path remains synchronous. |

Try 64 and 128 physical rows separately before increasing expert bin width. At the preferred width, compare each remaining switch individually. Disable prefix reuse for cold prompt timings. Recheck free memory per card and process swap, greedy tokens, full-logit checks, speculative rollback and cached continuations. A larger bin only saves weight reads when multiple routes select the same expert.

The optional `nemochonk-experts` CTest uses the first complete INT4 expert pair in `XEN_NEMO_TEST_MODEL` with two visible GPUs. It checks the four bin widths in single-card, projection-sharded and whole-expert layouts against a four-row bin reference. The `nemochonk-prefix` test also needs `XEN_NEMO_TEST_MTP`. Run the tests serially on otherwise idle cards.

The same test compares direct and grouped whole-expert output for one through four rows with repeated, distinct and peer-only routes. For timings, run `XEN_NEMO_EXPERT_BENCH=1 ctest --test-dir build -R '^nemochonk-experts$' -V` with the model path set. Each `expert_us PATTERN ROWS MODE US` line gives the average microseconds per step over 32 queued calls, including the final drain. The test alternates order across seven pairs using the same weights, inputs and IDs. These are hot, synthetic routes through one real layer. Use the offline runner to measure full-model verification.

### Prompt pipeline and arithmetic experiments

Keep the physical batch distinct from the scheduler window. For the offline runner try

```bash
export XEN_NEMO_BATCH=128 XEN_NEMO_CHUNK=1024
```

For the server pass `--prefill-chunk 1024`. An explicit chunk takes precedence over the environment. Valid windows are 128 (default), 1,024 and 4,096. With the settings above, the first GPU can prepare the next of eight physical batches while the second finishes the current one. A copy-completion event protects each alternating device buffer. The driver selects the transfer path. A single wide batch can use one direct handoff. Serial mode and detailed event profiling retain host staging.

For four physical batches per 4,096-token window try the following with a fresh process. Use `--prefill-chunk 4096` for the server. Include the same environment when checking `--plan`. Dense projections dispatch a grid of 64-row tiles for supported wide shapes. The sparse attention indexer handles at most 128 queries at a time to bound temporary storage. KV and GDP state span the full prompt.

```bash
export XEN_NEMO_BATCH=1024 XEN_NEMO_CHUNK=4096 XEN_NEMO_BIN_ROWS=32
```

Compare `XEN_NEMO_BIN_ROWS=8` at the same batch size. To isolate the cost of peer copies, also try a contiguous split with `XEN_NEMO_TP_BACKBONE=0 XEN_NEMO_TP_EXPERTS=0 XEN_NEMO_TP_GDP=0 XEN_NEMO_EP=0 XEN_NEMO_OVERLAP_EP=0 XEN_NEMO_FUSE_GDP=1`. Keep the output head setting fixed. This changes placement for both prefill and decode. Check each phase separately.

`XEN_NEMO_STAGE=1` stages the selected MXFP4 experts from host-backed target layers for every prefill batch, including small tails. The host reads router IDs and schedules uploads. Both projections, activation and reduction run on the GPU. Each active stage shares two 16-expert buffers and a scratch area for waves of up to 1,024 hidden rows. At 1,024 prompt rows this adds about 148 MiB per active card and 204 MiB of host USM across both cards. Each transfer packs the selected matrices and route list into one reusable host buffer before upload. Weights move again each batch. Unset `XEN_NEMO_HOT_MAP` first. Decode, verification and MTP keep their existing expert placement. GPU and CPU arithmetic can differ enough to change the next token. Check logits and transfer volume before considering this option.

The following independent arithmetic switches apply only to target prompt batches of five or more rows. Leave them unset for the control. They can change logits, routing and generated text. Small tails, decode, MTP drafts and verification retain the previous kernels. A different prompt split or cached prefix can therefore change results even for the same token IDs.

| Switch | Prompt operation |
| --- | --- |
| `XEN_NEMO_DENSE_A8=1` | With `XEN_NEMO_INT8=1`, use B-Line W8A8 GEMM for eligible packed INT8 projections. BF16 projections keep their original path. |
| `XEN_NEMO_EXPERT_A8=1` | Group routes by expert, unpack INT4 codes into signed INT8 DPAS operands in registers and quantize activations per 128 values. No checkpoint conversion. |
| `XEN_NEMO_GDP_CHUNK=1` | Solve three ordered updates per token in four-token blocks with a shared causal Gram matrix. Carries FP32 state across partial blocks. |

For a numerical smoke test use offline job mode 5 with a fresh output directory per setting. It saves just the final batched prompt logit vector as 262,144 native FP32 values in `NAME.logits`. For example, use `probe 5 1 5 1000 1001 1002 1003 1004` with the direct runner. Compare the same prompt IDs, physical batch and window against the control. Mode 3 remains a strict single-row parity check for scheduling changes. Use mode 4 with MTP for rollback checks. A matching top token alone does not establish coding quality.

The GPU tests `nemochonk-gdp` and `nemochonk-mtp` cover the chunk solve and slab reuse without weights. `nemochonk-experts` also checks A8 layout agreement using the first prepared expert pair. Set `XEN_NEMO_TEST_MODEL` and `XEN_NEMO_TEST_MTP` for real-model tests.

### Layer-split prompts and TP2 decoding

Enable these options before loading the model. Start the offline runner or use `--plan` with the same settings and `--prefill-chunk 4096 --kv int8-v4 --graphs 0`. Leave `XEN_NEMO_SPLIT_PREFILL` unset for the original placement.

```bash
export XEN_NEMO_INT8=1 XEN_NEMO_KV=int8-v4 XEN_NEMO_TP_HEAD=1
export XEN_NEMO_TP_BACKBONE=1 XEN_NEMO_TP_GDP=1 XEN_NEMO_SPLIT_PREFILL=1
export XEN_NEMO_BATCH=1024 XEN_NEMO_CHUNK=4096 XEN_NEMO_BIN_ROWS=8
export XEN_NEMO_TP_EXPERTS=0 XEN_NEMO_EP=0 XEN_NEMO_OVERLAP_EP=0
export XEN_NEMO_FUSE_STREAMS=1 XEN_NEMO_HOST_WORKER=1 XEN_NEMO_VERIFY_DEVICE=1
```

The owner of each layer keeps the second packed output plane locally as well as on its peer. For the 24-block INT8 target, this costs about 0.90 GiB per card before scratch savings. Prompt processing uses both halves locally, including one-row tails. Wide BF16-activation projections use one grid to write the final output columns directly. Decoding and MTP verification use both GPUs for eligible dense projections and the output head. The peer projection workspace covers up to four decode rows. KV, GDP recurrence and prefix snapshots stay with the original layers. The configuration above keeps INT4 experts on the layer owner in both phases.

For distributed experts during **both** phases use `XEN_NEMO_TP_EXPERTS=1 XEN_NEMO_EP=1 XEN_NEMO_OVERLAP_EP=1`. For strictly layer-owned prefill followed by distributed whole-expert decode, additionally set `XEN_NEMO_SWITCH_EP=1`. This experimental switch pairs layers on opposite cards and exchanges the upper 256 experts in place using 16 MiB of temporary space per card. On the 24-block model each transition moves 9.28 GiB in each direction. The first decode step pays for distribution and the next prefill pays for restoration. Further chunks or decode steps in the same phase do not exchange weights again. Measure entire requests, including the next prompt, before choosing this mode. With `XEN_NEMO_PREFILL_TRACE=1`, `expert_exchange` reports direction, bytes per card and wall milliseconds separately from normal prompt copies.

### Keeping staged experts on the GPU

With `XEN_NEMO_STAGE=1`, `XEN_NEMO_STAGE_KEEP=N` reserves space for up to N expert pairs **per host-backed target layer**. The default is zero. Values from 1 to 512 enable the cache. Check the plan and measured free VRAM before increasing it. Each slot takes 3.1875 MiB plus a small shared list of routes per layer. For the 24-block model, 16 slots per layer add about 102 MiB per GPU. The planner includes this in scratch because the cache only accelerates prefill.

The device cache stores immutable MXFP4 weights across requests. The host keeps slot assignments and routing counts. Routing counts decay by one quarter each batch. Existing entries get a retention bonus to reduce churn. Hits run before any replacements. New entries come from the current device slab without another upload. Decode, MTP and prefix-cache behavior are independent of these slots. Keep staging disabled for CPU-reference comparisons because GPU arithmetic can change predictions.

The prompt profiler reports `hits` and `uploads` as distinct expert pairs per layer and physical batch, `hit_routes` as the number of routed assignments served from the cache, and `fills` as new cache entries. `staged_bytes` counts uploaded matrices and route metadata. Local copies that populate the cache add work without increasing host upload bytes. Compare an identical job file with and without retention and verify the saved logits against uncached staging as well as the CPU reference.

### Measure prompt processing independently

Use `profile_prefill.py` on Linux with one offline mode-5 job per line and a new output directory. Each job starts a fresh sequence. Use unique names for warmup and measured repeats. The example shows the job format only. Use a representative long prompt for measurements.

```bash
printf 'probe 5 1 5 1000 1001 1002 1003 1004\n' > prompt.jobs
python3 scripts/nemochonk/profile_prefill.py --binary build/xenithium-nemochonk \
  --model "$MODEL" --jobs prompt.jobs --context 32768 --out prefill-run
```

With `--mtp "$MTP"`, insert a depth from 0 through 3 immediately after mode 5 in every job. The runner times through the first greedy pick, before full logit readback and file I/O. It saves the logits, a combined `profile.log`, raw samples in `samples.json` and a per-job `profile.json`. It enables `XEN_NEMO_PREFILL_TRACE=1` and turns off graphs and detailed kernel events for this run.

* `stages` counts physical batches, CPU expert jobs, host payload bytes and individual expert uploads. `join_ms` is the time the submitting thread waited for CPU results, which may include earlier GPU work. `stage_ms` includes waiting for route IDs, forming worklists and waiting for available staging buffers. The two stages overlap.
* `peer_copies` counts explicit cross-card copy requests from dense projections, GDP, experts and the pipeline handoff. It excludes implicit migration and transfers via host buffers. Normal asynchronous timings are null. In a separate output directory, add `--sync-copies` to wait for dependencies and time each copy to completion. This also drains independent attention and shared FFN work before measuring the remaining CPU wait. Synchronization changes the schedule. Do not use that run for throughput.
* `engine` estimates compute (`ccs`) and copy (`bcs`) activity from deltas of the process's Xe DRM client cycle counters. Sampling uses the first and last observations inside the prompt interval. Missing counters or short intervals can yield null. Busy cycles can include waits and do not measure EU occupancy or link bandwidth.

## Image input

`prepare_vision.py SNAPSHOT OUT` cuts the checkpoint's vision encoder (30 blocks, 2,048 wide, 3.3 GB in BF16) into
`OUT/vision.bin` and `OUT/vision.tsv`. Start the server with `--vision 1` and `XEN_NEMO_VISION=OUT` (default
`<model>/vision`); `--vision-max-pixels` caps an image (one prompt token per 28 x 28 pixels plus one per token row),
`XEN_NEMO_VISION_CARD` picks the card (default 0). The encoder runs on that card with the engine's ViT kernels; its
rows enter the prompt where the chat format puts `[IMG]`, laid out as mistral_common does (a break token after each
token row, an end token after the last).

Checked on 2 x Arc Pro B70 against the reference math of mistral_inference 1.6.0 in FP32 (which agrees with
transformers' `PixtralVisionModel` to cosine 0.999999): mean cosine 0.991 over the 345 tokens of a 644 x 420 image.
A few tokens differ more; the reference differs from itself by more on those when its values are stored as BF16
(mean cosine 0.988), because some patches carry activations near 2e5. The encoder's residual stream is FP32 for
that reason.

