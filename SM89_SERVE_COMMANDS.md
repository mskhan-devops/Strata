# Serving your sm_89 (RTX 4050 Laptop) build — command reference

Built from `/home/mskhan/Strata-Test/Strata` at commit `ead3842d1`, engine version **0.1.75.2**.

| What | Path |
|---|---|
| Engine binary (q4_lite geometry, sm_89) | `$PI_SCRATCH_DIR/build-sm89-q4lite/strata` |
| Vision encoder (sm_89) | `$PI_SCRATCH_DIR/build-vision-sm89/bin/strata-vision` |
| CUDA toolkit used | `/home/mskhan/cuda-local/usr/local/cuda-12.8` |

> **Scratch files are deleted when this session ends.** Copy them somewhere permanent first:
> ```sh
> mkdir -p ~/sm89-build && cp "$PI_SCRATCH_DIR/build-sm89-q4lite/strata" ~/sm89-build/ \
>   && cp "$PI_SCRATCH_DIR/build-vision-sm89/bin/strata-vision" ~/sm89-build/
> ```

---

## 0. Environment — set this in every shell first

```sh
export STRATA=/home/mskhan/sm89-build          # or wherever you copied the binaries
export LD_LIBRARY_PATH=/home/mskhan/cuda-local/usr/local/cuda-12.8/lib64
```

Verify before anything else:

```sh
$STRATA/strata --version        # -> strata 0.1.75.2
$STRATA/strata --geometry       # -> q4_lite   (MUST say q4_lite for this model)
cuobjdump --list-elf $STRATA/strata | grep -o 'sm_[0-9]*' | sort -u    # -> sm_89
```

If `--geometry` says `flash_next`, you have the wrong binary — that build fails on this model with
`native experts: expert geometry is not whole blocks`.

---

## 1. Model paths (yours, confirmed present)

```sh
PACK=/home/mskhan/Documents/Strata/packs/qwen4-35b-a3b-ud-iq3_xxs
M=/home/mskhan/Documents/Strata/models/qwen4-35b-a3b

TRUNK=$M/trunk40-UD-IQ3_XXS.gguf                                  # 16 GB, the experts + dense trunk
PLE=$M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf               # the PLE table (required)
PROFILE=$M/expert-profile-40x256.bin                              # expert placement profile
MMPROJ=$M/mmproj-BF16.gguf                                        # vision tower
```

---

## 2. Prerequisite: free the GPU

Your existing server holds **5.1 GB of your 6 GB card**. Nothing below will load until that is back.

```sh
strata launch --status          # see what is running
strata launch --stop            # stop it
nvidia-smi --query-gpu=memory.free,memory.used --format=csv    # want >5000 MiB free
```

---

## 3. Scenario A — direct serve (simplest, no Python server)

The engine's `--serve` mode speaks the request protocol on stdin/stdout. Good for a smoke test.

```sh
$STRATA/strata --serve \
  --pack $PACK \
  --native $TRUNK \
  --native-dense-gguf $TRUNK \
  --ple-gguf $PLE \
  --expert-profile $PROFILE \
  --expert-cache auto \
  --prefill 4096 \
  --vram-reserve-mib 512 \
  --kv int8 \
  --spec 2 \
  --max-context 4096 \
  --kv-resident 8192
```

**Every flag here is load-bearing for a native IQ pack.** Drop one and you get an error:

| Flag | Why it is required / what happens without it |
|---|---|
| `--serve` | Runs the request loop instead of one-shot generation. |
| `--pack DIR` | The prepared pack (dense.bin, native_experts.txt, tokenizer). |
| `--native SHARD` | Native IQ experts. Without: *"it needs --native SHARD1"*. |
| `--ple-gguf FILE` | The PLE table. Without: *"--ple-gguf is required"*. |
| `--spec N` (N≥2) | MTP drafter verify window. Native packs demand `T >= 2`. |
| `--prefill CHUNK` | Batched prompt processing; native packs require it. |
| `--expert-profile` | Expert placement. Without it the engine still loads but places experts worse. |

---

## 4. Scenario B — full HTTP API server (OpenAI + Anthropic endpoints)

This is what you want for real use. `serve/server.py` spawns the engine and exposes REST.

### 4.1 Write the config

```sh
cat > ~/sm89-build/my-model.json <<'JSON'
{
  "exe": "/home/mskhan/sm89-build/strata",
  "args": [
    "--pack", "/home/mskhan/Documents/Strata/packs/qwen4-35b-a3b-ud-iq3_xxs",
    "--native", "/home/mskhan/Documents/Strata/models/qwen4-35b-a3b/trunk40-UD-IQ3_XXS.gguf",
    "--native-dense-gguf", "/home/mskhan/Documents/Strata/models/qwen4-35b-a3b/trunk40-UD-IQ3_XXS.gguf",
    "--ple-gguf", "/home/mskhan/Documents/Strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile", "/home/mskhan/Documents/Strata/models/qwen4-35b-a3b/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--prefill", "4096",
    "--vram-reserve-mib", "512",
    "--kv", "int8",
    "--spec", "2",
    "--max-context", "8192",
    "--kv-resident", "8192"
  ],
  "cwd": "/home/mskhan/sm89-build",
  "tokenizer": "/home/mskhan/Documents/Strata/packs/qwen4-35b-a3b-ud-iq3_xxs/tokenizer",
  "model_name": "qwen4-35b-a3b-sm89",
  "arch": "qwen4exp_q4_lite",
  "lib_dirs": ["/home/mskhan/cuda-local/usr/local/cuda-12.8/lib64"],
  "log": "/home/mskhan/sm89-build/engine.log"
}
JSON
```

`"exe"` must be an **absolute** path. `"arch": "qwen4exp_q4_lite"` matches the q4_lite geometry — this is what tells
the server which model family to drive.

### 4.2 Start it

```sh
cd /home/mskhan/Strata-Test/Strata/terminal
python3 -m serve.server --engine strata \
  --config /home/mskhan/sm89-build/my-model.json \
  --host 127.0.0.1 --port 8090
```

Use a port other than 8081 — that is your existing server's.

### 4.3 Talk to it

```sh
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/v1/models

curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-sm89","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Endpoints available: `POST /v1/chat/completions`, `POST /v1/messages` (Anthropic), `GET /v1/models`, `GET /models`,
`GET /props`, `GET /slots`, `GET /health`, `GET /mcp`. One sequence at a time behind a FIFO.

---

## 5. Scenario C — with vision (images)

Add the mmproj and point the server at your sm_89 encoder.

Append to the config's `"args"`:
```json
"--vision"
```

And add a `"vision"` section:
```json
"vision": {
  "exe": "/home/mskhan/sm89-build/strata-vision",
  "mmproj": "/home/mskhan/Documents/Strata/models/qwen4-35b-a3b/mmproj-BF16.gguf",
  "threads": 6,
  "max_tokens": 300
}
```

The encoder is invoked as:
```sh
$STRATA/strata-vision --mmproj $MMPROJ --model $TRUNK --gpu --threads 6 --max-tokens 300
```

---

## 6. Scenario D — squeezing into 6 GB (your card's real constraint)

Your card has **6141 MiB total**. The model is a 16 GB trunk with experts streamed from disk, so VRAM only holds the
expert cache + KV + activations. If it still OOMs (`native dense upload ...: out of memory`), tighten in this order:

| Change | Flag | Effect |
|---|---|---|
| Smaller context | `--max-context 2048` | Halves KV/state capacity. First thing to try. |
| Cheaper KV | `--kv q4_0` | ~half of int8's memory, slightly lower precision. |
| Hybrid KV | `--kv k8v4` | INT8 K + rotated Q4_0 V; 816 B/cell vs int8's 1,056. |
| Stream KV to RAM | `--kv-resident 20480` | Keeps only N cells in VRAM, rest in pinned RAM. Min is 20480. |
| Fewer expert slots | `--expert-cache 8` | Instead of `auto`; each slot is a resident expert blob. |
| Reserve less | `--vram-reserve-mib 256` | Leaves more for weights; risks stalls. |
| Experts in RAM | `--resident-experts` | Low-RAM mode: `--mmap-experts --resident-cpu-experts`. Trades RAM for VRAM. You have 23 GB RAM, so this is viable. |

Tightest variant that should fit a 6 GB card:
```sh
$STRATA/strata --serve \
  --pack $PACK --native $TRUNK --native-dense-gguf $TRUNK \
  --ple-gguf $PLE --expert-profile $PROFILE \
  --expert-cache 8 --prefill 2048 --vram-reserve-mib 256 \
  --kv q4_0 --spec 2 --max-context 2048 --resident-experts
```

---

## 7. Scenario E — one-shot generation (no server)

Needs pre-tokenized token IDs; this build has no tokenizer of its own.

```sh
$STRATA/strata \
  --pack $PACK --native $TRUNK --ple-gguf $PLE \
  --prefill 4096 --spec 2 \
  --tokens "1,2,3,4,5"
```

---

## 8. Useful diagnostics

```sh
$STRATA/strata --families                 # -> qwen4exp qwen35moe hy_v4_flash
nvidia-smi                                # VRAM and processes
tail -f ~/sm89-build/engine.log           # the server's engine log
```

The startup line tells you the tuning applied:
`strata: sm_89 (Ada): 17 speed switches on by default ... ADAPT_FETCH is on because this card has 16 GiB of memory or less`

Environment overrides worth knowing:
- `STRATA_SM89_PERF=0` — turn off the 17 Ada speed switches
- `STRATA_ADAPT_FETCH=0` — make output bit-for-bit reproducible (slower)
- `STRATA_NO_TQ_KERNELS=1` — use ggml-cpu's trellis rows instead of Strata's own

---

## 9. Rebuilding from source (if you need to change something)

```sh
cd /home/mskhan/Strata-Test/Strata
export CUDA_HOME=/home/mskhan/cuda-local/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# Engine — q4_lite geometry is REQUIRED for Qwen4-35B-A3B
cmake -G Ninja -S engine -B build-sm89-q4lite \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_EXPERIMENTAL_SM60=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual" \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME
cmake --build build-sm89-q4lite --target strata -j 6

# Vision encoder — same arch list as the engine
cmake -G Ninja -S terminal/tools/vision -B build-vision-sm89 \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual" \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME
cmake --build build-vision-sm89 --target strata-vision -j 4
```

Available geometries: `flash_next` (default), `q4_lite`, `q4_mid`, `q4_big`, `q4_deep`.
Arch list for other cards: `75` = RTX 20, `86` = RTX 30/3090, `89` = RTX 40, `120` = RTX 50.

---

## 10. Complete build commands (everything used to produce these binaries)

This is the full, exact set of commands that built the two binaries in `~/sm89-build`.
Everything below succeeded on this machine; nothing here was a failed attempt.

### Prerequisites (already present on this machine — no action needed)

- CUDA toolkit 12.8 at `/home/mskhan/cuda-local/usr/local/cuda-12.8` (nvcc 12.8.93).
  The system `/usr/bin/nvcc` is a wrapper for 12.0 and was NOT used.
- Ninja, CMake 4.5.1, g++ 13.3.0 — all already installed.
- No third-party downloads: the engine's `third_party/` sources are in the repo.

### Step 0 — environment (once per shell)

```sh
cd /home/mskhan/Strata-Test/Strata
export CUDA_HOME=/home/mskhan/cuda-local/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version   # sanity check: should print 12.8
```

### Step 1 — engine binary (`strata`, 192/192 targets, ~132 MB)

Configure (the `q4_lite` geometry is REQUIRED for Qwen4-35B-A3B; the default
`flash_next` fails on this model with "expert geometry is not whole blocks"):

```sh
cmake -G Ninja -S engine -B build-sm89-q4lite \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_EXPERIMENTAL_SM60=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual" \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME
```

Build:

```sh
cmake --build build-sm89-q4lite --target strata -j 6
# Result: [192/192] Linking CXX executable strata
```

What each flag does:

| Flag | Why |
|---|---|
| `-DCMAKE_BUILD_TYPE=Release` | Optimized build. |
| `-DSTRATA_ENABLE_CUDA=ON` | Build the CUDA backend (this is what makes it a GPU engine). |
| `-DSTRATA_BUILD_TESTS=OFF` | Skip test binaries — not needed for serving. |
| `-DSTRATA_GEOMETRY=q4_lite` | Expert-block shape that matches Qwen4-35B-A3B's pack. |
| `-DSTRATA_EXPERIMENTAL_SM60=OFF` | No Maxwell/Pascal support needed. |
| `-DSTRATA_NATIVE_EXPERTS=ON` | Strata's own expert kernels instead of llama.cpp's. |
| `-DSTRATA_PORTABLE=ON` | AVX2 baseline so the binary runs on any x86-64 PC. |
| `-DSTRATA_Q6K_EXPERTS=ON` | Q6_K expert quant support (used by some packs). |
| `-DSTRATA_BUILD_HY4_FLASH=ON` | HY4 Flash model family support. |
| `"-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual"` | Only your RTX 4050 Laptop (sm_89). The release build ships `75;86;89;120`; a local build only needs your card, which keeps the binary smaller and compiles faster. |
| `-DCMAKE_CUDA_COMPILER=...` / `-DCUDAToolkit_ROOT=...` | Point at CUDA 12.8, not the system 12.0 wrapper. |

### Step 2 — vision encoder (`strata-vision`, 18/18 targets, ~828 KB)

Configure:

```sh
cmake -G Ninja -S terminal/tools/vision -B build-vision-sm89 \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual" \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME
```

Build:

```sh
cmake --build build-vision-sm89 --target strata-vision -j 4
# Result: [18/18] Linking CXX executable bin/strata-vision
```

Notes:
- `STRATA_VISION_CUDA=ON` enables the GPU tower (cuBLAS). The CPU kernels pick their
  tier at run time, so no AVX flag is needed.
- `STRATA_PORTABLE=OFF` — this binary only ever runs on your machine.
- Same `89-real;89-virtual` arch list as the engine.

### Step 3 — install to a permanent location

The build directories live in the session scratch directory and are deleted when the
session ends. Copy the two binaries out:

```sh
mkdir -p ~/sm89-build
cp "$PI_SCRATCH_DIR/build-sm89-q4lite/strata" ~/sm89-build/
cp "$PI_SCRATCH_DIR/build-vision-sm89/bin/strata-vision" ~/sm89-build/
chmod +x ~/sm89-build/strata ~/sm89-build/strata-vision
```

### Step 4 — verify the binaries

```sh
~/sm89-build/strata --geometry     # -> q4_lite
cuobjdump --list-elf ~/sm89-build/strata | grep -c sm_89   # > 0, and no other arch appears
~/sm89-build/strata --help | head -5
```

### Rebuild reference for other GPUs

If you ever rebuild for a different card, change only the arch list:

| Card | Arch flag |
|---|---|
| RTX 20xx | `-DCMAKE_CUDA_ARCHITECTURES=75-real;75-virtual` |
| RTX 30xx / 3090 | `-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual` |
| RTX 40xx (yours) | `-DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual` |
| RTX 50xx | `-DCMAKE_CUDA_ARCHITECTURES=120-real;120-virtual` |

The geometry choice (`q4_lite`) depends on the model pack, not the GPU — keep it as-is
for Qwen4-35B-A3B.
