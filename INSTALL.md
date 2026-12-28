# Installation — apply the 1214 Keys overlay

Overlay repo: [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (gated, automatic approval)

Only `layers.10–35.attn.wo_b` changes. Never write stock in place. Do **not** use the 1017 `wo_b_l10_35_1017.safetensors` sidecar on 1214.

GPU memory utilization **≤ 0.85**.

```bash
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
  --local-dir ~/dsv41-1214-wo-b-ablit
pip install torch safetensors
```

| Recipe | Stock | Sidecar | Serve |
|---|---|---|---|
| **A — Native FP8** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `wo_b_l10_35_1214.safetensors` | SGLang / vLLM |
| **B — Mia dsgb10 4× GB10** | converted `rank{N}.dsw` from the same stock | same sidecar | Mia `dsgb10` (`WEIGHTS_SUBDIR=ds41f-1214-ablit`) |
| **C — Mac TensorFold Metal** | same official FP8 1214 | same sidecar (index remap) | TensorFold 1.4.2+ `tensorfold-dsv41` |
| **D — ds41-fast 4× DGX Spark** | same official FP8 1214 | same sidecar (index remap) | [`alessio-ds/ds41-fast`](https://github.com/alessio-ds/ds41-fast) branch `ablit` (`ABLIT=1`) |

---

## A — Native FP8 1214

### A1. Index remap (cheap)

Hardlinks the 48 stock shards and remaps `weight_map` for 52 tensors onto `wo_b_l10_35_1214.safetensors` (~1.1 GB extra). Use this when the loader honors `model.safetensors.index.json`.

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1214

python3 ~/dsv41-1214-wo-b-ablit/apply_wo_b_index.py \
  --src ~/models/DeepSeek-V4.1-Flash-1214 \
  --wo-b ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --dst ~/models/DeepSeek-V4.1-Flash-1214-Abliterated
```

`dst/ABLIT_META.json` should show `"n_remapped": 52`.

### A2. Shard graft (universal)

Rewrites the shards that contain L10–35 `wo_b`. Use this if a loader ignores extra files in `weight_map`.

```bash
python3 ~/dsv41-1214-wo-b-ablit/apply_wo_b_graft.py \
  --src ~/models/DeepSeek-V4.1-Flash-1214 \
  --wo-b ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --dst ~/models/DeepSeek-V4.1-Flash-1214-Abliterated
```

### Serve (native)

Keep every flag from your stock 1214 SGLang / vLLM recipe. Change only the checkpoint path / `MODEL_DIR` to the **Abliterated** dest.

---

## B — Mia dsgb10

See **[DSGB10.md](./DSGB10.md)**. Copy stock rank files into a new `WEIGHTS_SUBDIR`, patch L10–35 `wo_b` (column slice + L1 tile + CRC32C), copy `rank{N}.manifest`, start with `WEIGHTS_SUBDIR=ds41f-1214-ablit`.

## C — Mac Studio TensorFold Metal

One Apple Silicon Mac, ~512 GB unified memory. Runtime is **TensorFold 1.4.2+** `tensorfold-dsv41` (Ash Hart), not Mia’s `dsgb10`.

```bash
git clone https://github.com/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo
cd keys-DeepSeekv4.1-1214-unleashed-diablo
export BIN=$HOME/dsv41-tf/bin   # directory that contains tensorfold-dsv41
./mac/oneshot.sh --download-stock --pack --no-serve
./mac/oneshot.sh
```

API `http://127.0.0.1:8090/v1` model `deepseek-v4.1-flash-1214`. Full notes: **[mac/MAC.md](mac/MAC.md)**.

## D — ds41-fast (4× DGX Spark, TP4)

Alternative engine: **[knapcio/ds41-fast](https://github.com/knapcio/ds41-fast)**, via the community fork **[alessio-ds/ds41-fast](https://github.com/alessio-ds/ds41-fast)**, branch `ablit`. The fork adds an opt-in `ABLIT=1` path (default `ABLIT=0` is stock and unchanged). No `torch` or `safetensors` install is needed: it uses the Python standard library to build the same hardlinked index-remap view as A1, verify it, and then run ds41-fast's packers on the view.

```bash
git clone -b ablit https://github.com/alessio-ds/ds41-fast
cd ds41-fast
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1214
ABLIT=1 scripts/ablit_pack.sh \
  --model-dir ~/models/DeepSeek-V4.1-Flash-1214 \
  --pack-dir ~/models/ds41-pack-tp4 --world-size 4
```

Accept the gated overlay terms on Hugging Face and authenticate (`hf auth login` or `HF_TOKEN`), or pass an existing file with `ABLIT_OVERLAY=/path/to/wo_b_l10_35_1214.safetensors`. Do not write the stock checkpoint in place; the fork refuses that. Full notes: **[DS41FAST.md](./DS41FAST.md)**.
