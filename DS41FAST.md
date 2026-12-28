# ds41-fast — 4× DGX Spark (TP4)

Alternative engine: **[knapcio/ds41-fast](https://github.com/knapcio/ds41-fast)**. The community fork **[alessio-ds/ds41-fast](https://github.com/alessio-ds/ds41-fast)**, branch `ablit`, adds an opt-in `ABLIT=1` apply + pack path for this overlay. The stock/default flow is unchanged (`ABLIT=0`).

| | |
|---|---|
| Stock | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `1589ebaad349c28fa53ee02584ff0b48c1728522` (weights identical to `8108c1f4`; only `README.md` differs) |
| Overlay | `wo_b_l10_35_1214.safetensors` from [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) @ `1a12e48df741b3a8033b467319e720c1f51794f0` |
| Overlay SHA-256 | `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431` |
| Edit | `layers.10–35.attn.wo_b` only (`weight` + `scale`, 52 tensors) |

No `torch` or `safetensors` package is needed for the apply step: the fork's `scripts/ablit_overlay.py` uses only the Python standard library. It follows the same **index-remap** scheme as `apply_wo_b_index.py`: hardlink the stock shards into a new view (default `${MODEL_DIR}-ablit`), copy the ~1.1 GB sidecar, and point the 52 `layers.10–35.attn.wo_b` `weight_map` entries at it. The stock checkpoint is never modified; extra disk use is ~1.1 GB. `verify` checks the sidecar SHA-256, shapes/dtypes, that only those 52 tensors differ, and that every stock shard and auxiliary file is byte-identical.

## Apply and pack

```bash
git clone -b ablit https://github.com/alessio-ds/ds41-fast
cd ds41-fast

REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp4"
WORLD=4

# Stock checkpoint (pinned revision):
hf download "$REPO" --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir "$MODEL"

# Gated overlay: accept terms on the HF page, then `hf auth login` (or HF_TOKEN).
# ABLIT=1 builds + verifies the view and packs it.
ABLIT=1 scripts/ablit_pack.sh --model-dir "$MODEL" --pack-dir "$PACK" \
  --world-size "$WORLD"
```

`ABLIT=1` downloads the gated overlay if needed (or use an existing local copy via `ABLIT_OVERLAY=/path/to/wo_b_l10_35_1214.safetensors`), applies and verifies the view, then runs `pack_model_1214.py` and `export_aux_tables_1214.py` against the view. If the overlay download is blocked, it stops before creating a view or pack with a message telling you to accept the terms and authenticate.

Then continue with the engine's docs: distribute the pack and launch (`docs/running.md`), or for four Sparks in a cable ring use `docs/switchless-ring.md`.

### Manual apply and verify

```bash
OVERLAY_DIR="$HOME/.cache/ds41-fast/ablit"
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
  --revision 1a12e48df741b3a8033b467319e720c1f51794f0 \
  --include wo_b_l10_35_1214.safetensors --local-dir "$OVERLAY_DIR"

python3 -B scripts/ablit_overlay.py apply \
  --stock "$MODEL" --dst "${MODEL}-ablit" \
  --overlay "$OVERLAY_DIR/wo_b_l10_35_1214.safetensors"
python3 -B scripts/ablit_overlay.py verify \
  --stock "$MODEL" --dst "${MODEL}-ablit"
```

## Notes

- Do **not** write the stock checkpoint in place; `ABLIT=1` and `ablit_overlay.py` refuse that.
- Keep the view and stock on the same filesystem so shards can be hardlinked.
- Do not use the 1017 sidecar; the pinned SHA-256 check rejects it.
- **Not yet measured on ds41-fast by this fork.** Drowzeys' 32/32 refusal and 22/22 cyber numbers were measured on Mia's 4× `dsgb10` recipe. Measure refusal, cyber, speed, needle, and concurrency on your own ds41-fast build before relying on it.
- Credits: **knapcio** for ds41-fast; **alessio-ds** for the `ABLIT=1` fork; **drowzeys** for this overlay.
