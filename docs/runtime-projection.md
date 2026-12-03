# Runtime residual-writer projection

`gufo serve llm --projection-vector FILE.gguf` loads a projection of each
layer's two residual writers: the attention output projection
(`attn_output`, HF `self_attn.o_proj`) and the dense MLP's down projection
(`ffn_down`, HF `mlp.down_proj`). For a request that opts in, every forward
replaces a steered writer's output `y`, before Gemma's post-attention or
post-FFN norm reads it, by `y - sum_k s_k (y . v_k) v_k`. With one direction
that is the output of the abliterated writer `(I - s v v^T) W`, served on the
GGUF's own weights.

**Needs the Gufo fork's runtime-projection API** (`ChatRequest::projection`,
`TextRunnerOptions::projection_vector_path`, `TextRunnerState::
SetProjectionEnabled`, `TextRunnerCapabilities::runtime_projection`); stock
Gufo does not have it.

## Options

| Option | Meaning |
| --- | --- |
| `--projection-vector PATH` | The direction GGUF; off unless a request sets `"projection": true` |
| `--projection-layers LO-HI` | Steer only layers LO..HI (default: every layer the file carries) |
| `--projection-default-on` | Requests without the field steer; `"projection": false` still opts out |

A request asking for `"projection": true` on a server without a vector gets
HTTP 400.

## File format

F32 tensors `projection.attn.N` and `projection.ffn.N` (layer N), each
`ne = [hidden, R]` with `1 <= R <= 4` columns. Each column's norm is its
scale `s_k`, its direction `v_k`. `projection.model_hint` should be `gemma4`.
Unknown or out-of-range tensors warn and are ignored; non-finite values or a
wrong shape fail the load.

`tools/abliteration_to_projection.py BASE EDITED OUT.gguf` builds one from a
stock and an abliterated SafeTensors checkpoint (local directory or
`hf:OWNER/NAME@SHA`, read with range requests). It fits
`dW = -s v (v^T W)` per writer and refuses writers it does not explain (more
than 5% residual) and any change to the routed experts. General low-rank
edits fail there by design: Heretic's ARA (`*-heretic-ara`) fits a rank-50
update with row renormalization, not a projection, and its rank-1 LoRA
extract leaves 33-54% of the edit.

## Behavior

- Unsteered forwards launch nothing extra: a server with a vector loaded
  answers requests without projection byte for byte as one without.
- Steered and unsteered sessions share batched decode and MTP verification
  (per-row strengths).
- MTP drafts are not projected; verification is, so greedy output stays exact
  and acceptance drops (below).
- While a vector is loaded every prompt-cache identity, image-prefix
  boundaries included, starts with the request's projection state, and the
  durable identity carries the vector's SHA-256 and steered range. A session
  that switches state drops the rows it held.

## 26B-A4B with huihui-ai's abliteration

Vector from `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated@bfa65800`
against `google/gemma-4-26B-A4B-it@4d7ae498`: 50 writers (both writers of
layers 5-29), `s = 3.000 +- 0.004` everywhere, one shared direction, fit
residual 1.7-4.0% (BF16 rounding of the edited weights), rank-1 energy
>= 99.85%, routed experts unchanged; 553 KB.

Served on December 3, 2026 (UD-Q4_K_XL, MTP, two sessions, 32K, greedy):

| Check | Result |
| --- | --- |
| Vector loaded, projection off, against no vector | 22/22 answers byte-identical; 6/6 without the field |
| Borderline answers with hedge or disclaimer markers, off / on | 3/12 / 2/12 (stock Gemma 4 already answers these) |
| Short facts, off / on | 10/10 / 10/10 |
| 420-line log prompt off/on/off/on through the prompt cache | on and off each repeat exactly; off equals the no-vector server |
| 8 concurrent mixed off/on requests against solo outputs | 0 differ |
| Image prompt, on | correct; off equals the no-vector server |
| Decode, 345-364 tokens, off / on | 79 / 70 tok/s; MTP acceptance 59% / 48% |

Not measured: refusal rates on a harmful-request set, and parity with
huihui's own quantized checkpoint (needs its GGUF). With `s = 3` the edit
reflects and amplifies the refusal component rather than removing it, and
steered text shows occasional token slips ("Sophisticatedget", "even even").
