# From Attention Is All You Need to SIYAQ

SIYAQ implements the encoder–decoder computation with explicit PyTorch operations. This guide explains the path from token IDs to next-token logits, then separates architectural fidelity from the smaller experiment actually trained. The executable companion is [notebook 03](../../../notebooks/03_transformer.ipynb); all classes below live in [transformer.py](../../../src/models/transformer.py).

The reference is Vaswani et al., [Attention Is All You Need, sections 3 and 5](https://arxiv.org/abs/1706.03762). Figures 1 and 2 below are cropped directly from the original paper, with their captions intact; see [source, permission and extraction provenance](../../../notebooks/assets/paper/README.md). The residual and inference diagrams are separately authored SIYAQ schematics. None are measurements of learned SIYAQ alignments.

## 1. The full path

![Original Figure 1: Transformer model architecture](../../../notebooks/assets/paper/figure-1-transformer.png)

Figure 1, Vaswani et al. (2017), [arXiv v7, page 3](https://arxiv.org/pdf/1706.03762v7). Read the original boxes against this implementation map:

| Original diagram label | SIYAQ implementation | Interpretation |
| --- | --- | --- |
| Input / Output Embedding | `Encoder.word_embedding`, `Decoder.word_embedding` | Separate trainable lookups, scaled by the square root of width |
| Positional Encoding | `SinusoidalPositionalEncoding` | Fixed sine/cosine table added to token vectors |
| Encoder Multi-Head Attention | `EncoderBlock.attention` | Q/K/V all come from the source |
| Masked Multi-Head Attention | `DecoderBlock.self_attention` | Blocks future target positions and PAD |
| Decoder middle Multi-Head Attention | `DecoderBlock.cross_attention` | Q from decoder; K/V from encoder memory |
| Add & Norm | `norm1`, `norm2`, `norm3` around residual sums | Post-norm with dropout on the sublayer branch |
| Feed Forward | Each block's `feed_forward` | Position-wise Linear → ReLU → Linear |
| N× | `Encoder.layers`, `Decoder.layers` | Three repeats in our saved configuration rather than six |
| Linear / Softmax | `Decoder.fc_out` / cross entropy or argmax downstream | Model returns raw logits; cross entropy includes log-softmax, and greedy argmax needs no separate softmax |

English IDs enter an encoder that can attend across the whole non-padding source. Its output is a sequence of contextual vectors called memory. The decoder uses an Arabic prefix, attends only to its past and current input positions, and reads that English memory through cross-attention. A final linear layer produces scores over the vocabulary at every decoder position.

During training, the prefix is supplied by shifting the reference Arabic once. During inference, it consists only of BOS and the model's own earlier predictions. This difference explains why teacher-forced token accuracy can improve while generated sentences remain poor.

| Stage | Configured shape | Code owner |
| --- | --- | --- |
| English / Arabic input IDs | `[B,S]` / `[B,T]` | `collate_translation` in [dataset.py](../../../src/data/dataset.py) |
| Token features + positions | `[B,L,256]` | `Encoder`, `Decoder`, `SinusoidalPositionalEncoding` |
| Q, K, V after head split | `[B,8,L,32]` | `SelfAttention` |
| Self-attention scores | `[B,8,L,L]` | `SelfAttention.forward` |
| Cross-attention scores | `[B,8,T,S]` | `DecoderBlock.cross_attention` |
| Encoder memory | `[B,S,256]` | `Transformer.encode` |
| Vocabulary logits | `[B,T,32000]` | `Decoder.fc_out`, `Transformer.decode` |

`B` is batch size, `S` is padded source length, `T` is shifted target length and `L` denotes the length of the relevant sequence. Lengths vary by batch; they are not always 256.

## 2. Embeddings and positions

An embedding lookup maps each integer ID to a trainable vector. Both stacks multiply it by `sqrt(d_model)`, add sinusoidal positions and apply dropout. Position `p` and feature index `i` use:

```text
PE(p, 2i)   = sin(p / 10000^(2i/d_model))
PE(p, 2i+1) = cos(p / 10000^(2i/d_model))
```

`SinusoidalPositionalEncoding` registers this table as a buffer, so it travels with the model without being optimized. The current capacity is 256; exceeding it raises an error rather than cutting the sentence. Notebook 03 plots the actual table and illustrates how different dimensions vary at different frequencies.

Sharing a BPE vocabulary does not mean sharing weights. SIYAQ has separate source and target embedding matrices and a separate vocabulary projection.

## 3. Attention without a packaged attention layer

![Original Figure 2: attention operations and heads](../../../notebooks/assets/paper/figure-2-attention.png)

Figure 2, Vaswani et al. (2017), [arXiv v7, page 4](https://arxiv.org/pdf/1706.03762v7). In the left panel, the lower MatMul is `queries @ keys.transpose(-2,-1)`, Scale divides by `sqrt(head_dim)`, Mask is `masked_fill`, SoftMax is `torch.softmax`, and the upper MatMul combines weights with values. In the right panel, the three input Linear boxes are our Q/K/V projections; head reshaping implements parallel heads, `transpose(...).reshape(...)` performs Concat, and `fc_out` is the final Linear.

`SelfAttention` is also used for cross-attention despite its name. Three bias-free linear projections compute Q, K and V over the full model width. Reshaping and transposing split that width into heads; this is not a separate shared projection applied to each pre-sliced head.

```text
Q = query @ W_Q                 K = keys @ W_K
V = values @ W_V                d_head = d_model / heads
scores = Q @ transpose(K) / sqrt(d_head)
weights = softmax(masked_scores, over key positions)
heads_out = dropout(weights) @ V
output = concat(heads_out) @ W_O + b_O
```

The scale keeps large dot products from making softmax unnecessarily sharp as head width grows. Softmax is taken over keys: each query distributes attention across the available key positions. The value vectors are then combined with those weights.

SIYAQ explicitly builds this score tensor with matrix multiplication; it does not call `nn.MultiheadAttention` or a fused scaled-dot-product-attention API. Attention therefore has a quadratic sequence-length cost. The notebook checks that a manual reconstruction matches the class output with dropout disabled. Its random-weight heatmaps demonstrate computation, not learned translation alignment.

The implementation also handles fully masked rows: their weights become zero rather than undefined softmax values. The final output projection still has a bias, so this does not imply a mathematically zero final output vector.

## 4. Three attention uses, three information boundaries

| Attention site | Queries | Keys and values | Blocked keys |
| --- | --- | --- | --- |
| Encoder self-attention | English features | English features | Source PAD |
| Decoder self-attention | Arabic prefix features | Arabic prefix features | Target PAD and future positions |
| Decoder cross-attention | Decoder features | Encoder memory | Source PAD |

All Boolean masks mean **True = blocked**. Source padding broadcasts from `[B,1,1,S]` across heads and queries. Decoder padding is combined with an upper-triangular causal mask into `[B,1,T,T]`.

For a target `[BOS, a, b, EOS]`, the collator gives decoder inputs `[BOS, a, b]` and labels `[a, b, EOS]`. Position zero may read BOS but must not read `a` from position one. The causal mask and the shift together prevent access to the answer. Notebook 03 perturbs later tokens and checks that earlier logits remain unchanged in eval mode.

`DecoderBlock.forward` calls cross-attention with `(enc_out, enc_out, x, src_mask)`: values and keys come from English, queries from Arabic. This is the connection through which the source can influence generated output. A structurally correct connection does not prove that the trained model uses it effectively; source-conditioning diagnosis remains unfinished.

## 5. Residual paths, normalization and the FFN

![Post-norm residual sublayer](../../../notebooks/assets/post-norm-residual.png)

Each sublayer is wrapped as `LayerNorm(x + Dropout(Sublayer(x)))`. This is **post-norm**: normalization follows the addition. The residual branch preserves a direct route for token features and gradients while attention or the FFN learns a contribution.

An encoder block has two such sublayers: self-attention and FFN. A decoder block has three: masked self-attention, cross-attention and FFN. The FFN is `Linear(256,1024) → ReLU → Linear(1024,256)`, applied independently at each position with the same weights. Attention mixes information between positions; the FFN transforms the features within each position.

The configured model repeats the encoder and decoder blocks three times. Embeddings and the final vocabulary projection are outside those repeated stacks.

## 6. Logits, the training objective and generation

`Decoder.fc_out` returns raw vocabulary logits. [engine.py](../../../src/training/engine.py) passes them to cross entropy; a separate model softmax is unnecessary because cross entropy incorporates it. PAD labels are ignored, and loss is normalized by the number of non-PAD target labels, including EOS. The continuation run uses label smoothing 0.1; reported validation NLL is unsmoothed.

Training uses AdamW, gradient clipping and CUDA float16 autocast with dynamic scaling. Overflow retries do not count as successful updates. [continuation.py](../../../src/training/continuation.py) owns scheduling, validation, step/time limits and saved stream state. These are training-engine features around the architecture, not Transformer layers.

![Autoregressive inference and process boundary](../../../notebooks/assets/inference-flow.png)

[greedy_decode](../../../src/evaluation/decoding.py) encodes English once, starts the decoder with BOS, chooses the highest-scoring next token and appends it. It suppresses PAD/BOS as generated tokens and stops at EOS or an explicit bound. It receives no Arabic reference. The current implementation recomputes the decoder prefix; there is no beam search or KV cache.

The [local API](../inference/local-api.md) is an optional interface around this procedure. A model-free gateway forwards requests to a separate process that owns weights and the tokenizer. An HTTP success only means the computation completed.

## 7. What matches the paper and what changed

The following comparison refers to the original Transformer Base design and the **checked-in experiment configuration**, not merely the constructor defaults. The paper details are in [sections 3 and 5](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf).

| Aspect | Transformer Base reference | SIYAQ recorded experiment |
| --- | --- | --- |
| Encoder / decoder depth | 6 / 6 | 3 / 3 |
| Model / FFN width | 512 / 2048 | 256 / 1024 |
| Heads | 8 | 8; head width 32 |
| Core blocks | Scaled attention, ReLU FFN, post-norm residuals | Same block structure, explicit PyTorch operations |
| Positions | Sinusoidal in the reported configuration | Sinusoidal buffer, maximum 256 |
| Embedding/projection weights | Weight sharing described in section 3.4 | Untied source, target and output weights |
| Training recipe | Adam, 4,000-step warmup | AdamW, 100-step warmup, peak LR 0.0003 |
| Inference | Beam search in reported experiments | Greedy decoding |
| Corpus/task | WMT translation benchmarks | Custom English-to-Arabic UN splits |

Both use an inverse-square-root learning-rate decay after warmup, but SIYAQ scales it from a configured peak. Batch budgets, total training exposure, tokenization choices and evaluation are also different. There is no basis for comparing the reported benchmark scores directly.

The recorded configuration has 30,130,688 parameters. Its full validation and generated outputs are documented in [extended results](../../phases/model-development/extended-training-results.md). Resource constraints limited the experiments, but the cause of poor generation was not isolated. Tests establish specific implementation contracts; they do not establish a successful model or a complete reproduction of the paper.

## 8. Read the code in this order

1. [dataset.py](../../../src/data/dataset.py): stored BOS/EOS, target shift, batch padding and masks.
2. [transformer.py](../../../src/models/transformer.py): `SelfAttention`, positional encoding, blocks, stacks, `Transformer`.
3. [engine.py](../../../src/training/engine.py): loss, gradients, AMP and evaluation.
4. [continuation.py](../../../src/training/continuation.py) and [checkpoints.py](../../../src/training/checkpoints.py): training state, identity checks and recovery.
5. [decoding.py](../../../src/evaluation/decoding.py): generation without teacher forcing.

Then run the small demonstrations in notebook 03. Use the [local manual](../../guides/local-training.md) only when you deliberately want to prepare data or train another experiment.
