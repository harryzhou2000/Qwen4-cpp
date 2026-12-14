# Qwen4’s n-gram lookup and its BF16 projections

**Per-Layer Embedding (PLE)** is Seppia’s name for the Engram-style memory in this model. The Unsloth UD-IQ4_XS checkpoint enables it in block 1, the second transformer block. The GPU retrieves embeddings by hashing local token IDs. A separate gate decides how strongly to mix their content into each of the four hidden-state streams.

## What the two GGUF shards contain

| Tensor | Shape as used | Storage in the file | Placement in the Seppia main runs |
|---|---|---|---|
| $T$, `per_layer_token_embd.weight` | 160,003,584 rows × 128 | IQ4_NL | 10.73 GiB in pinned host RAM, read by the GPU via UVA |
| $W_k$, `blk.1.ple_key.weight` | 8,192 outputs × 2,048 inputs | BF16 | 32 MiB on GPU with the BF16 dense policy |
| $W_v$, `blk.1.ple_value.weight` | 2,048 outputs × 2,048 inputs | BF16 | 8 MiB on GPU with the BF16 dense policy |
| `blk.1.ple_norm_key.weight`, `blk.1.ple_norm_query.weight`, `blk.1.ple_norm_conv.weight` | 8,192 each | FP32 | GPU |
| `blk.1.ple_conv1d.weight` | 8,192 channels × 4 taps | FP16 | Loaded as FP32 on GPU |

The second shard holds $T$. The first holds both projection matrices, the norms and the convolution. The GGUF type IDs are 20 for IQ4_NL and 30 for BF16. The IQ4_XS name on the model describes a quantization recipe. Individual tensors have their own formats.

I checked the two IQ3 downloads as well. All three GGUF pairs share the hash parameters and have BF16 key and value matrices. Table precision depends on the checkpoint and, for an engine with a separate lookup file, on the sidecar selected at startup.

| Local GGUF pair | N-gram table in shard 2 | Bytes per row | Table size | Convolution |
|---|---|---:|---:|---|
| Unsloth UD-IQ4_XS | IQ4_NL | 72 | 10.73 GiB | FP16 |
| Unsloth UD-IQ3_XXS | IQ4_NL | 72 | 10.73 GiB | FP16 |
| ISTA GSQ-RCO IQ3_XXS | BF16 | 256 | 38.15 GiB | BF16 |

The [qwen4_fast ISTA campaign](benchmarks/coding/variants.md) used the separate IQ4_NL table. Its results cannot tell us how the 38.15 GiB table affects accuracy or speed. In the example below, the same row in the original ISTA BF16 table contains $-0.047119140625$ and $-0.111328125$ at indices 0 and 16.

## Choosing the rows

Let $x$ be the current vocabulary ID, $y$ its predecessor and $z$ the ID before that. Use unsigned 64-bit products and bitwise XOR $\oplus$. This model stores the following three multipliers in its GGUF metadata.

$$
\begin{aligned}
H_2 &= (x\cdot23703573157769) \oplus (y\cdot20109073645365) \\
H_3 &= H_2 \oplus (z\cdot8052911324071) \\
n_h &= 2+\lfloor h/8\rfloor,\qquad h=0,\ldots,15 \\
r_h &= O_h+(H_{n_h}\bmod P_h).
\end{aligned}
$$

Here $O_h$ is the head offset and $P_h$ is its table size. The model stores 16 disjoint ranges with distinct prime sizes from 10,000,019 to 10,000,339. Together they address 160,003,086 rows, leaving 498 rows of padding. A head can have collisions. Its neighbors use different moduli.

The ordinary token embedding uses a vocabulary ID directly. PLE uses those IDs as inputs to the hash. Nearby vocabulary IDs do not imply nearby rows. The same pair always chooses the same first eight rows regardless of absolute sequence position. The other eight also depend on the third token.

For example, the chronological sequence of IDs **9, 17, 42** gives $H_2=773612549156607$ and $H_3=842715993126432$. Head 0 reads row 9,295,574, head 1 reads 17,665,829 and head 8 reads 80,979,832. Replacing 9 with 10 preserves all eight bigram lookups. At missing history or a PLE end marker, this and any older history positions use the PLE boundary ID 248044. This is a separate metadata field from the tokenizer EOS. Speculative tree nodes follow their parents, continuing into the committed prefix if necessary.

## Retrieval and mixing

Each group of 32 IQ4_NL weights has 16 bytes of 4-bit codes and a two-byte FP16 scale $d$. A selected element with code $q$ becomes $\mathrm{BF16}(d\,C[q])$ using the [nonlinear codebook](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/common/nvfp4_reorder.h#L32-L35).

$$
C = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113].
$$

One 128-element row occupies 72 bytes. The 16 lookups select 1,152 payload bytes per token before cache effects and bus transaction rounding. The pinned table remains compressed. The [GPU gather](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/kernels.cu#L1725-L1823) [decodes the selected rows](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/kernels.cu#L1043-L1059) and writes 4,096 bytes of BF16 activations.

For the example above, the first block of row 9,295,574 has scale $-0.0034923553466796875$. Its first packed byte is `0xb9`. The low nibble selects code 9 for element 0 and the high nibble selects code 11 for element 16. The [codebook](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/kernels/common/quant_blocks.cuh#L140-L146) maps those codes to 13 and 38. After multiplying by the scale and rounding to BF16 the values are $-0.04541015625$ and $-0.1328125$.

$$
e=\operatorname{concat}_{h=0}^{15}\operatorname{dequant}(T[r_h]),\qquad
k=W_ke,\qquad v=W_ve.
$$

The [two projections](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/forward.cpp#L792-L810) operate after retrieval. Split $k$ into four 2,048-element keys. For each stream $i$, normalize its key and hidden state $u_i$ separately. The [gate kernel](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/kernels.cu#L755-L781) accumulates the dot product in FP32.

$$
s_i=\frac{\langle\operatorname{RMSNorm}_k(k_i),\operatorname{RMSNorm}_q(u_i)\rangle}{\sqrt{2048}},
\qquad
g_i=\sigma\left(\operatorname{sign}(s_i)\sqrt{\max(|s_i|,10^{-6})}\right),
\qquad
v_i=\mathrm{BF16}(g_i\,v).
$$

For one channel of stream $i$, let $a_t$ be that channel of $\operatorname{RMSNorm}_{conv}(v_{i,t})$. The [residual update](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/kernels.cu#L824-L831) uses four convolution taps with dilation three.

$$
u'_{i,t}=\mathrm{BF16}\left(u_{i,t}+v_{i,t}+\operatorname{SiLU}(w_0a_{t-9}+w_1a_{t-6}+w_2a_{t-3}+w_3a_t)\right).
$$

No learned score is needed to find the 16 rows. The key affects the gate, and the value supplies the content. Sparse attention has its own Q/K indexer. The attention KV cache remains FP8 in these runs.

The hybrid drafter also looks at nearby tokens. It searches a history of previous text for a matching suffix and proposes the tokens that followed it. PLE reads learned vectors from fixed weights even when the token sequence has never appeared in the current conversation.

The earlier [PLE-only control](benchmarks/followup/precision.md) kept the two matrices in BF16 while leaving the sparse indexer in FP8. On that build, DFlash2 rose from 148 to 154 HumanEval passes and reproduced the BF16 dense answers. It did not exercise sparse selection at long context.

## Verify against the local model

Run the [header reader](../scripts/ple_lookup.py) with a chronological list of text token IDs. It reads both GGUF headers without mapping the weights, checks the example and prints the moduli, offsets and selected rows.

~~~powershell
.venv/Scripts/python.exe -S scripts/ple_lookup.py 9 17 42
~~~

Add `--block 0` to inspect entries 0 and 16 in the row selected by head 0. The optional block check accepts heads 0 through 15. Use `--variant iq3` or `--variant gsq` for the other two GGUF pairs. The script reads the original shards, independent of any engine's runtime file selection.

[Seppia’s metadata reader and CPU hash](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/ple.cpp#L245-L351) · [GGUF tensor types](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/core/gguf.cpp#L179-L185) · [Qwen4 loader](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/qwen4/load.cpp#L2709-L2720)
