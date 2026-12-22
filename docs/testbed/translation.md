# Translating ensemble

This page defines the translating ensemble: a group of frozen experts in
which every expert hears every expert's residual stream, translated position
by position into its own. The code is in `testbed/translation.py`
(`--translate` in `testbed.run`); the study that uses it is
[v4 communicative ensemble](../studies/v4-communicative.md). What every logged
metric means in general is in [Metrics](metrics.md); §5 says what changes here.

v4 experts share a stream shape but not a basis. In the v4 selection, pasting
one expert's stream into another gave chance at every block, and in grafting,
stitches trained only by the task loss handed the obligates chance too. So the
channel's first job is translation: each receiver hears each sender through
an affine map from the sender's stream into its own, which can start from a fit.

| term | meaning |
|---|---|
| read point $a$ | where every expert's stream is read |
| write point $d$ | where every expert is written; later than $a$ |
| translation $T_{j\to i}$ | the map from sender $j$'s stream at $a$ into receiver $i$'s at $d$; $j = i$ included |
| mixer | how receiver $i$ combines what it hears at each position |
| decoder | what is added to receiver $i$'s stream at $d$; one decoder blends instead, so a receiver can drop its own stream (§4) |
| start | random, or fitted on the joint split by least squares or rotation |

## 1. Notation

The group has $M$ experts. Each keeps one residual stream
([Experts](experts.md) §1), $x^{(i)}_\ell$ after block $\ell$, with $C$
channels at each of $P$ positions: $64 \times 256$ for the ResNet $12\times64$,
$96 \times 65$ for the ViT $12\times96$, whose class token counts as a position.
$x^{(i)}_{\ell,p}$ is the stream at position $p$.

| symbol | flag | default | meaning |
|---|---|---|---|
| $a$ | `--translate-read` | `block4` | the read point |
| $d$ | `--translate-write` | `block8` | the write point, later than $a$ |
| | `--translate-mixer` | `mean` | `self`, `mean` or `expert_attention` (§3) |
| | `--translate-decoder` | `pointwise_linear` | §4 |
| | `--translate-start` | `random` | `random`, `least_squares` or `rotation` (§2) |
| | `--translate-freeze` | off | keep a fitted start as it is |
| $k$ | `--translate-key-dim` | 32 | `expert_attention`: the width of each query and key |
| $r$ | `--translate-width` | 16 | `pointwise_bottleneck_gelu`: the bottleneck |

Every part works **position by position**: the same affine map at every grid
cell or patch, a $1\times1$ convolution on the ResNet's grid. The ViT's class
token gets maps of its own in the translations and the decoders, since the v4
hand-over lost far less with it mapped apart; `expert_attention`'s query and
key maps are the one exception (§3). This is `pointwise_linear`:

$$
\mathrm{PL}(x)_p = W x_p + b \ \text{(grid positions)}, \qquad
\mathrm{PL}(x)_{\mathrm{cls}} = W' x_{\mathrm{cls}} + b' .
$$

## 2. Translations, and their start

Receiver $i$ hears sender $j$ as

$$
h_{j\to i} = T_{j\to i}\big(x^{(j)}_a\big), \qquad T_{j\to i} = \mathrm{PL}_{j\to i},
$$

shaped like $i$'s stream at $d$. With `self`, only the $M$ translations
$T_{i\to i}$ exist; otherwise all $M^2$.

**Start.** `random` is PyTorch's default initialisation. A fitted start sets
each $T_{j\to i}$ from one pass over the joint split, the channel's own
training images, with the experts frozen, from $j$'s stream at $a$ to $i$'s at
$d$, every position a row, the class token fitted apart:
- `least_squares`: the affine map with the smallest squared error;
- `rotation`: $x^{(i)}_d - \bar x^{(i)}_d \approx (x^{(j)}_a - \bar x^{(j)}_a) R$ with
  $R$ orthogonal (Procrustes), as the v4 selection's hand-over fitted it. It can
  move and turn the stream but not stretch it.

The fit keeps only the part of $j$'s stream that predicts $i$'s, so what $j$
represents and $i$ doesn't cannot pass a frozen fit. With `--translate-freeze`
the translations stay the fit and get no gradient; the mixer's maps and the
decoders train.

## 3. Mixers

What receiver $i$ receives at position $p$:

| mixer | $m_{i,p}$ | trains |
|---|---|---|
| `self` | $h_{i\to i,p}$ | the control: the same channel without communication |
| `mean` | $\frac1M \sum_j h_{j\to i,p}$, own included | communication without choosing |
| `expert_attention` | $\sum_j w_{ij,p}\, h_{j\to i,p}$ | a query and a key map per receiver |
| `positional_attention` | $\sum_{j,q} w_{ij,pq}\, h_{j\to i,q}$ | the same maps |
| `summary_attention` | $\sum_{j,t} w_{ij,pt}\, T_{j\to i}(s_{j,t})$ | the same maps, and per sender $T$ learned queries and a key map |

For `expert_attention`, receiver $i$'s query comes from its own stream at the
write point and the keys from what it hears there:

$$
w_{ij,p} = \operatorname{softmax}_j \frac{(Q_i x^{(i)}_{d,p}) \cdot (K_i h_{j\to i,p})}{\sqrt k} ,
$$

with $Q_i$, $K_i$ affine maps $C \to k$, the same at every position, class token
included (Where2comm's per-location attention over agents, own included).

`positional_attention` also chooses where: every position $p$ of receiver
$i$ attends over every position $q$ of every expert's translation, one softmax
over all $M P$ of them (CALM's attention, with its value and output maps left
to the translations and the decoder):

$$
w_{ij,pq} = \operatorname{softmax}_{j,q} \frac{(Q_i x^{(i)}_{d,p}) \cdot (K_i h_{j\to i,q})}{\sqrt k} .
$$

It has exactly `expert_attention`'s weights, so the two differ only in whether
a position can listen elsewhere. No position embedding is added, as in CALM,
so on the ResNet's grid it routes by content alone. Its `attn_heard` is each
sender's share, summed over that sender's positions.

`summary_attention` (flag `--translate-summary-tokens`, $T = 4$ by default)
sends a few tokens instead of the whole stream. Sender $j$'s grid positions
are pooled by $T$ learned queries $\ell_{j,t}$, as Perceiver's latents and
Flamingo's resampler pool an input:

$$
s_{j,t} = \sum_p \alpha_{j,tp}\, x^{(j)}_{a,p}, \qquad
\alpha_{j,tp} = \operatorname{softmax}_p \frac{\ell_{j,t} \cdot (K^{s}_j x^{(j)}_{a,p})}{\sqrt k} ,
$$

and the ViT's class token is sent as one more token. Every position of
receiver $i$ then attends over all $M(T + 1)$ translated tokens, as
`positional_attention` does over positions. A translation is affine and the
$\alpha$ split one, so $T_{j\to i}(s_{j,t}) = \sum_p \alpha_{j,tp} h_{j\to i,p}$:
the tokens can be translated by a fitted start like any position.

## 4. Decoders

Each decoder turns $m_i$ into what is added to $i$'s stream at $d$, position
by position, and each starts by adding nothing, so the ensemble starts as
bagging:

| decoder | added at $p$ | start | from |
|---|---|---|---|
| `pointwise_linear` | $\mathrm{PL}(m_i)_p$ | weights and bias 0 | ControlNet's zero convolution |
| `pointwise_bottleneck_gelu` | $\mathrm{PL}_{\uparrow}(\mathrm{GELU}(\mathrm{PL}_{\downarrow}(m_i)))_p$, $C\to r\to C$ | last map 0 | Houlsby adapters; progressive nets |
| `pointwise_film` | $\mathrm{PL}_\gamma(m_i)_p \odot x^{(i)}_{d,p} + \mathrm{PL}_\beta(m_i)_p$ | both 0 | FiLM; DiT's adaLN-Zero |
| `tanh_gated_pointwise_linear` | $\tanh(g_i)\, \mathrm{PL}(m_i)_p$ | $g_i = 0$, the map random | Flamingo's gate |

The gated map can't also start at zero, or $g_i$ would get no gradient.

### `highway_pointwise_linear`: a write that can drop the receiver's own stream

The four decoders above add to the receiver's stream. None of them can take
the stream away, so a receiver whose own stream is useless (a damaged copy of
the image, [Damaged inputs](../studies/damaged-inputs.md)) keeps it whatever it
hears. This decoder blends instead.

At each position a gate sets how much of the receiver's own stream is replaced
by a linear map of what it received:

$$
x'^{(i)}_{d,p} = (1 - g_{i,p})\, x^{(i)}_{d,p} + g_{i,p}\, \mathrm{PL}_i(m_i)_p .
$$

With the gate at 0 the expert runs as if alone; at 1 it continues from what
it received. In the testbed's terms the decoder adds
$g_{i,p}\,(\mathrm{PL}_i(m_i)_p - x^{(i)}_{d,p})$.

The gate is one number per position, read from the receiver's own stream and
what it received together, through one linear map $v_i$ with bias $b_i$ (the
class token has a map of its own, as everywhere):

$$
u_{i,p} = v_i \cdot \big[x^{(i)}_{d,p} ;\, m_{i,p}\big] + b_i ,
\qquad
g_{i,p} = \frac{\sigma(u_{i,p} + s) - \sigma(s)}{1 - \sigma(s)} ,
\qquad s = -3 .
$$

| | |
|---|---|
| from | the blend is Highway Networks' gate (Srivastava et al. 2015); what is heard taking the place of the receiver's own stream, position by position, is Where2comm's (Hu et al. 2022) |
| start | $v_i = 0$, $b_i = 0$, so $u = 0$ and $g = 0$ exactly: the ensemble starts as bagging. $\mathrm{PL}_i$ starts as the identity, since a fitted translation already arrives in the receiver's own format |
| range | $g$ rises to 1 as $u$ grows and bottoms out at $-\sigma(s)/(1-\sigma(s)) = -0.05$ |

The one departure from Highway Networks is the start. Highway starts its gate
nearly closed, at $\sigma(s)$ with $s$ between −1 and −3. Here that starting
value is subtracted and the result rescaled, so the gate is exactly closed
before training and still opens fully. The gate's first-step gradient is the
same as Highway's up to that rescaling.

Under the `self` mixer $m_i$ is the receiver's own stream at $a$, translated,
so `self` trains exactly the parts `mean` trains. `gate_open`
([Metrics](metrics.md)) logs how far the gate opens.

## 5. Metrics

The answer is the ensemble's, the average of every expert's probabilities, so
every answer metric keeps its meaning, and the first point of every curve,
before training, is bagging. The channel metrics, on joint_val, at site `ex0`:

| key | here |
|---|---|
| `translation_r2/expert{i}/from{j}`, `/own`, `/others` | share of $i$'s stream at $d$ explained by $h_{j\to i}$ ([Metrics](metrics.md)) |
| `handover_accuracy/expert{i}/from{j}`, `/own`, `/others` | $i$'s accuracy with its stream at $d$ replaced by $h_{j\to i}$ |
| `msg_norm/translation`, `msg_spread/translation` | size and spread of what each receiver hears, averaged over its senders |
| `msg_norm/received`, `msg_spread/received` | of $m_i$ |
| `msg_norm/injection`, `inj_spread`, `inj_resid_frac`, `inj_rank` | of what is added, as for any decoder |
| `attn_heard/expert{i}/from{j}`, `attn_entropy`, `attn_top1` | the attention mixers only: the weights $w_{ij,p}$, averaged over images and grid positions (the class token left out) |

| `gate_open`, `/expert{i}`, `/token` | the `highway_pointwise_linear` decoder only: how far the gate is open, over the grid or at the class token |
| `gate_open/damaged`, `/clean`; `attn_by_copy/…` | only when each expert has its own copy of the image (below): the gate and the attention weights by whose copies are damaged |

`grad_norm`, `update_ratio` and `weight_norm` come per part: `translations`,
`query`, `key`, and the decoder's own parts, `decoder.map` (`pointwise_linear`
and `tanh_gated_pointwise_linear`, with `decoder.gate`), `decoder.down` and
`decoder.up`, `decoder.scale` and `decoder.shift`, or `decoder.map` and
`decoder.read` (`highway_pointwise_linear`, `read` being the gate's map). A frozen translation
reports a gradient and an update of 0, but its weights stay in the `total`
series, so with `--translate-freeze` `update_ratio/total` and
`weight_norm/total` mostly measure parts that never move: compare the parts,
not the totals, across frozen and trained arms.

## 6. Sizes

Trainable weights for a group of three, and their share of the group's
weights (ResNet $3 \times 896{,}164$, ViT $3 \times 1{,}363{,}012$):

| start, mixer | ResNet | ViT |
|---|---:|---:|
| random or fitted, `mean` | 49,920 (1.9%) | 223,488 (5.5%) |
| frozen, `mean` or `self` | 12,480 (0.5%) | 55,872 (1.4%) |
| random or fitted, `expert_attention` | 62,400 (2.3%) | 242,112 (5.9%) |
| frozen, `expert_attention` | 24,960 (0.9%) | 74,496 (1.8%) |
| random or fitted, `self` | 24,960 (0.9%) | 111,744 (2.7%) |
| random or fitted, `positional_attention` | 62,400 (2.3%) | 242,112 (5.9%) |
| random or fitted, `summary_attention`, $T = 4$ | 69,024 (2.6%) | 251,808 (6.2%) |
| frozen, `summary_attention`, $T = 4$ | 31,584 (1.2%) | 84,192 (2.1%) |

with the `pointwise_linear` decoder. The old `linear_taper` channel at $r = 8$
was 790,608 and 303,696.

The `highway_pointwise_linear` decoder adds its gate's map to each receiver:
$2C + 1$ weights, twice that with a class token. For the group that is 387
(ResNet) and 1,158 (ViT) more: frozen `mean` or `self` 12,867 and 57,030,
frozen `expert_attention` 25,347 and 75,654.

## 7. Each expert its own copy, and shuffled senders

Two options a study can turn on; neither changes the channel.

**Copies** (`testbed/copies.py`). By default every expert is given the same
image. A study can give each expert a copy of its own and mark some copies as
damaged; expert $i$ then runs on copy $i$, in the channel and in bagging. The
testbed doesn't know what was done to a marked copy. joint_val's and test's
copies are made once per run; joint's are drawn afresh for every batch. A
fitted start is still fitted on the joint split's own images, not on copies.
The marks split the answer metrics (`expert_accuracy_by_copy`,
`accuracy_by_copy`, `clean_copy_bagging`) and two channel metrics
(`gate_open`, `attn_by_copy`).

**Shuffled senders** (`--shuffled-senders`). After every epoch, one more pass
of joint_val and of test in which each expert hears the others' streams for
the next image of the batch and its own stream for this one. It measures
whether what an expert takes from the others depends on the image they saw
(`shuffled_senders` in [Metrics](metrics.md)). Nothing trains on it.
