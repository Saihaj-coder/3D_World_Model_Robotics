# From a wrist image to an object-motion forecast

For this model, “next state” has a precise meaning. Given the **current** wrist observation $o_t$ and **one proposed** action $u_t$, the network returns two object translations, two next-view visibility probabilities, and a success probability used for a grasp. An action-conditioned hidden vector lives inside the predictor. The quantities supervised at its output have units and observable meanings. You can run this forward pass before executing the command. [Four figures as a zoomable PDF](results/visual_v1/architecture_plates.pdf) · [Full tensor values for the worked push](results/visual_v1/row4.json)

![Figure 1. Three encoder paths converge into two object tokens. The bottom row connects the predictor, readouts, and executed transition to the training loss.](results/visual_v1/architecture.png)

**Figure 1.** Rows of a two-row tensor always mean blue box $B$, then orange cube $C$. Batch size is omitted. Tensor strips show real activations from test row 4, with an independent symmetric scale per strip. At the fusion point **geometry is concatenated first**, then projected appearance, then the same action embedding for each object. The first learned mixing of these three quantities occurs in the shared node MLP.

### How this relates to JEPA

The consequential question when reading a predictive architecture diagram is *what sits on each side of the loss*. In I-JEPA, the predictor uses image context and target positions to predict embeddings produced by a target encoder for held-out regions of the same image. In DINO-WM, a transition predictor forecasts future DINO patch features from visual history and actions. In our shelf model, DINO features enter on the input side. The target side supplies measured translations, after-view visibility labels and extraction reward. There is no future-image encoder or pixel decoder in our computation graph. [I-JEPA, Figs. 2–3](https://arxiv.org/pdf/2301.08243) · [DINO-WM method](https://dino-wm.github.io/)

## 1. Follow an actual cube through DINOv2

![Figure 2. Patch projection, transformer blocks and residual connections, followed by the five measured contributions to the cube token.](results/visual_v1/vision_encoder.png)

We use held-out layout 7, test row 4, observed from the right station. The RGB input is $96\times128\times3$ in height–width order. Bilinear resize to $224\times224$, channel normalization and axis permutation produce a $1\times3\times224\times224$ tensor. A $14\times14$ patch contains 588 scalar color values. The patch projection maps these to 384 dimensions. We prepend CLS and add positional embeddings, giving 257 tokens.

Inside each of the 12 frozen transformer blocks, six attention heads have width 64. For one head, attention takes the form $\mathrm{softmax}(QK^\top/\sqrt{64})V$. A token at a particular patch location therefore contains information from the surrounding image. Pre-normalization, attention and a GELU feed-forward network with inner width 1536 operate through residual paths. After the final layer normalization we remove CLS and retain the $256\times384$ spatial tokens. [DINOv2-S configuration](https://huggingface.co/facebook/dinov2-small/blob/main/config.json) · [Patch extraction code](shelf_push/visual_state.py)

Let $P_k$ be the contextualized token for patch $k$. The color mask is resized with nearest-neighbor interpolation to the same 224-square grid. Let $w_{ik}$ count pixels of object $i$ among the 196 pixels of patch $k$. For a visible object, the computation is

$$
\bar e_i=\frac{\sum_k w_{ik}P_k}{\sum_k w_{ik}},\qquad
e_i=\frac{\bar e_i}{\max(\|\bar e_i\|_2,10^{-6})},\qquad
v_i=W_v e_i+b_v,\quad W_v\in\mathbb R^{12\times384}.
$$

**Compute one actual DINO coordinate.** The cube covers 119 native RGB pixels and 492 mask pixels after resize. Five patches have nonzero weight. Coordinates below are zero-based, in row–column order.

| Patch $k$ | (6,6) | (7,6) | (7,7) | (8,6) | (8,7) |
| --- | ---: | ---: | ---: | ---: | ---: |
| $w_{Ck}$ | 159 | 178 | 24 | 117 | 14 |
| First coordinate $P_{k,0}$ | −0.12232 | −0.33562 | −0.41397 | −0.20756 | −2.33721 |

The dot product of these two rows divided by 492 gives $\bar e_{C,0}=-0.29701$. The norm of the **whole** 384-vector is 40.85238, giving $e_{C,0}=-0.00727$. The first six normalized coordinates are `[−0.00727, 0.04202, 0.00870, −0.06055, 0.00101, −0.06146]`. The learned affine projection uses all 384 coordinates and returns

```text
v_cube = [−0.3543,  0.0819,  0.1299,  0.0620,  0.6745,  0.2102,
           0.0778, −0.2158,  0.0776,  0.3471,  0.2150, −0.4684]
```

These coordinates have learned meanings in combination. For example, `0.6745` is one filter response and has no assigned physical unit or guaranteed “orangeness” interpretation. With zero mask support, the pooled vector is zero and the affine projection returns its learned bias. The geometry stream separately supplies a presence flag.

## 2. Construct every coordinate of the spatial descriptor

![Figure 3. The same cube seen as patch support, points in shelf coordinates, fused inputs, and an observed after image.](results/visual_v1/worked_push.png)

Start with a real cube pixel at $(u,v)=(53,44)$ on the native RGB-D grid. Its axial depth is 641 mm. The camera has $f_x=f_y=130$, $c_x=63.5$, $c_y=47.5$. With meters as the unit,

$$
q_{\rm cam}=0.641\,K^{-1}[53,44,1]^\top
=(-0.05177,-0.01726,0.64100)^\top,\qquad
q_{\rm shelf}=R q_{\rm cam}+t=(-0.08787,0.03525,0.03792)^\top.
$$

We do this at native resolution because the intrinsics correspond to that grid. Repeat over every valid cube pixel to obtain 119 measured **surface** points. Let $c_i=(q_{\max}+q_{\min})/2$ and $s_i=q_{\max}-q_{\min}$, using coordinatewise extrema. The cube's measured midpoint is $(-106.47,34.56,33.37)$ mm. It summarizes the *visible* points. The separately recorded physical center for evaluation is $(-108.24,34.23,33.19)$ mm.

The first eight spatial features depend only on this view. Six more depend on the proposed action. For start $s$, end $e$, and $d=e-s$, the closest point on the finite push segment to $c_i$ is

$$
\lambda_i=\mathrm{clip}\!\left(\frac{(c_i-s)^\top d}{\max(d^\top d,10^{-9})},0,1\right),
\qquad q_i^*=s+\lambda_i d .
$$

Here is the full 16-vector for the orange cube, in the exact order consumed by the network. Column ranges are inclusive and zero-based. Lengths are multiplied by 10 when the source unit is meters, so **one input unit represents 100 mm**.

| Columns | Definition | Cube values | Meaning |
| --- | --- | --- | --- |
| 0–2 | $10c_i$ | −1.06471, 0.34558, 0.33370 | Shelf XYZ of the visible-cloud midpoint |
| 3–5 | $10s_i$ | 0.39549, 0.43744, 0.66242 | Extent of the measured surfaces along XYZ |
| 6 | $\ln(1+n_i)/6$ | 0.79792 | Compressed count of 119 valid depth pixels |
| 7 | $\mathbf 1[n_i>0]$ | 1 | At least one valid point was observed |
| 8–10 | $10(c_i-s)$ | −0.01469, 1.92979, 0.00370 | Offset from the gripper's starting point |
| 11–13 | $10(c_i-q_i^*)$ | −0.01469, 0.68299, 0.00370 | Offset from the closest point on the push segment |
| 14–15 | Object ID | 0, 1 | Slots are ordered blue box, orange cube |

For this push, the closest point to the cube midpoint is the **end** of the command. Its forward gap is $0.68299\times100=68.299$ mm. For the box, column 12 is zero: the segment reaches its midpoint's forward coordinate. This is a geometric clue about direct contact. Contact still depends on the gripper and object extents. When the object is hidden, its measured center, span, count, presence and relative-offset fields are zero. For look and grasp, the travel vector is zero, so the two relative-offset groups coincide. This feature builder has **no trainable weights**. Its learned spatial representation first appears after fusion.

## 3. Embed the proposed action and fuse the three paths

The raw command $c$ contains 31 scalars. They include the camera state because the same shelf can present a different set of visible surfaces from another station. These are the blocks for the worked push.

| Indices | Contents | Row 4 values |
| --- | --- | --- |
| 0–2 | Look, push, grasp one-hot | 0, 1, 0 |
| 3–9 | Scaled start XYZ, end XYZ, opening field | −1.05002, −1.58421, 0.33000, −1.05002, −0.33742, 0.33000, 0 |
| 10–12 | Candidate look station, front/left/right | 0, 0, 0 |
| 13–14 | Requested box/cube for a grasp | 0, 0 |
| 15–17 | Scaled measured wrist XYZ | 3.59904, −4.20008, 1.89600 |
| 18 | Scaled measured jaw gap | 1.28000 |
| 19–21 | Scaled camera translation | 3.59904, −3.85008, 2.29600 |
| 22–30 | Camera-to-shelf rotation, row-major | 0.74339, 0.21705, −0.63266, 0.66886, −0.24123, 0.70316, 0, −0.94589, −0.32450 |

For a grasp, the seven metric fields hold center XYZ, three unused zeros, and the approach opening. For a look, the station one-hot specifies the destination and the seven metric fields are zero. Only a grasp uses the identity inferred from the query reference.

Write $F_{p,h,q}(x)=W_2\,\mathrm{SiLU}(W_1x+b_1)+b_2$, with input width $p$, hidden width $h$ and output width $q$. The action embedding is $a=F_{31,32,24}(c)$. Its first six coordinates on this push are `[−0.22803, −0.23039, 0.61295, 0.12323, 0.07581, −0.25582]`. Both objects receive this same vector. Moving the commanded endpoint would change $a$ **and** the path-relative fields of each $g_i$.

$$
X_i=[g_i^{16}\ \Vert\ v_i^{12}\ \Vert\ a^{24}]\in\mathbb R^{52},
\qquad h_i=F_{52,48,32}(X_i),\qquad H=[h_B;h_C]\in\mathbb R^{2\times32}.
$$

For the cube, `X[1,0:16]` is the entire geometry table above, `X[1,16:28]` is the entire appearance vector above, and `X[1,28:52]` is the action embedding. Concatenation preserves all three inputs. The following affine layer can learn, for example, a hidden unit that depends jointly on the planned direction, an object's extent and its distance from that path. The same node MLP is applied to both rows. [Encoding](shelf_push/visual_state.py) · [Fusion and predictor code](shelf_push/visual_world.py)

## 4. Substitute the flat predictor or the graph predictor

![Figure 4. The two interaction networks and the three readout heads, paired with the physical supervision for each.](results/visual_v1/predictors.png)

**Flat MLP.** Flatten both rows in fixed box/cube order. Compute $v=F_{64,64,64}([h_B\Vert h_C])$. Split it into two 32-vectors and add them back to their corresponding inputs. The mixer can model cross-object effects because each output depends on both input rows.

**GNN.** Two nodes give exactly two directed edges. For receiver $i$ and the other object $j$, compute $m_{j\to i}=F_{64,32,32}([h_i\Vert h_j])$. Update $h'_i=h_i+F_{64,48,32}([h_i\Vert m_{j\to i}])$. Both directions reuse the same edge weights, and both nodes reuse the same update weights. There is one message round and one incoming message per receiver. The learned message has no physical-force unit.

| First four coordinates | Held-out cube |
| --- | --- |
| Initial token $h_C$ | −0.04308, −0.07428, −0.22023, −0.18948 |
| Incoming box-to-cube message $m_{B\to C}$ | 0.54304, −0.44963, −0.78524, 0.14772 |
| Update returned by the second MLP | 0.57653, −0.17449, −0.12215, −0.32927 |
| Residual sum $h'_C$ | 0.53345, −0.24877, −0.34239, −0.51875 |

The residual adds the **update**, which is a learned function of the original token and message. For coordinate zero, $-0.04308+0.57653=0.53345$. The message itself was $0.54304$ at that coordinate. The project trained these architectures independently. The graph checkpoint won on the combined validation objective. On held-out pushes the flat predictor averaged 22.72 mm of error and the graph 23.36 mm. The numerical trace here uses the published graph checkpoint. [Evaluation](results/visual_v1/metrics.json)

## 5. Decode the forecast, execute the action, compute the loss

A shared affine head maps each $h'_i$ to six scalars $[u_i^{push}\Vert u_i^{grasp}]$. The cube's actual output was `[0.01503, 0.36564, −0.00396 | 0.04238, −0.20819, −0.02969]`. Motion in meters is

$$
\widehat{\Delta p_i}=0.10\,\mathbf1_{push}\,u_i^{push}
                    +0.30\,\mathbf1_{grasp}\,u_i^{grasp}.
$$

Look therefore copies object positions. For push, multiplying the first triple by 100 mm gives the cube forecast below. If a starting center estimate is available, $\hat p_i^{t+1}=\hat p_i^t+\widehat{\Delta p_i}$. Starting from the cube's measured midpoint yields a next-center estimate of $(-104.97,71.12,32.97)$ mm. That readout combines perception error and dynamics error. The motion head itself is supervised on **displacement** to isolate its target.

| Output | Box | Cube |
| --- | --- | --- |
| Predicted ΔXYZ, mm | (1.394, 83.248, −0.882) | (1.503, 36.564, −0.396) |
| Actual ΔXYZ, mm | (1.289, 108.189, 0.000) | (−0.958, 71.506, 0.000) |
| Euclidean displacement error, mm | 24.96 | 35.03 |
| Visibility logit → probability | 4.6575 → 0.9906 | 2.5581 → 0.9281 |
| After-image mask count → label | 571 → 1 | 11 → 0 |

**The cube illustrates two different errors.** The network correctly anticipated its forward motion and underestimated the distance. It also confidently predicted that the cube would meet the visibility threshold. Eleven cube pixels remained after the push, one short of the twelve-pixel criterion. Thus “visible” is a particular dataset label, and a few visible orange pixels can still yield label zero.

During training, let $S_k$ be examples with action $k$, $N_k=|S_k|$, and $b(\ell,y)=\mathrm{softplus}(\ell)-y\ell$ be binary cross-entropy on a logit. Motion targets come from measured after-minus-before simulator positions. Visibility targets come from after-image masks. The grasp target is the simulator reward for extracting the requested object. The three heads use these reductions:

$$
L_{\rm motion,k}=\frac{1}{6N_k}\sum_{n\in S_k}\sum_{i=B,C}\left\|
  \frac{\widehat{\Delta p}_{ni}-\Delta p_{ni}}{s_k}\right\|_2^2,\quad
  s_{push}=0.10\,\mathrm m,\quad s_{grasp}=0.30\,\mathrm m .
$$

$$
L_v=\frac{1}{3}\sum_{k}\frac{1}{2N_k}\sum_{n\in S_k}\sum_{i=B,C}b(\ell^v_{ni},v_{ni}),\qquad
L_r=\frac{1}{N_{grasp}}\sum_{n\in S_{grasp}} b(\ell^r_n,r_n).
$$

$$
L=L_{\rm motion,push}+L_{\rm motion,grasp}+0.15L_v+0.15L_r .
$$

For row 4, the mean squared push error over **six coordinates** in 0.10 m units is **0.030833**. The mean visibility BCE is $[-\ln(0.990599)-\ln(1-0.928114)]/2=1.321058$. The grasp head takes both updated tokens through $F_{64,24,1}$. This push supplies no grasp-success term. For illustration, in the 24-push held-out group the row contributes $0.030833/24+0.15(1.321058)/(3\cdot24)=0.004037$ to the combined evaluation objective. The held-out row never contributed a training gradient.

During fitting, gradients flow from these heads through the selected interaction network, shared node MLP, command MLP and appearance projection. DINOv2 is frozen. The actual future RGB and simulator pose labels enter the target calculation only. The motion readout predicts translation and the visibility head gives a task-level forecast of the next view. A latent rollout that recursively feeds future DINO features back into a predictor would require a different output and training target. [Exact objective and optimizer](shelf_push/train_visual_world.py) · [Trace generator with checkpoint assertions](shelf_push/trace_visual_world.py)

## How to reproduce it

Install the repository requirements in a Python 3.12 environment. Training and inference run on CPU. From the repository root, create the local data folder if needed and run the following commands. The encoder loader checks the SHA-256 of the downloaded weights.

```sh
curl -fL https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx -o data/dinov2-small.onnx --create-dirs
python -m shelf_push.visual_data
python -m shelf_push.train_visual_world
python -m shelf_push.draw_visual_world
python -m unittest discover -s tests -v
```

Try a hypothetical push from the initial camera on a blocked shelf. Calling `forecast` reads the observation. Calling `task.step` would execute the action.

```python
from shelf_push.retrieval import Push, RetrievalTask
from shelf_push.visual_state import VisualEncoder
from shelf_push.visual_world import WorldModel

encoder = VisualEncoder("data/dinov2-small.onnx")
model = WorldModel.load("results/visual_v1/world.pt")
task = RetrievalTask()
obs = task.reset(layout="blocked", seed=0)
candidate = Push((0.0, -0.18, 0.033), (0.0, -0.05, 0.033))
print(model.forecast(encoder, obs, candidate))
```

Read [visual_state.py](shelf_push/visual_state.py) for image encoding and geometry, [visual_world.py](shelf_push/visual_world.py) for message passing and inference, [visual_data.py](shelf_push/visual_data.py) for transition targets, and [train_visual_world.py](shelf_push/train_visual_world.py) for the loss, ablations and checkpoint selection. [Frozen encoder distribution](https://huggingface.co/Xenova/dinov2-small) · [Held-out forecasts](results/visual_v1/held_out.npz) · [All metrics](results/visual_v1/metrics.json)
