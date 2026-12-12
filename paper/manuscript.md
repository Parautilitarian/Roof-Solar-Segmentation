# Few-Label Rooftop Solar Panel Segmentation and Cross-State Transfer Across U.S. Aerial Imagery

**Authors:** Yachen He, Bruce Chen

---

## Abstract

Mapping rooftop solar photovoltaic (PV) arrays from $0.3\text{ m}$ aerial imagery supports distributed energy planning, yet pixel-level masks exist for only a few U.S. regions and PV pixels cover $<0.1\%$ of typical scenes. Using a fixed $29.06\text{M}$-parameter U-Net trained on California (CA) imagery with only $20\%$ labeled tiles ($L=60$, $U=240$), we conduct a controlled three-protocol evaluation across CA and two unseen states, Connecticut (CT) and New York (NY). Under Protocol 1 (direct transfer, CA only), Mean Teacher semi-supervision raises CA test PV IoU by $+0.026$ ($95\%$ spatial-block bootstrap CI $[+0.001, +0.045]$), whereas small-batch SimCLR encoder pretraining yields no gain and hurts NY transfer ($-0.023$, CI $[-0.035, -0.007]$). Zero-shot cross-state transfer drops sharply from $0.23\text{--}0.29$ (CA) to $0.07\text{--}0.13$ (CT) and $0.04\text{--}0.11$ (NY). Under Protocol 2 (unsupervised domain adaptation on unlabeled CT/NY tiles), Mean Teacher with a uniform $0.95$ confidence threshold *degrades* both targets relative to a compute-matched CA control (CT $-0.058$, NY $-0.040$; both CIs exclude zero) because $<0.0002\%$ of confident pseudo-labels are PV, reinforcing background predictions. Under Protocol 3 (few-label target fine-tuning on $k\in\{5,10,20\}$ stratified tiles), just $10$ target tiles raise CT IoU to $0.336$ and NY IoU to $0.154$, outperforming naive UDA while preventing the complete collapse ($0.000$ IoU) of training from scratch on NY.

---

## 1. Introduction

Pixel-level inventories of distributed rooftop solar PV arrays inform grid hosting-capacity analysis, solar forecasting, and energy equity (Bradbury et al., 2016; Yu et al., 2018). Although $0.3\text{ m}$ aerial imagery spans the United States, dense PV annotations are costly and geographically sparse, while foreground PV pixels occupy only $0.077\%$ of our CA training area. Models trained in one state therefore face severe cross-state domain shifts—differing roofs, urban density, vegetation, sensors, and labeling styles—under extreme class imbalance.

Fixing one architecture, loss, optimizer, and evaluation rule, we isolate one factor at a time to answer five questions across three strictly separated protocols:

* **Q1 (Protocol 1, source SSL):** With $20\%$ labeled CA tiles ($L=60$), does Mean Teacher on $L+U$ ($U=240$) beat supervised learning (**B** vs. **A**)?
* **Q2 (Protocol 1, pretraining):** Does SimCLR encoder pretraining on CA images help alone (**C** vs. **A**) or with Mean Teacher (**D** vs. **B**)?
* **Q3 (Protocol 1, direct transfer):** How well do CA models (**A**–**E**, with full-label **E** as reference) generalize zero-shot to CT and NY?
* **Q4 (Protocol 2, UDA):** Does continuing Mean Teacher on unlabeled CT/NY imagery (**F**) beat a compute-matched CA control (**B-continued**)?
* **Q5 (Protocol 3, few-label fine-tuning):** How much do $k\in\{5,10,20\}$ labeled target tiles (**Experiment G**) improve CT/NY accuracy over zero-shot, UDA, and training from scratch, and do they cause CA forgetting?

Our contributions are: (1) a spatially buffered, three-state benchmark with paired spatial-block bootstrap CIs; (2) demonstrating that $10\text{--}20$ target labels yield large gains over naive UDA, prevent scratch collapse on NY, and recalibrate UDA features without degrading CA accuracy.

---

## 2. Related Work

### Aerial Solar PV Segmentation
Bradbury et al. (2016) released the four-city CA distributed PV dataset (Fresno, Stockton, Oxnard, Modesto), and Hu et al. (2022) introduced high-resolution CT PV segmentation tiles. Systems such as DeepSolar (Yu et al., 2018) and DeepRoof (Mayer et al., 2020) rely on heavily supervised pipelines, while FCN (Long et al., 2015) and U-Net (Ronneberger et al., 2015) remain standard backbones because skip connections preserve small rooftop boundaries. More recently, Guo et al. (2023) addressed resolution, size, and foreground–background class imbalances in remote-sensing PV segmentation through a generalizable feature pyramid architecture and Focal loss.

### Semi-/Self-Supervised Learning and Domain Adaptation
Mean Teacher (Tarvainen & Valpola, 2017) enforces consistency between a student and an exponential moving average (EMA) teacher, and FixMatch (Sohn et al., 2020) filters teacher pseudo-labels by a confidence threshold (typically $0.95$) under weak-to-strong augmentation. SimCLR (Chen et al., 2020) learns representations via NT-Xent contrastive loss across augmented views, though performance depends on batch size. In the solar domain, Cook et al. (2022) also showed that deep semi-supervised learning and one-class classification can identify PV installations when labeled records are scarce. For cross-domain transfer, AdaBN (Li et al., 2017) re-estimates BatchNorm statistics on target images, whereas GroupNorm (Wu & He, 2018) normalizes channel groups per sample without running statistics. Under extreme foreground sparsity, high-threshold pseudo-labeling risks majority-class confirmation bias, motivating comparison against few-label target fine-tuning.

---

## 3. Methodology

### 3.1 Datasets and Spatially Isolated Splits

We perform binary pixel segmentation (background $0$ vs. PV $1$) at $\approx 0.3\text{ m}$ resolution across three states (**Table 1**). Inputs are scaled by $1/255$ and normalized with fixed ImageNet RGB mean $(0.485, 0.456, 0.406)$ and std $(0.229, 0.224, 0.225)$. All splits enforce $\ge 50\text{ m}$ spatial buffers to prevent roof leakage.

In CA, $19{,}433$ polygons cover $463$ of $601$ GeoTIFFs ($138$ unannotated tiles excluded; $\approx 0.3\text{ px}$ registration residual), yielding a $1{,}407\text{ m}$ minimum cross-split distance that tests cross-city generalization (train Fresno, val mostly Stockton, test mostly Oxnard/Modesto). CT (Hu et al., 2022) ($2541\times 2541$ tiles at $\approx 0.3\text{ m}$ resolution) is partitioned into $54$ `adapt` tiles ($9$ empty) and $30$ `test` tiles after removing $3$ buffer tiles, exhibiting higher PV pixel density than CA ($0.181\%$ adapt, $0.530\%$ test). NY (Queens 2018, downsampled $2\times$ from $0.15\text{ m}$) splits spatially into western `adapt` and eastern `test` halves.

**Table 1:** Source (CA) and target (CT, NY) dataset splits ($\ge 50\text{ m}$ spatial buffers). CA train is split into $L=60$ ($20\%$) labeled and $U=240$ ($80\%$) unlabeled tiles (seed $42$).

| Domain | Role | Split Composition | Resolution / Size | PV Pixel Share |
| :--- | :--- | :--- | :---: | :---: |
| **CA** (Bradbury et al., 2016) | Source | Train $300$ (Fresno; $L=60, U=240$); Val $87$ ($85$ Stockton, $2$ Fresno); Test $76$ ($50$ Oxnard, $18$ Modesto, $8$ Fresno) | $0.3\text{ m}$ (Oxnard $0.3048\text{ m}$) / $5000^2$ ($6000\times 4000$) | Train $0.077\%$, Val $0.064\%$, Test $0.086\%$ |
| **CT** (Hu et al., 2022) | Target 1 | Adapt $54$ ($9$ empty); Test $30$; $3$ buffer tiles removed | $\approx 0.3\text{ m}$ / $2541\times 2541$ | Adapt $0.181\%$, Test $0.530\%$ |
| **NY** (Queens) | Target 2 | Adapt $297$ ($106$ empty, west); Test $336$ ($82$ empty, east); $34$ buffer tiles | $0.3048\text{ m}$ ($2\times$ downsampled) / $2500\times 2500$ | Adapt $0.108\%$, Test $0.095\%$ |

### 3.2 Architecture and TPU Normalization Stability

All arms use MMSegmentation 1.2.2 (MMSegmentation Contributors, 2020) `EncoderDecoder` U-Net (`fcn_unet_s5-d16`: $5$ encoder stages $64\to 128\to 256\to 512\to 1024$, $4$ `InterpConv` decoder blocks, main `FCNHead`, and half-resolution auxiliary `FCNHead` with dropout $0.1$; $29.06\text{M}$ parameters). Supervised loss is $\mathcal{L}_{\text{sup}} = \mathcal{L}_{\text{CE}}(\hat{y}_{\text{main}}, y) + 0.4\,\mathcal{L}_{\text{CE}}(\hat{y}_{\text{aux}}, y)$, ignoring padding pixels ($255$).

#### GroupNorm Fix for TPU BatchNorm Corruption
On the course TPU (`torch 2.6.0`, `torch_xla 2.6.0`), BatchNorm running variances turned negative within $20$ steps ($4$ layers, min $-1.58$), causing `NaN` eval predictions ($\text{IoU} = 0$) even on CPU. A custom float32 two-pass `StableBatchNorm2d` still developed negative variances in $2$ layers by step $1{,}600$, echoing earlier negative AdamW second moments. Replacing BatchNorm with $32$-group GroupNorm (Wu & He, 2018) eliminated running statistics and immediately restored valid evaluation (arm **A** reached $0.207$ CA val IoU at step $2{,}000$). Consequently, the planned AdaBN arm (**B-BN**) was cancelled.

### 3.3 Three-Protocol Experimental Design and Training Recipe

#### Protocol 1 (Source-Only: A, B, C, D, E, B-continued)
No CT/NY images are accessed.
* **A** trains with $\mathcal{L}_{\text{sup}}$ on CA $L$ ($60$ tiles); **E** trains on all $300$ CA train tiles. Supervised arms (**A**, **C**, **E**) also maintain EMA weights ($\theta_{\text{EMA}} \leftarrow 0.99\,\theta_{\text{EMA}} + 0.01\,\theta$) as their evaluation model so **B** vs. **A** isolates unlabeled data rather than weight averaging.
* **B** applies Mean Teacher (Tarvainen & Valpola, 2017) on CA $L+U$: each unlabeled crop gets pixel-aligned weak ($\pm 10\%$ color jitter) and strong ($\pm 40\%$ jitter + Gaussian blur, $p=0.5$) views; teacher predictions on the weak view with confidence $\ge \tau$ ($\tau=0.95$ for both classes) supervise the student on the strong view via:

$$\mathcal{L} = \mathcal{L}_{\text{sup}} + \lambda_u(t)\,\mathcal{L}_{\text{unsup}}, \qquad \lambda_u(t) = \lambda_u^{\max}\min\!\left(1, t/T_{\text{ramp}}\right)$$

* **C** pretrains only the encoder on CA $L+U$ via SimCLR (Chen et al., 2020) (crops $45\%\text{--}100\%$ of shorter side resized to $512$, GAP $1024\to 256\to 128$ projector, NT-Xent $\tau=0.5$, batch size $4$ giving $6$ negatives/sample, SGD $\text{lr}=0.01$, $m=0.9$, $200$-step warm-up, $4{,}000$ steps), then fine-tunes on CA $L$.
* **D** initializes Mean Teacher from **C**'s encoder with **B**'s decoder init.
* **B-continued** restarts from **B**'s teacher with a fresh SGD/LR schedule for $4{,}000$ additional Mean Teacher steps on CA $L+U$.

#### Protocol 2 (UDA: F)
**F** matches **B-continued** identically (same **B** teacher init, $4{,}000$ steps, hyperparameters) except unlabeled CA $U$ is replaced by unlabeled CT and NY `adapt` tiles alternated $1:1$ (no target masks read). Comparing $\mathbf{F} - \mathbf{B\text{-continued}}$ isolates target unlabeled imagery. Both evaluate the final-step teacher (CA val selection also chose step $4{,}000$).

#### Protocol 3 (Few-Label Target Fine-Tuning: Experiment G)
All seven CA models (**A**–**F**, **B-continued**) plus random initialization (**scratch**) are fine-tuned separately on CT and NY using $k\in\{5,10,20\}$ nested, stratified target `adapt` tiles preserving empty-tile ratios (CT: $4/8/17$ PV + $1/2/3$ empty; NY: $3/6/13$ PV + $2/4/7$ empty) for $1{,}000$ supervised SGD steps, evaluating last-step EMA weights on target test sets and (at $k=10$) on CA test for forgetting.

#### Untuned Settings and Evaluation
Because early BatchNorm tuning was void and post-fix $200$-step runs all gave $0.0$ CA val IoU, all formal stages share standard untuned MMSegmentation settings: SGD ($\text{lr}=0.01$, momentum $0.9$—a $60$-step CPU check showed $98.4\%$ PV recall at $m=0.9$ vs. $0.2\%$ at $m=0$—weight decay $10^{-4}$, poly power $0.9$), $512\times 512$ crops, batch $4$ ($+4$ unlabeled), $4{,}000$ steps/stage (seed $42$), $\lambda_u^{\max}=1.0$, $T_{\text{ramp}}=750$ (**B**/**D**) or $500$ (**B-continued**/**F**), and foreground-centered cropping ($p_{\text{fg}}=0.5$, $\pm 128\text{ px}$ jitter) on labeled branches only. Full-image sliding-window inference ($512$, stride $256$, threshold $0.5$) yields pooled PV IoU (primary), precision, recall, and $8$-connected array-level metrics ($\ge 50\%$ overlap). Test-set sampling uncertainty (for seed $42$) is measured via $95\%$ CIs from $1{,}000$ paired spatial-block bootstrap resamples ($31$ $3\times 3\text{ km}$ CA cells, $25$ CT blocks, $28$ $3\times 3\text{ km}$ NY cells).

---

## 4. Experiments

### 4.1 Protocols 1 & 2: Semi-/Self-Supervision, Cross-State Transfer, and UDA

**Table 2** and **Figure 1** (`figures/fig1_protocols12.pdf`) summarize Protocols 1 and 2 on the held-out CA, CT, and NY test sets.

> **Figure 1 (`figures/fig1_protocols12.pdf`):** **Protocols 1 & 2 (seed 42).** (a) Pooled PV IoU on CA, CT, and NY test sets with $95\%$ spatial-block bootstrap CIs (**E\*** = full-label reference). (b) Paired $\Delta\text{IoU}$; filled circles mark $95\%$ CIs excluding zero.

**Table 2:** Protocols 1 & 2 held-out test results (seed $42$). Primary metric is pooled PV IoU; precision (Prec.) and recall (Rec.) reveal domain-specific error modes. **Bold** paired $\Delta$ indicates $95\%$ bootstrap CI excluding zero.

| Exp. | Prot. | CA IoU ($n=76$) | CA Prec. | CA Rec. | CT IoU ($n=30$) | CT Prec. | CT Rec. | NY IoU ($n=336$) | NY Prec. | NY Rec. | CT/NY Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** ($60$ L, sup.) | 1 | $0.239$ | $0.323$ | $0.480$ | $0.121$ | $0.920$ | $0.122$ | $0.057$ | $0.149$ | $0.083$ | $0.089$ |
| **B** ($60$ L + $240$ U) | 1 | $0.265$ | $0.390$ | $0.454$ | $0.086$ | $0.894$ | $0.087$ | $0.066$ | $0.235$ | $0.084$ | $0.076$ |
| **C** (SimCLR + sup.) | 1 | $0.233$ | $0.314$ | $0.476$ | $0.098$ | $0.852$ | $0.100$ | $0.057$ | $0.180$ | $0.077$ | $0.078$ |
| **D** (SimCLR + MT) | 1 | $0.239$ | $0.696$ | $0.267$ | $0.082$ | $0.953$ | $0.082$ | $0.044$ | $0.496$ | $0.046$ | $0.063$ |
| **E** ($300$ L, ref.) | 1 | $0.255$ | $0.467$ | $0.359$ | $0.109$ | $0.968$ | $0.109$ | **$0.106$** | $0.164$ | $0.230$ | **$0.108$** |
| **B-cont.** ($+4\text{k}$ CA) | 1 | $0.279$ | $0.389$ | $0.495$ | **$0.128$** | $0.877$ | $0.131$ | $0.078$ | $0.296$ | $0.095$ | $0.103$ |
| **F** ($+4\text{k}$ CT/NY UDA) | 2 | $0.287$ | $0.479$ | $0.417$ | $0.071$ | $0.971$ | $0.071$ | $0.038$ | $0.568$ | $0.039$ | $0.054$ |

#### Key Paired $\Delta\text{IoU}$ Comparisons ($95\%$ Bootstrap CI)

| Comparison | CA $\Delta$ [95% CI] | CT $\Delta$ [95% CI] | NY $\Delta$ [95% CI] |
| :--- | :---: | :---: | :---: |
| **B** $-$ **A** (MT on CA) | **$+0.026$** [$+0.001, +0.045$] | $-0.034$ [$-0.090, +0.039$] | **$+0.010$** [$+0.002, +0.017$] |
| **C** $-$ **A** (SimCLR) | $-0.006$ [$-0.040, +0.024$] | $-0.023$ [$-0.073, +0.116$] | $+0.000$ [$-0.011, +0.010$] |
| **D** $-$ **B** (SimCLR+MT) | $-0.027$ [$-0.084, +0.026$] | $-0.004$ [$-0.070, +0.082$] | **$-0.023$** [$-0.035, -0.007$] |
| **B-cont.** $-$ **B** ($+4\text{k}$ CA) | $+0.013$ [$-0.022, +0.056$] | **$+0.042$** [$+0.003, +0.126$] | **$+0.012$** [$+0.004, +0.018$] |
| **F** $-$ **B-cont.** (UDA) | $+0.008$ [$-0.030, +0.040$] | **$-0.058$** [$-0.199, -0.013$] | **$-0.040$** [$-0.048, -0.030$] |

#### Q1 & Q2: Mean Teacher Helps on CA; Small-Batch SimCLR Does Not
Mean Teacher (**B**, $0.265$) improves over **A** ($0.239$) by $+0.026$ (CI $[+0.001, +0.045]$) on CA and $+0.010$ ($[+0.002, +0.017]$) on NY, mainly by lifting precision ($0.323 \to 0.390$ on CA). CA city breakdowns show that pooled IoU reflects cross-city shift: **A** reaches $0.453$ on Fresno ($8$ tiles) and $0.312$ on Modesto ($18$), but $0.205$ on Oxnard ($50$), where **B** gains $+0.035$. SimCLR adds no benefit ($\mathbf{C} - \mathbf{A} = -0.006$; $\mathbf{D} - \mathbf{B} = -0.027$) and hurts NY transfer ($\mathbf{D} - \mathbf{B} = -0.023$, CI $[-0.035, -0.007]$), reflecting its tiny batch size ($6$ negatives/sample) and CA-only imagery. Full-label **E** ($0.255$ CA, selected at step $2{,}000$ on Stockton val) achieves the best Protocol 1/2 NY score ($0.106$, recall $0.230$).

#### Q3 & Q4: Cross-State Error Modes and Why Naive UDA Hurt
Zero-shot transfer drops from $0.23\text{--}0.29$ (CA) to $0.07\text{--}0.13$ (CT) and $0.04\text{--}0.11$ (NY) via opposite error modes: **CT** exhibits high precision ($0.852\text{--}0.971$) but severe under-detection (recall $0.071\text{--}0.131$, array recall $0.025\text{--}0.116$), whereas **NY** suffers widespread false alarms on dense urban roofs and textured structures (precision $0.149\text{--}0.296$ for **A**–**C**, **E**, **B-continued**; only $1\text{--}17$ of $82$ empty tiles clean). Continuing Mean Teacher on CA (**B-continued**) boosts both targets over **B** (CT $+0.042$, NY $+0.012$; both CIs exclude zero), whereas switching unlabeled data to CT/NY (**F**) degrades both relative to **B-continued**: CT $-0.058$ ($[-0.199, -0.013]$) and NY $-0.040$ ($[-0.048, -0.030]$). Training logs pinpoint the cause: in the second half of **F** under $\tau=0.95$, only $0.0001\%$ (CT) and $0.0002\%$ (NY) of confident pseudo-labels were PV ($99\%$ of steps had zero PV pseudo-labels; true shares $0.181\%$/$0.108\%$). Thus **F** overwhelmingly enforced background consistency on target textures: on NY, precision nearly doubled ($0.296 \to 0.568$; empty tiles clean $17/82 \to 48/82$), but recall collapsed ($0.095 \to 0.039$).

---

### 4.2 Protocol 3: Few-Label Target Fine-Tuning (Experiment G)

**Table 3** and **Figure 2** (`figures/fig2_protocol3.pdf`) report Protocol 3 results (`finetune_v3.1`).

> **Figure 2 (`figures/fig2_protocol3.pdf`):** **Protocol 3 few-label target fine-tuning (Experiment G, seed 42).** (a) Target test PV IoU before ($k=0$, ticks) vs. after $k=10$ fine-tuning across all $8$ starting points; `scratch` collapses to $0.000$ on NY. (b) Label-budget scaling ($k\in\{0,5,10,20\}$) for **B+FT** vs. **scratch+FT**; dotted lines mark naive UDA (**F**).

**Table 3:** Protocol 3 (**Experiment G**) after $1{,}000$ fine-tuning steps on $k$ stratified target tiles (seed $42$). $\Delta$ is relative to the same model before fine-tuning; **bold** indicates $95\%$ bootstrap CI excluding zero. CA $\Delta$ measures source forgetting at $k=10$.

| Source Init | $k$ | CT IoU | CT $\Delta$ | CT Prec. / Rec. | CT $\to$ CA $\Delta$ | NY IoU | NY $\Delta$ | NY Prec. / Rec. | NY $\to$ CA $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **scratch** | $5$ | $0.210$ | — | $0.839$ / $0.219$ | — | $0.000$ | — | $0.000$ / $0.000$ | — |
| **scratch** | $10$ | $0.250$ | — | $0.818$ / $0.265$ | ($0.124$) | $0.000$ | — | $0.000$ / $0.000$ | ($0.000$) |
| **scratch** | $20$ | $0.255$ | — | $0.798$ / $0.272$ | — | $0.000$ | — | $0.000$ / $0.000$ | — |
| **A** | $10$ | $0.320$ | **$+0.199$** | $0.876$ / $0.335$ | $-0.005$ | $0.136$ | **$+0.080$** | $0.637$ / $0.148$ | $+0.039$ |
| **B** | $5$ | $0.318$ | **$+0.231$** | $0.901$ / $0.329$ | — | $0.070$ | $+0.004$ | $0.499$ / $0.076$ | — |
| **B** | $10$ | $0.215$ | **$+0.129$** | $0.815$ / $0.226$ | $-0.027$ | $0.152$ | **$+0.086$** | $0.657$ / $0.165$ | $+0.005$ |
| **B** | $20$ | **$0.361$** | **$+0.275$** | $0.868$ / $0.382$ | — | **$0.202$** | **$+0.135$** | $0.582$ / $0.236$ | — |
| **C** | $10$ | $0.173$ | $+0.074$ | $0.762$ / $0.183$ | **$-0.066$** | $0.086$ | **$+0.029$** | $0.475$ / $0.095$ | $+0.031$ |
| **D** | $10$ | $0.283$ | **$+0.201$** | $0.871$ / $0.295$ | $+0.014$ | $0.110$ | **$+0.066$** | $0.543$ / $0.121$ | $+0.019$ |
| **E** | $10$ | $0.336$ | **$+0.227$** | $0.888$ / $0.351$ | $-0.055$ | $0.131$ | $+0.025$ | $0.519$ / $0.150$ | $-0.011$ |
| **B-cont.** | $10$ | $0.233$ | **$+0.105$** | $0.810$ / $0.247$ | $-0.057$ | $0.146$ | **$+0.069$** | $0.671$ / $0.158$ | $+0.024$ |
| **F** | $10$ | $0.185$ | **$+0.114$** | $0.789$ / $0.195$ | $-0.090$ | $0.154$ | **$+0.116$** | $0.692$ / $0.165$ | $+0.015$ |

#### Few Target Labels Beat Naive UDA and Prevent Scratch Collapse
With only $k=10$ target tiles, CT IoU jumps to $0.336$ (**E+FT**, $+0.227$, CI $[+0.175, +0.371]$) and $0.320$ (**A+FT**, $+0.199$), tripling recall ($0.10\to 0.35$) while keeping precision near $0.88$. Even $k=5$ CT tiles on **B** ($0.318$) beat naive UDA **F** ($0.071$) by $+0.247$ ($[+0.147, +0.475]$), and $k=20$ reaches $0.361$ ($+0.290$ over **F**). On NY, $k=10$ tiles more than double IoU for **F+FT** ($0.154$, $+0.116$), **B+FT** ($0.152$, $+0.086$), and **B-continued+FT** ($0.146$, $+0.069$), while $k=20$ pushes **B+FT** to $0.202$ ($+0.164$ over **F**). Crucially, **scratch** collapses completely on NY ($0.000$ IoU at $k=5, 10, 20$) under $0.108\%$ PV sparsity and $36\%$ empty tiles, proving CA pretraining is indispensable; on CT, **scratch** reaches $0.250$ at $k=10$ yet still trails **E+FT** by $-0.086$ (CI $[-0.105, -0.050]$).

#### UDA Recovery on NY and Asymmetric Source Forgetting
Notably, although **F** was worst zero-shot on NY ($0.038$), **F+FT** achieves the highest $k=10$ NY IoU ($0.154$, precision $0.692$), erasing its deficit to **B-continued** ($+0.047$ relative recovery, CI $[+0.036, +0.061]$). Thus **F**'s NY background consistency shifted the decision boundary conservatively without harming features, and $10$ NY labels quickly recalibrated it. We also observe a single-seed dip for **B+FT** on CT at $k=10$ ($0.215$ vs. $0.318$ at $k=5$ and $0.361$ at $k=20$), reflecting last-step EMA variance without target val selection. Finally, source forgetting is asymmetric: CT fine-tuning mildly lowers CA IoU ($-0.005$ to $-0.090$), whereas NY fine-tuning preserves or improves CA IoU for six of seven arms (**B-continued+FT** and **F+FT** both reach $0.302$ on CA) because hard NY urban roofs sharply boost CA precision (e.g., **A**: $0.323 \to 0.625$).

---

## 5. Limitations and Conclusion

### Limitations
1. All formal runs use a single seed ($42$), so $95\%$ bootstrap CIs quantify test-set spatial sampling uncertainty rather than retraining variance.
2. Stages ran for $4{,}000$ steps (vs. $8{,}000$ planned) with untuned common-practice settings; our negative UDA finding specifically reflects uniform $\tau_{\text{pv}}=0.95$ starving PV pseudo-labels.
3. Annotation conventions differ across CA, CT, and NY, and pixel IoU measures mask agreement rather than installed capacity ($\text{kW}$).

### Conclusion
Under extreme foreground sparsity ($<0.1\%$ PV) and cross-state shift, replacing BatchNorm with GroupNorm stabilizes TPU U-Net training; Mean Teacher on unlabeled source imagery improves cross-city CA IoU ($+0.026$) while small-batch SimCLR does not; naive high-threshold Mean Teacher UDA hurts both unseen targets ($-0.058$ CT, $-0.040$ NY) by collapsing PV pseudo-labels; and fine-tuning CA-pretrained models on just $10\text{--}20$ target tiles yields large target gains ($0.361$ CT, $0.202$ NY), prevents scratch collapse on NY, and unlocks UDA's conservative NY features without CA forgetting. Class-balanced or lowered PV pseudo-label thresholds and multi-seed, full-budget runs are the clearest next steps.

---

## Code Repository

Project GitHub Link: [https://github.com/Parautilitarian/Roof-Solar-Segmentation](https://github.com/Parautilitarian/Roof-Solar-Segmentation)