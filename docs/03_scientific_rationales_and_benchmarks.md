# Scientific Rationales, Benchmark Methodology & Empirical Findings

*Authoritative consolidated scientific rationale document for **3D Self-Supervised Latent Representation Learning for Volumetric Brain Tumor MRI Segmentation** (`thesis_3d`).*

---

## 1. Executive Summary: Core Research Findings

On the **BraTS 2024 GLI** benchmark under the official three-region protocol (**Whole Tumor [WT]**, **Tumor Core [TC]**, and **Enhancing Tumor [ET]**), we evaluate eight model configurations on the held-out test split ($N=242$ patient volumes):

| Model Architecture | Encoder Backbone | Decoder Type | Mean Dice (WT/TC/ET) | WT Dice | TC Dice | ET Dice | 5% Low-Data Mean Dice | 1% Low-Data Mean Dice | Latency (128³) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3D nnU-Net** | DynUNet CNN | Deep Supervised | **70.86%** | **84.47%** | **64.35%** | **63.76%** | 52.49% | 43.32% | 1089.66 ms |
| **3D Residual UNet** | ResUNet CNN | Residual 3D | 65.83% | 81.99% | 57.87% | 57.64% | 49.64% | 29.64% | **488.82 ms** |
| **3D VisReg JEPA (FPN)** | 3D ViT (JEPA Pretrained) | Multi-Scale FPN | 67.05% | 82.38% | 59.63% | 59.15% | 51.17% | 29.02% | 1274.80 ms |
| **3D VisReg UNETR** | 3D ViT (JEPA Pretrained) | UNETR Hybrid | 69.66% | 84.11% | 62.56% | 62.30% | **56.00%** *(Top Result)* | **49.75%** *(Top Result)* | 1347.52 ms |
| **3D ViT-FPN (Scratch)** | 3D ViT (From Scratch) | Multi-Scale FPN | 66.13% | 81.27% | 58.84% | 58.29% | 45.29% | 32.36%* | 1181.68 ms |
| **3D ViT-UNETR (Scratch)** | 3D ViT (From Scratch) | UNETR Hybrid | 68.19% | 82.66% | 61.10% | 60.80% | 52.46% | 44.13% | 1343.26 ms |
| **3D VisReg UNETR (Frozen)** | 3D ViT (JEPA Pretrained & Frozen) | UNETR Hybrid | 69.34% | 83.29% | 62.38% | 62.35% | 52.51% | 48.49% | 1446.23 ms |
| **3D VisReg FPN (Frozen)** | 3D ViT (JEPA Pretrained & Frozen) | Multi-Scale FPN | 63.18% | 80.39% | 54.84% | 54.31% | 51.99% | 26.81% | 1629.77 ms |

### Key Scientific Takeaways ([`AGENTS.md`](../AGENTS.md)):
1. **Full Data Regime**: Supervised 3D CNNs achieve the highest overall Dice (nnU-Net: $70.86\%$ with TTA / $69.04\%$ no-TTA), followed closely by VisReg UNETR ($69.66\%$ / $68.56\%$) and Scratch UNETR ($68.19\%$ / $67.30\%$), while ResUNet achieves $65.83\%$ / $65.03\%$.
2. **Decisive Low-Data Pre-Training Advantage ($1\%$ & $5\%$ Data) & Empirical Crossover ($10\%\text{--}25\%$)**: Under the converged 60-epoch low-data protocol with step-floor protection (`min_steps=250`, `min_epochs=30`, `patience=10`), at $5\%$ data ($58$ volumes) **3D VisReg UNETR achieves #1 across the entire benchmark ($\mathbf{56.00\%}$ mean Dice)**, significantly outperforming matched from-scratch ViT-UNETR ($52.46\%$, $\mathbf{+3.54\text{pp}}$ JEPA gain, $p=7.29 \times 10^{-13}$), deeply supervised 3D nnU-Net ($52.49\%$, $\mathbf{+3.51\text{pp}}$, $p=0.0029$), and 3D Residual UNet ($49.64\%$, $\mathbf{+6.36\text{pp}}$). VisReg FPN ($51.17\%$) and Frozen FPN ($51.99\%$) beat Scratch FPN ($45.29\%$) by $\mathbf{+5.88\text{pp}}$ and $\mathbf{+6.70\text{pp}}$. At $10\%$ data ($115$ volumes), models converge in an empirical crossover (**VisReg FPN $\mathbf{56.46\%}$**, nnU-Net $56.21\%$, Residual UNet $56.12\%$, VisReg UNETR $56.00\%$), after which 3D nnU-Net reclaims the overall ceiling at $25\%$ ($62.84\%$) and $50\%$ ($67.33\%$).
3. **Decodability of Frozen Representations (Pure Latent vs. Hybrid Probing)**: Completely freezing the ViT backbone (`freeze_encoder=True`) demonstrates that 3D VisReg JEPA pre-training discovers spatially organized anatomical representations without backpropagation into the transformer:
   - **Pure Latent Probe (ViT-FPN: $63.18\%$ Mean Dice)**: Decodes solely from extracted transformer latents without any raw-image bypass ($80.39\%$ WT), establishing multi-scale spatial decodability of the frozen self-supervised manifold.
   - **Frozen Hybrid Probe (ViT-UNETR: $69.34\%$ Mean Dice)**: Combines frozen transformer latents with a lightweight trainable convolutional stem operating on raw inputs, reaching within $0.32\text{pp}$ of full fine-tuning ($69.66\%$) and exceeding fully trained from-scratch ViT-UNETR ($68.19\%$), highlighting architectural synergy between global latents and local edge priors.
4. **Extreme Scarcity Leadership ($1\%$ Data / 12 Volumes)**: With step-floor protection (`min_steps=250`, expanding $1\%$ to $84$ max epochs), **fine-tuned VisReg UNETR achieves #1 overall ($\mathbf{49.75\%}$ mean Dice; $67.11\%$ WT, $41.02\%$ TC, $41.13\%$ ET)**, significantly outperforming deeply supervised nnU-Net ($43.32\%$, $\mathbf{+6.43\text{pp}}$, $p=9.91 \times 10^{-8}$), Scratch UNETR ($44.13\%$, $\mathbf{+5.62\text{pp}}$, $p=2.71 \times 10^{-10}$), and 3D Residual UNet ($29.64\%$, $\mathbf{+20.11\text{pp}}$), with Frozen UNETR ranking #2 ($\mathbf{48.49\%}$). *Note: Scratch FPN's $32.36\%$ guarded mean Dice reflects $0.00\%$ tumor-only TC/ET Dice (all-zero TC/ET masks inflating guarded Dice via $21.49\%$ empty-case specificity; $\text{HD95}=154.39$); on tumor-present cases, VisReg FPN ($22.99\%$) and Frozen FPN ($22.90\%$) outperform Scratch FPN ($18.04\%$).

---

## 2. Rationale 1: Brain-Aware Masking & The SWD Air-Spike Problem

### 2.1 The Biophysical Anatomy of 3D Brain MRI
Skull-stripped brain parenchyma occupies only **$27\%\text{--}40\%$** of a $128^3$ volumetric cube; the remaining $\approx 56\%$ is empty air (constant zeros). Uniform random masking inherited from 2D methods allocates over half of all context and target patches to empty air:
- Air patches produce constant zero tokens, yielding trivial prediction loss ($\approx 0.0201$ vs. $0.1309$ for brain tissue).
- Every air target wastes optimizer gradient steps learning trivial identity representations.

### 2.2 The Sliced-Wasserstein Distance (SWD) Air-Spike
VISReg projects standardized batch representations onto $M=1024$ 1D unit directions and matches them against standard Gaussian quantiles $\mathcal{N}(0, 1)$. When constant air tokens enter the loss:
- Identical air tokens form a sharp **Dirac delta spike** adjacent to the continuous brain representation cloud.
- The shape penalty spends massive gradient energy attempting to force the zero spike into a Gaussian bell curve instead of organizing biological brain tissue features:
  - Synthetic test: Scale loss increased from $0.0011 \to 0.0253$ (**$23\times$**); Shape loss increased from $0.0043 \to 0.0811$ (**$19\times$**).

### 2.3 The Architectural Solution
1. **Tissue Rejection Sampling**: Target sampling evaluates tissue fraction via `brain_mask` and accepts cuboids meeting proportional tissue thresholds ($\ge \max(2, \lfloor 0.25 \times \text{vol} \rfloor)$).
2. **Tissue-Only SWD Filtering**: Batch tokens are filtered to tissue-containing rows before regularizer evaluation. Air tokens are excluded from SWD moment matching, ensuring clean Gaussian organization of biological tissue.

---

## 3. Rationale 2: Decoupled Validation & HD95 Bottleneck Elimination

### 3.1 The 13-Minute Validation Freeze
Early in training, unconverged models (e.g., 3D UNet without deep supervision, validation Dice $\approx 0.04$) produce diffuse, speckled noise throughout the $128^3$ volume.
- Computing 95th Percentile Hausdorff Distance (HD95) extracts morphological boundaries via binary erosion:
  ```python
  eroded_p = binary_erosion(pred_mask, structure=struct_26)
  pts_p = np.argwhere(pred_mask ^ eroded_p)
  ```
- A compact converged lesion generates $\approx 1,000$ boundary points (KD-tree query takes $<1\,\text{ms}$).
- Speckled noise turns every noise voxel into a border, producing **$200,000\text{--}500,000$ boundary points**. Constructing `scipy.spatial.cKDTree` on 500k points takes **$3.8\,\text{s}$ per volume**, freezing validation for **$13\text{ minutes}$** on CPU while the GPU sits idle at 0%.

### 3.2 The Decoupling Strategy
- During training epochs, validation monitors volumetric **Dice and IoU** only (execution time: $<42\,\text{s}$).
- Intensive HD95 evaluation is decoupled and computed exclusively during final test-set evaluation ([`scripts/evaluate_3d.py`](file:///Users/hanriman/Documents/master/thesis/thesis_3d/scripts/evaluate_3d.py)).
- **Result**: Validation speedup of **$18.7\times$**, cutting 30-epoch training from 7.5 hours down to 1.4 hours without compromising metric fidelity.

---

## 4. Rationale 3: Full Fine-Tuning vs. Frozen Probing (Pure Latent vs. Hybrid Probing)

### 4.1 Methodological Comparison Matrix

| Evaluation Dimension | **Full Fine-Tuning (`freeze_encoder=False`)** *(Default)* | **Pure Latent Probe (ViT-FPN, `freeze_encoder=True`)** | **Frozen Hybrid Probe (ViT-UNETR, `freeze_encoder=True`)** |
| :--- | :--- | :--- | :--- |
| **Primary Scientific Question** | *"Does self-supervised pre-training provide an optimal initialization that outperforms randomly initialized baselines?"* | *"How much spatial and anatomical structure is directly decodable strictly from frozen transformer latents?"* | *"Can frozen self-supervised latents synergize with lightweight trainable high-resolution convolutional stems?"* |
| **Raw Image Bypass** | No (decodes hierarchical ViT features). | **No** (decodes strictly from frozen ViT features; zero image bypass). | **Yes** (trainable CNN stems operate at $128^3$ and $64^3$ directly on raw MRI). |
| **Fairness vs. CNN Baselines** | **Fair & Symmetric**: Both 3D nnU-Net and JEPA allow full parameter capacity to adapt to tumor margins. | **Diagnostic**: Isolates frozen representation spatial decodability without encoder adaptation. | **Architectural Synergy**: Combines frozen global transformer context with local CNN edge priors. |
| **Empirical Score (Mean Dice)** | **$69.66\%$** (UNETR) / **$67.05\%$** (FPN) | **$63.18\%$** | **$69.34\%$** |

### 4.2 Research Protocol
The primary benchmark adopts **full fine-tuning** to establish fair parity with fully supervised CNNs. Frozen probing is reserved as a mechanistic ablation to assess out-of-the-box spatial decodability and architectural synergy.

### 4.3 Empirical Probing & Latent Geometry Results
Empirical evaluation on the held-out test split ($N=242$ volumes) demonstrates the quality of frozen representations:
- **Pure Latent Probe (Frozen VisReg FPN)**: Achieves **$63.18\%$ Mean Dice** ($80.39\%$ WT, $54.84\%$ TC, $54.31\%$ ET). Because the FPN decoder possesses no raw-image bypass, this confirms that 3D VisReg JEPA discovers spatially decodable anatomical representations without encoder adaptation.
- **Frozen Hybrid Probe (Frozen VisReg UNETR)**: Achieves **$69.34\%$ Mean Dice** ($83.29\%$ WT, $62.38\%$ TC, $62.35\%$ ET), within $0.32\text{pp}$ of full fine-tuning ($69.66\%$) and exceeding fully trained from-scratch ViT-UNETR ($68.19\%$, $+1.15\text{pp}$). The trainable CNN stem restores sub-voxel edge gradients while leveraging frozen JEPA representations for tissue context.
- **Latent Manifold Geometry & Tissue Token Filtering**: Analysis of tissue-filtered encoder representations confirms the absence of dimensional collapse ($S^2 \to 1.0$) across pre-trained and fine-tuned ViT backbones: pre-trained frozen VisReg JEPA achieves an Effective Spectral Rank ($S^2$) of $67.71$ ($17.6\%$ of $D_{\text{enc}}=384$), fine-tuned VisReg FPN achieves $81.78$ ($21.3\%$), fine-tuned VisReg UNETR achieves $69.13$ ($18.0\%$), whereas supervised from-scratch controls achieve $46.38$ ($12.1\%$, FPN) and suffer dimensional collapse down to $30.95$ ($8.1\%$, UNETR). Filtering out background air tokens (which constitute $\approx 60\%$ of brain bounding boxes) isolates the intrinsic dimensionality of biological tissue representations from static coordinate grid embeddings.

---

## 5. Rationale 4: Hardware Dynamics & Methodological Fairness

### 5.1 Batch Size & Sequence Dynamics: Pre-Training vs. Downstream
- **Canonical Pre-Training ($B=16\text{--}32$, $8^3$ Patches)**: Operates in 1D sequence space with $N_{\text{tokens}} = 4,096$ per volume ($D=384$). Without a volumetric decoder, peak activation memory remains manageable under AMP FP16/BF16. High token counts per batch ($N = B \times 4,096 = 65,536\text{ to }131,072$ tokens) maximize statistical precision for Sliced-Wasserstein projections and empirical covariance estimation in VISReg/SigReg.
- **Downstream Segmentation ($B=4$)**: Reconstructs dense $128^3$ volumetric grids across 4 deep supervision heads, using $B=4$ across all canonical Colab benchmark runs for strict hardware parity.

### 5.2 Deep Supervision Gradient Parity
Deep supervision is enabled symmetrically across all models:
- **3D nnU-Net**: 4 built-in heads ($128^3, 64^3, 32^3, 16^3$).
- **3D Residual UNet**: 3 hooked 1×1×1 heads (`ds1`, `ds2`, `ds3`).
- **3D VisReg FPN / UNETR**: Multi-scale lateral skip heads.
- Normalized hierarchical loss weights: $w_s = 2^{-s} / \sum_{j} 2^{-j}$.

### 5.3 High-Resolution Patch Scaling ($8^3$ vs. $16^3$ Patch Size) & Benchmark Parity
When scaling the Vision Transformer patch embedding from $16^3$ down to $8^3$ voxels on high-memory hardware (e.g., NVIDIA A100 40/80 GB):
1. **Computational & Token Sequence Expansion**:
   - For an identical $128^3$ volume, $8^3$ voxel patches generate $(128/8)^3 = 16^3 = \mathbf{4,096\text{ tokens}}$ ($8\times$ longer than the $8^3 = 512$ token sequence at $16^3$ patch size).
   - Self-attention computational complexity and activation storage scale quadratically: $(4,096 / 512)^2 = \mathbf{64\times}$.
   - Anisotropic target masking scales proportionally to maintain identical physical anatomical coverage: $776$ target tokens ($18.95\%$ of 4,096) and $1,536$ context tokens ($37.5\%$).
2. **Downstream Memory and Latency Spillover**:
   - If downstream segmentation adopts the fine-grained $8^3$ encoder, lateral skip feature maps are emitted at $16^3$ spatial resolution ($8\times$ more spatial tokens per intermediate layer).
   - Backward pass activation memory under multi-scale deep supervision expands from $\approx 7.4\,\text{GB}$ to $>30\,\text{GB}$, requiring A100-tier hardware or micro-batching ($B=1$) with gradient accumulation. Downstream inference latency also increases $\approx 4\text{--}8\times$.
3. **Preserving Benchmark Fairness ([`AGENTS.md`](../AGENTS.md))**:
   - To isolate representation benefits from architectural capacity, the master benchmark evaluates all transformer models (both pre-trained VisReg JEPA and from-scratch controls) under the exact same $8^3$ patch embedding ($16^3 = 4,096$ tokens) on high-memory hardware.
   - Crucially, self-supervised JEPA is always compared directly against matched from-scratch ViT controls ($\Delta_{\text{JEPA}}$) at the same token resolution, guaranteeing that reported gains derive from SSL representations rather than transformer spatial resolution.

---

## 6. Rationale 5: Disentangling Architecture from Representation ($\Delta_{\text{JEPA}}$ vs. $\Delta_{\text{Arch}}$)

To determine whether performance differences stem from the self-supervised representation or the Vision Transformer architecture itself, we evaluate matched from-scratch controls:

$$\Delta_{\text{Total}} = \Delta_{\text{Arch}} + \Delta_{\text{JEPA}}$$

$$\Delta_{\text{Arch}} = \text{Score}(\text{ViT-Scratch}) - \text{Score}(\text{Supervised CNN})$$

$$\Delta_{\text{JEPA}} = \text{Score}(\text{VisReg JEPA}) - \text{Score}(\text{ViT-Scratch})$$

### Empirical Decomposition:
1. **Full-Data Regime ($100\%$ Labels / 1,144 Volumes, 60-Epoch Master Benchmark with TTA)**:
   - *UNETR Hybrid*: $\Delta_{\text{Arch}} = 68.19\% - 70.86\% = \mathbf{-2.67\text{pp}}$ (architectural inductive bias penalty vs. deeply supervised 3D nnU-Net); $\Delta_{\text{JEPA}} = 69.66\% - 68.19\% = \mathbf{+1.47\text{pp}}$.
   - *MultiScale FPN*: $\Delta_{\text{Arch}} = 66.13\% - 70.86\% = \mathbf{-4.73\text{pp}}$; $\Delta_{\text{JEPA}} = 67.05\% - 66.13\% = \mathbf{+0.92\text{pp}}$.
2. **Severe Scarcity Regime ($5\%$ Labels / 58 Volumes, Converged 60-Epoch Protocol)**:
   - *UNETR Hybrid*: $\Delta_{\text{Arch}} = 52.46\% - 52.49\% = \mathbf{-0.03\text{pp}}$ (vs. nnU-Net) or $\mathbf{+2.82\text{pp}}$ (vs. ResUNet $49.64\%$);
     $\Delta_{\text{JEPA}} = 56.00\% - 52.46\% = \mathbf{+3.54\text{pp}}$ ($p = 7.29 \times 10^{-13}$).
     **Net Effect**: $\Delta_{\text{Total}} = -0.03\text{pp} + 3.54\text{pp} = \mathbf{+3.51\text{pp}}$ over deeply supervised 3D nnU-Net ($p = 0.0029$), achieving #1 benchmark performance of $\mathbf{56.00\%}$.
   - *MultiScale FPN*: $\Delta_{\text{Arch}} = 45.29\% - 52.49\% = \mathbf{-7.20\text{pp}}$;
     $\Delta_{\text{JEPA}} = 51.17\% - 45.29\% = \mathbf{+5.88\text{pp}}$ ($p = 1.87 \times 10^{-25}$; Frozen FPN reaches $51.99\%$, $+6.70\text{pp}$).
3. **Crossover Regime ($10\%$ Labels / 115 Volumes)**:
   - *UNETR Hybrid*: $\Delta_{\text{Arch}} = 54.83\% - 56.21\% = \mathbf{-1.38\text{pp}}$;
     $\Delta_{\text{JEPA}} = 56.00\% - 54.83\% = \mathbf{+1.17\text{pp}}$ ($p = 7.39 \times 10^{-10}$), matching nnU-Net within $0.21\text{pp}$ ($p = 0.375$, n.s.).
   - *MultiScale FPN*: $\Delta_{\text{Arch}} = 51.31\% - 56.21\% = \mathbf{-4.90\text{pp}}$;
     $\Delta_{\text{JEPA}} = 56.46\% - 51.31\% = \mathbf{+5.15\text{pp}}$ ($p = 1.62 \times 10^{-20}$), securing #1 overall at $10\%$ ($\mathbf{56.46\%}$).
4. **High-Data Convolutional Re-Emergence ($25\%$ & $50\%$ Labels)**:
   - At $25\%$ ($286$ vols), 3D nnU-Net overtakes ($\mathbf{62.84\%}$ vs. VisReg UNETR $61.55\%$, $-1.29\text{pp}$), while $\Delta_{\text{JEPA}}$ stays strongly positive ($+4.48\text{pp}$ UNETR, $+3.14\text{pp}$ FPN).
   - At $50\%$ ($572$ vols), 3D nnU-Net leads at $\mathbf{67.33\%}$ vs. VisReg UNETR ($64.25\%$) and VisReg FPN ($63.68\%$), with $\Delta_{\text{JEPA}} = +0.36\text{pp}$ (UNETR) and $+2.35\text{pp}$ (FPN).
5. **Extreme Scarcity Regime ($1\%$ Labels / 12 Volumes, `min_steps=250`)**:
   - *UNETR Hybrid*: $\Delta_{\text{Arch}} = 44.13\% - 43.32\% = \mathbf{+0.81\text{pp}}$ (vs. nnU-Net); $\Delta_{\text{JEPA}} = 49.75\% - 44.13\% = \mathbf{+5.62\text{pp}}$ ($p = 2.71 \times 10^{-10}$). **Net Effect**: $\mathbf{+6.43\text{pp}}$ over deeply supervised 3D nnU-Net ($p = 9.91 \times 10^{-8}$) and $\mathbf{+20.11\text{pp}}$ over 3D Residual UNet ($29.64\%$), securing #1 overall ($\mathbf{49.75\%}$), followed by Frozen UNETR at #2 ($\mathbf{48.49\%}$, $+5.17\text{pp}$ vs. nnU-Net).
   - *MultiScale FPN*: On tumor-present cases (`Dice_tumor_only`), VisReg FPN ($22.99\%$; WT $58.98\%$, TC $9.99\%$, $\text{HD95}=89.82$) and Frozen FPN ($22.90\%$; WT $58.01\%$, TC $10.62\%$, $\text{HD95}=55.43$) outperform Scratch FPN ($18.04\%$; WT $54.11\%$, $0.00\%$ TC/ET, $\text{HD95}=154.39$), whose higher guarded mean Dice ($32.36\%$ vs. $29.02\%$) arises solely from empty-mask specificity on the $21.49\%$ of TC/ET-absent scans.

---

## 7. Rationale 6: Scanner Shift Robustness & Zero-Imputed Modality Dropout Parity

### 7.1 Synthetic Acquisition Artifacts (Rician Noise & $B_1$ Bias Field)
To benchmark out-of-distribution clinical robustness across scanner vendors and field strengths, models were subjected to biophysical corruptions without retraining:
1. **3D Rician Scanner Noise ($\sigma = 0.08$)**: Simulates thermal MR magnitude reconstruction noise via quadrature RF coil channels:
   $$M = \sqrt{(X_+ + \eta_1)^2 + \eta_2^2}, \quad \eta_1, \eta_2 \sim \mathcal{N}(0, \sigma^2)$$
   - *Result*: 3D nnU-Net maintains $69.25\%$ mean Dice (vs. $69.04\%$ clean baseline), VisReg UNETR achieves $68.35\%$ (a minor $-0.21\text{pp}$ drop vs. clean baseline $68.56\%$), and VisReg JEPA (FPN) maintains $66.40\%$ ($0.00\text{pp}$ drop), confirming high noise resistance.
2. **$B_1$ Radiofrequency Bias Field Inhomogeneity (Strength $0.35$)**: Multiplies tissue voxels by a smooth 2nd-order 3D spatial polynomial:
   $$X_{\text{corrupt}} = X \cdot \left(1 + \text{strength} \cdot \sum_{i+j+k \le 2} c_{ijk} x^i y^j z^k\right)$$
   - *Result*: 3D nnU-Net retains $68.62\%$, VisReg UNETR achieves $67.95\%$, and VisReg JEPA (FPN) achieves $66.47\%$, proving robust tolerance to low-frequency RF coil drift.

### 7.2 Missing Modality Triage & Modality Dropout Alignment
When evaluating emergency incomplete MRI acquisitions (e.g., FLAIR-only or T1c-only), an important interaction arises between channel dropout normalization and architecture:
1. **Historical Inverted-Dropout Confounder**:
   When training-time `RandomModalityDropout3D` rescaled surviving channels by $C / \text{keep} = 4.0$ while OOD evaluation zeroed missing channels without rescaling ($1.0\times$), the surviving channel presented only $25\%$ of expected signal amplitude at evaluation time.
2. **Architectural Contrast (InstanceNorm vs. LayerNorm)**:
   - **CNNs (`InstanceNorm3d`)**: Instance Normalization computes spatial mean and variance independently per channel ($\text{IN}(c \cdot X) \approx \text{IN}(X)$), rendering 3D nnU-Net invariant to channel-wise scalar multipliers ($82.06\%$ WT Dice on FLAIR-only scans).
   - **Vision Transformers (`LayerNorm`)**: ViT linear patch projections sum across all $C=4$ channels into token embeddings before adding static sinusoidal positional embeddings ($\mathbf{z}_{0, i} = \mathbf{W}_{\text{patch}} X_i + \mathbf{pe}_i$). Under a $4\times$ train/test scale mismatch, $\mathbf{pe}_i$ dominates the attenuated patch projection ($10.91\%$ WT).
3. **Zero-Imputed Training & Evaluation Parity (`rescale=False`)**:
   In the current codebase, [`RandomModalityDropout3D`](file:///Users/hanriman/Documents/master/thesis/thesis_3d/src/brats_jepa_3d/data/transforms.py) defaults to `rescale: bool = False` (pure zero-imputation), matching the zero-imputed missing-modality evaluation in [`scripts/evaluate_ood_3d.py`](file:///Users/hanriman/Documents/master/thesis/thesis_3d/scripts/evaluate_ood_3d.py).
