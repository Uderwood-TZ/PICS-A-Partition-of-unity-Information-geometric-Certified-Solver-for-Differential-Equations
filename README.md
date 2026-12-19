<div align="center">

<img src="assets/pics-hero.svg" alt="PICS — Partition-of-unity Information-geometric Certified Solver" width="100%" />

<h1>PICS</h1>
<p><strong>A Partition-of-unity Information-geometric Certified Solver for Coupled Partial Differential Equations</strong></p>

[![arXiv](https://img.shields.io/badge/arXiv-2603.21271-B31B1B?style=flat-square)](https://arxiv.org/abs/2603.21271)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.camwa.2026.09.026-0C8290?style=flat-square)](https://doi.org/10.1016/j.camwa.2026.09.026)
![PyTorch](https://img.shields.io/badge/PyTorch-neural%20PDE%20solver-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Benchmarks](https://img.shields.io/badge/Benchmarks-3%20coupled%20PDEs-3478C4?style=flat-square)
[![GitHub stars](https://img.shields.io/github/stars/Uderwood-TZ/PICS-A-Partition-of-unity-Information-geometric-Certified-Solver-for-Differential-Equations?style=flat-square)](https://github.com/Uderwood-TZ/PICS-A-Partition-of-unity-Information-geometric-Certified-Solver-for-Differential-Equations/stargazers)

**Ze Tao · Hongfu Zhou · Hanbing Liang · Fujun Liu**

📄 **Published in *Computers & Mathematics with Applications*, 222 (2026), 201–222.**

[Journal Paper](https://doi.org/10.1016/j.camwa.2026.09.026) · [arXiv](https://arxiv.org/abs/2603.21271) · [Highlights](#highlights) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Citation](#citation)

</div>

---

## ✨ Overview

**PICS** is a structure-preserving neural solver framework for coupled partial differential equations (PDEs). It combines a geometry-aware partition-of-unity representation, restricted differential coordinates, residual-risk control and certificate-guided sampling to recover coupled physical fields in regions with localized geometric structure and challenging closure terms.

The study compares PICS with PINN, DGM and DRM on three controlled two-dimensional benchmark systems with known analytic reference solutions. The reported numerical results indicate more consistent cross-field recovery at the benchmark scale. See the [published paper](https://doi.org/10.1016/j.camwa.2026.09.026) and [preprint](https://arxiv.org/abs/2603.21271) for the mathematical construction and full evaluation.

<div align="center">
<table>
<tr>
<td align="center"><strong>3</strong><br/>Coupled PDE benchmarks</td>
<td align="center"><strong>5</strong><br/>Physical fields</td>
<td align="center"><strong>4</strong><br/>Compared solvers</td>
<td align="center"><strong>4</strong><br/>Error metrics</td>
</tr>
</table>
</div>

<a name="highlights"></a>

## 🚀 Method highlights

| Component | Scientific role |
| --- | --- |
| **Partition-of-unity representation** | Uses fixed gates and local approximation families to accommodate interface-sensitive geometry. |
| **Structural admissibility** | Builds incompressibility into the latent streamfunction construction for the studied benchmark systems. |
| **Restricted jet prolongation** | Retains the differential coordinates required by each PDE closure. |
| **Information-geometric residual treatment** | Balances coupled residual channels and incorporates an entropic tail-risk term. |
| **Certificate-guided measure transport** | Redistributes empirical sampling effort using evolving residual and certificate diagnostics. |

<div align="center">
  <img width="950" alt="Figure 1 — PICS solver framework from the original study" src="https://github.com/user-attachments/assets/787bf5ea-62ce-460f-81a1-bc390e6e6162" />
  <br/><sub>Figure 1. PICS framework. <a href="F1.png">Repository figure</a> · <a href="https://arxiv.org/abs/2603.21271">Paper</a></sub>
</div>

<a name="benchmarks"></a>

## 📊 Benchmark gallery

The three cases evaluate recovery of the velocity components $u, v$, pressure $p$, electrostatic potential $\phi$, and temperature $T$ in controlled coupled PDE settings. The repository includes predictions, analytic references, error maps, learning curves and runtime logs for PICS and the three baselines.

| Case | Benchmark configuration | Paper figure | Results |
| --- | --- | --- | --- |
| **Case 1** | Interface-sensitive coupled recovery | [Figure 2](F2.pdf) | [Field and error comparison](replot_like_uploaded_sample_v10/case01_suite_plus_error_with_loss.png) |
| **Case 2** | Thermo-viscous transport with Leray regularization | [Figure 3](F3.pdf) | [Field and error comparison](replot_like_uploaded_sample_v10/case02_suite_plus_error_with_loss.png) |
| **Case 3** | Pressure-gradient regularization and screened electrostatic coupling | [Figure 4](F4.pdf) | [Field and error comparison](replot_like_uploaded_sample_v10/case03_suite_plus_error_with_loss.png) |

<table>
<tr>
<td align="center" width="33%"><a href="replot_like_uploaded_sample_v10/case01_suite_plus_error_with_loss.pdf"><img src="replot_like_uploaded_sample_v10/case01_suite_plus_error_with_loss.png" width="320" alt="Case 1 field reconstruction and errors" /></a><br/><strong>Case 1</strong></td>
<td align="center" width="33%"><a href="replot_like_uploaded_sample_v10/case02_suite_plus_error_with_loss.pdf"><img src="replot_like_uploaded_sample_v10/case02_suite_plus_error_with_loss.png" width="320" alt="Case 2 field reconstruction and errors" /></a><br/><strong>Case 2</strong></td>
<td align="center" width="33%"><a href="replot_like_uploaded_sample_v10/case03_suite_plus_error_with_loss.pdf"><img src="replot_like_uploaded_sample_v10/case03_suite_plus_error_with_loss.png" width="320" alt="Case 3 field reconstruction and errors" /></a><br/><strong>Case 3</strong></td>
</tr>
</table>

Click a panel to view its full-resolution PDF. Aggregate MAE, MSE, RMSE, relative $L^2$ error and runtime comparisons are reported in Tables 1–2 of the paper. The current validation covers two-dimensional, analytically tractable benchmark families.

<a name="quick-start"></a>

## ⚡ Quick start

The repository contains PyTorch training scripts, saved benchmark data and plotting utilities. Text-based data files are tracked by Git LFS.

### 1. Download the code and data

```bash
git lfs install
git clone https://github.com/Uderwood-TZ/PICS-A-Partition-of-unity-Information-geometric-Certified-Solver-for-Differential-Equations.git
cd PICS-A-Partition-of-unity-Information-geometric-Certified-Solver-for-Differential-Equations
git lfs pull
```

### 2. Prepare the Python environment

The training scripts import NumPy, PyTorch and Matplotlib. The aggregate plotting script also imports Pillow.

```bash
python -m pip install numpy matplotlib pillow
python -m pip install torch
```

For a CUDA-enabled installation appropriate to your system, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 3. Run PICS

The released PICS scripts accept `--seed` (default `1234`) and `--device`. CUDA is selected automatically when available. Run from the corresponding method directory so the script writes to its intended relative output folder.

```bash
cd "case 1/PICS"
python pics_case01.py --seed 1234
cd ../..

cd "case 2/PICS"
python pics_case03.py --seed 1234
cd ../..

cd "case 3/PICS"
python pics_case3.py --seed 1234
cd ../..
```

> [!NOTE]
> The scripts write the generated `figs/`, `data/` and `logs/` folders relative to their run directory. Use a separate checkout for new training runs if you want to preserve the supplied benchmark outputs. Case 2 and Case 3 scripts retain their internal output names `case09` and `case10`, respectively.

### All solver entry points

| Benchmark | PICS | PINN | DGM | DRM |
| --- | --- | --- | --- | --- |
| Case 1 | [pics_case01.py](case%201/PICS/pics_case01.py) | [pinn_case01.py](case%201/PINN/pinn_case01.py) | [dgm_case01.py](case%201/DGM/dgm_case01.py) | [drm_case01.py](case%201/DRM/drm_case01.py) |
| Case 2 | [pics_case03.py](case%202/PICS/pics_case03.py) | [pinn_case09.py](case%202/PINN/pinn_case09.py) | [dgm_case09.py](case%202/DGM/dgm_case09.py) | [drm_case09.py](case%202/DRM/drm_case09.py) |
| Case 3 | [pics_case3.py](case%203/PICS/pics_case3.py) | [pinn_case3.py](case%203/PINN/pinn_case3.py) | [dgm_case10.py](case%203/DGM/dgm_case10.py) | [drm_case10.py](case%203/DRM/drm_case10.py) |

### Regenerate comparison plots from saved results

From the repository root, after downloading the LFS data:

```bash
python replot_all_cases_like_sample_v11.py
```

The script writes comparison figures to [`replot_like_uploaded_sample_v10/`](replot_like_uploaded_sample_v10/). This provides a starting point for examining or reproducing the visual comparisons from the supplied results.

<a name="citation"></a>

## 📝 Citation

If PICS is relevant to your work, please cite the published paper:

```bibtex
@article{tao2026pics,
  title   = {PICS: A partition-of-unity information-geometric certified solver for coupled partial differential equations},
  author  = {Tao, Ze and Zhou, Hongfu and Liang, Hanbing and Liu, Fujun},
  journal = {Computers \& Mathematics with Applications},
  volume  = {222},
  pages   = {201--222},
  year    = {2026},
  doi     = {10.1016/j.camwa.2026.09.026}
}
```

<details>
<summary><strong>Original arXiv BibTeX citation</strong></summary>

```bibtex
@misc{tao2026picspartitionofunityinformationgeometriccertified,
      title={PICS: A Partition-of-unity Information-geometric Certified Solver for Coupled Partial Differential Equations},
      author={Ze Tao and Hongfu Zhou and Hanbing Liang and Fujun Liu},
      year={2026},
      eprint={2603.21271},
      archivePrefix={arXiv},
      primaryClass={physics.comp-ph},
      url={https://arxiv.org/abs/2603.21271},
}
```

</details>

---

<div align="center">

**PICS** · Scientific computing for coupled PDEs

[Read the paper](https://doi.org/10.1016/j.camwa.2026.09.026) · [Explore the benchmarks](#benchmarks) · [View the code](#quick-start)

</div>
