# Digital Image Processing — Team Project Catalog

### [COURSE CODE] — Digital Image Processing · [TERM] · Instructor: [INSTRUCTOR NAME]

**1 project** — Project 13, Compressed-Domain Image Classification, from the
compression-adjacent / video / security category — emphasizing image coding/compression
and allowing pretrained AI/ML components as building blocks within a classical
image-processing framework. Team size 3 · duration 9 weeks · milestones at Weeks 3/6/9
(M1 15% / M2 35% / M3 50%).

> This is the **companion catalog** to `project-instructions.md`, which covers team
> formation, compute policy, the milestone framework, student roles, LaTeX report
> templates, grading rubrics, the publication bonus track, and a dataset quick-reference
> table. Read that document first for the rules of the road — this one is just the list
> of projects to pick from. Section references below (e.g. "§9.3") point into
> `project-instructions.md`.

---

## Table of Contents

- [B. Compression-Adjacent / Video / Security (1 project)](#b-compression-adjacent--video--security-1-project) — Project 13

Each entry gives objectives, references, a public dataset, baseline, compute tier, and a
3-milestone task table (Student A / B / C, per `project-instructions.md` §5).

---

## Project Catalog (1 Project)

Every entry gives: objectives, 2–4 grounded references (real, recent where the sub-field
moves fast), a public dataset with approximate size, the baseline your results should be
compared against, a compute tier, and a 3-milestone task table. Treat the listed references
as a **starting point, not the whole literature review** — part of the M1 grade is finding
and correctly summarizing additional 2023–2026 work yourselves.

---

### B. Compression-Adjacent / Video / Security (1 project)

#### 13. Compressed-Domain Image Classification

**Objectives**
- Train a classifier operating directly on JPEG DCT coefficients (or a learned codec's latent), without full pixel-domain decoding.
- Measure accuracy/speed trade-off vs. decode-then-classify.

**References**
- Gueguen, Sergeev, Kadlec, Liu, Yosinski, "Faster Neural Networks Straight from JPEG," *NeurIPS* 2018.

**Dataset:** CIFAR-10/100 (small, standard, public) re-encoded as JPEG, or a 20-class ImageNet subset.

**Baseline:** a standard ResNet trained on decoded RGB pixels, matched for parameter count. **Compute tier:** CPU-OK / GPU-light.

| M | Wk | Student A — Data & Baseline | Student B — Model/Algorithm | Student C — Evaluation | Deliverable |
|---|---|---|---|---|---|
| 1 | 3 | JPEG-DCT extraction pipeline; dataset subset chosen | Design DCT-domain classifier architecture | Define accuracy/speed comparison protocol | Proposal + extracted-DCT demo |
| 2 | 6 | RGB-ResNet baseline trained, accuracy recorded | DCT-domain classifier, first trained checkpoint | Preliminary accuracy + speed comparison | Progress report, 1 comparison |
| 3 | 9 | Final RGB baseline (accuracy + decode+infer time) | Final DCT-domain classifier | Full accuracy-vs-speed table, ablation on which DCT bands matter | Final report, repo, demo |

---

*End of catalog. See `project-instructions.md` for team formation, compute policy, milestones, roles, LaTeX templates, rubrics, the bonus track, and the dataset quick-reference table.*