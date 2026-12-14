# FreqNet

CSE 681 Project 13: compressed-domain image classification.

A JPEG file already stores an image as the quantized DCT coefficients of 8×8 blocks. Most
classifiers decode those coefficients back to pixels before running a network. We tested
whether a model can classify CIFAR-10 directly from the coefficients, and compared it with a
ResNet-56 on the decoded pixels of the same files.

We saved CIFAR-10 as JPEG (quality 75, 4:2:0) and trained both models from scratch with the
same 164-epoch recipe and seed 42. Both models read the same JPEG files, so the only difference
is the input.

| Model | Top-1 (%) | Top-5 (%) | Params (M) | MACs (M) | End-to-end (µs) |
|---|---|---|---|---|---|
| RGB ResNet-56 | 90.07 | 99.48 | 0.856 | 125.75 | 10497.1 |
| DCT late-concat | 79.85 | 98.75 | 0.787 | 6.69 | 3188.0 |

The DCT model is 3.3× faster end to end and needs 18.8× fewer MACs, but loses 10.2 top-1
points. In the frequency-band ablation, the first 10 of the 64 coefficients per block reach
75.8%, and the first 36 reach 79.3%, only 0.5 points below using all 64.

Main references:

- Gueguen, L., Sergeev, A., Kadlec, B., Liu, R., and Yosinski, J. "Faster Neural Networks Straight from JPEG." NeurIPS, 2018.
- He, K., Zhang, X., Ren, S., and Sun, J. "Deep Residual Learning for Image Recognition." CVPR, 2016.

Final report: `milestones/m3_final.pdf`. There is also a local web demo in `demo/`.
Demo video: https://www.youtube.com/watch?v=PgBRGzb5ciM
