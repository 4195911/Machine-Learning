Week 5 — Bigram Character Language Model

A character-level Bigram Language Model built from scratch using Python and NumPy.

Overview

The model learns character transition probabilities from 32,033 names using 27 symbols (a–z and "." as the start/end marker).

Implementation

- Split data into training (80%), validation (10%), and testing (10%).
- Built a 27 × 27 character-frequency matrix using training data.
- Applied add-one (Laplace) smoothing.
- Converted counts into conditional probabilities.
- Evaluated the model using average Negative Log-Likelihood (NLL).

Results

Dataset| Average NLL
Training| 2.4548
Validation| 2.4520
Testing| 2.4599
Random baseline| 3.2958

What I Learned

- How to estimate conditional probabilities from character frequencies.
- Why smoothing is needed to handle unseen character pairs.
- Why probability distributions must sum to 1.
- How to evaluate a language model using Negative Log-Likelihood.
- Why a bigram model has limitations: it only considers the previous character, so generated names can lack meaningful structure.

Note: Results are from one run using random seed 0.
