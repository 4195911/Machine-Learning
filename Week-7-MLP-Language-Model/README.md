# Week 7: Character-Level MLP Language Model (Shakespeare)

A character-level language model built from scratch with Python and NumPy. It learns character embeddings and uses an MLP to predict the next character from a fixed-length context. Backpropagation is written by hand.

## Setup

- Dataset: Tiny Shakespeare, 1,115,394 characters, 65 unique symbols.
- Split: first 90% training, last 10% validation.
- Context: previous 3 or 8 characters.
- Model: embeddings (65 x 10), flatten, linear (100 neurons) with ReLU, linear (65), softmax.
- Training: batch size 32, learning rate 0.25, 10,001 steps.

## Results

Validation cross-entropy loss (lower is better):

| Model | Context | Validation loss |
|---|---|---|
| Random prediction | 0 | 4.174 |
| Bigram counting model | 1 | 2.482 |
| MLP with embeddings | 3 | 2.102 |
| MLP with embeddings | 8 | 2.101 |

The MLP clearly improves on the bigram. Increasing the context from 3 to 8 characters gave almost no measurable gain at this training length.

The training loss printed during training comes from a single mini-batch, so it is noisy. Models are compared on validation loss.

## Notes

- The starting loss is 4.17, equal to ln(65), which confirms the setup is correct.
- `np.add.at()` accumulates embedding gradients, because the same character can appear several times in a batch.
- Generated text shows learned punctuation, line breaks and speaker labels, but most words are still incorrect.

## Limitations and next steps

- Fixed context window: the model cannot use characters outside it.
- No attention yet; attention is the next step.

## Files

- `001 BLM.py`: bigram language model
- `002 MLP_Language_Model.py`: character-level MLP language model
