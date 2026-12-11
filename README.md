# Hangman Solver

![Hangman Solver: 80.0% win rate on 10,000 unseen words](assets/social-preview.png)

**Hangman Solver** is a transformer-based Hangman solver that wins **80.0% of games on 10,000 unseen words** with the standard 6 wrong guesses allowed. It is trained on 224k words from [NLTK's English word list](https://www.nltk.org/nltk_data/) and tested on 10k words from the same list that it never saw in training. (This is not the Trexquant Hangman challenge dictionary; a Trexquant-trained version is in progress.) A single model wins up to 78.7%.

It combines simulated game states as training data, a bidirectional [nanochat](https://github.com/karpathy/nanochat) transformer, GRPO reinforcement-learning fine-tuning, and model averaging. Everything trains on [Modal](https://modal.com) H100s in about 15 minutes per model.

## Results

Win rate with 6 wrong guesses allowed. Both word lists come from a random split of NLTK's English word list (`generate_dictionaries.py`). **Test**: `test_dictionary.txt`, 10,000 words, none of them in the 224,377 training words. **Held-out**: 3,000 more words split from the training dictionary and never trained on. At 10k games the standard error is about ±0.4 points.

| Model | Test | Held-out |
|---|---|---|
| Original notebook model (`hangman.ipynb`) | 70.09% | 70.40% |
| GPT backbone, simulated game states, 24k steps | 77.13% | 76.73% |
| nanochat backbone, 24k steps (one seed) | 78.43% | 78.37% |
| nanochat backbone, mean of 5 seeds | 78.16% | 78.26% |
| nanochat backbone + GRPO, mean of 5 seeds | 78.46% | 78.72% |
| Average of 5 nanochat seeds | 79.46% | 79.23% |
| Average of 5 nanochat seeds + 5 GPT seeds, all fine-tuned with GRPO | 79.82% | 80.17% |
| Average of 5 nanochat seeds fine-tuned with GRPO | 79.93% | 79.93% |
| **Same 5 models, each temperature-rescaled, log-probabilities averaged** | **80.02%** | **80.03%** |

## How it works

The model sees a partly revealed word, with `_` for hidden letters, plus the set of letters already guessed wrong. It predicts a probability for every letter at every hidden slot. The player guesses the unguessed letter with the highest probability averaged over the hidden slots.

What moved the win rate (test file), in the order it was tried. Changes 1–3 went in together and took the test win rate from 70.1% to 75.4%:

1. **Train on game states, not random masks.** Each step simulates games on the GPU: words are drawn uniformly, letters are guessed in a noisy frequency order, and a random turn of each game becomes a training example. Previously every combination of hidden letters was weighted equally.
2. **Wrong guesses as an input.** A 27-dim multi-hot of missed letters is projected and added to every position.
3. **Loss only on hidden letters,** plus a second head that predicts which unguessed letters are in the word.
4. **Train longer (12k → 24k steps, +1.7).** Going to 48k steps or 3.4× the parameters did not help further.
5. **nanochat backbone (+1.25 per model, mean of 5 seeds each):** rotary positions restarting per word, QK-norm, ReLU², RMSNorm, value embeddings, softcapped output, and the Muon optimizer with a warmup/flat/warmdown schedule. Attention is bidirectional within each word.
6. **Average several models (about +1.3 for 5 seeds).** Averaging the letter probabilities of 5–10 independently seeded models; mixing the two backbones helps most.
7. **GRPO fine-tuning (+0.3 per nanochat model, all 5 seeds improved; +0.5 when averaged).** On-policy RL on win/loss: 8 sampled games per word, group-normalized advantages, a KL penalty to the starting model, temperature 0.3, and an entropy bonus, for 2,000 steps. Longer GRPO slowly hurts.
8. **Rescale before averaging (+0.1, +0.36 on validation).** GRPO leaves each model overconfident. Dividing each model's letter scores by a temperature fitted on validation words (1.4–1.5) and then averaging log-probabilities instead of probabilities lifts the 5-model average from 79.93% to 80.02%. The rescaling is chosen on validation only; the test words are never used.

**Packing** makes training about 2× faster: several words share each 32-slot row, with attention blocked between words and positions restarting per word.

Tried and not kept: self-play training states (worse), whole-game sequences with block-causal attention (73.6%), a 12-layer × 768 model (no gain), sampling letters at play time instead of greedy (2.7 points worse even after GRPO), and playing safe near a loss (no gain).

## Reproduce

Training and evaluation run on Modal. You need a Modal account and a Modal secret holding `WANDB_API_KEY`; set `WANDB_SECRET` to its name if it isn't `cweill-wandb`. Checkpoints go to the Modal volume `hangman-runs`.

```bash
# GPT backbone, 24k steps (~12 min on one H100)
uvx modal run --detach modal_train.py --name gamestate_v1_24k --steps 24000 --eval-every 2000

# nanochat backbone, 24k steps (~14 min); repeat with --seed 1..4
uvx modal run --detach modal_train.py --name nanochat_v1_24k --backbone nanochat --steps 24000 --eval-every 2000

# GRPO fine-tuning from a checkpoint (~15 min)
uvx modal run --detach modal_train.py --name grpo_s0 --grpo --grpo-temp 0.3 --grpo-ent 0.01 \
  --init-from /runs/gamestate_v1_24k/best.pt --max-lr 1e-5 --warmup 20 --steps 2000 --eval-every 100
# (add --backbone nanochat when starting from a nanochat checkpoint)

# Evaluate an average of checkpoints (comma-separated; ';' separates groups)
uvx modal run modal_train.py --name eval_avg \
  --ensemble /runs/nanochat_v1_24k/best.pt,/runs/gamestate_v1_24k/best.pt
# add --ensemble-combs callogprob to rescale each model and average log-probabilities
```

Every run logs train/validation metrics, win rates, tokens/s and MFU to Weights & Biases.

## Files

- `modal_train.py`: training (GPT or nanochat backbone), GRPO fine-tuning, and evaluation on Modal
- `hangman.ipynb`: the original notebook model (70.40% held-out)
- `hangman.py`: game implementation and baseline solver
- `model.pth`: the original notebook model's weights (25.2M parameters)
- `training_dictionary.txt`: 224,377 training words (NLTK English word list)
- `test_dictionary.txt`: 10,000 test words, disjoint from training
- `generate_dictionaries.py`: builds the dictionaries
- `assets/`: social preview image and the script that draws it

## Citation

If you use this work, please cite it via [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE)
