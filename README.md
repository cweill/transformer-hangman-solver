# Hangman Solver

**Hangman Solver** is a transformer-based Hangman solver that wins **79.7% of games on 10,000 unseen words** with the standard 6 wrong guesses allowed. It is trained on the 250k-word dictionary from the **Trexquant Hangman challenge** and tested on words disjoint from training. A single model wins 78.4%.

It combines simulated game states as training data, a bidirectional [nanochat](https://github.com/karpathy/nanochat) transformer, GRPO reinforcement-learning fine-tuning, and model averaging. Everything trains on [Modal](https://modal.com) H100s in about 15 minutes per model.

## Results

Win rate with 6 wrong guesses allowed. **Test**: `test_dictionary.txt`, 10,000 words, none of them in the 224,377 training words. **Held-out**: 3,000 more words split from the training dictionary and never trained on. At 10k games the standard error is about ±0.4 points.

| Model | Test | Held-out |
|---|---|---|
| Original notebook model (`hangman.ipynb`) | 70.09% | 70.40% |
| GPT backbone, simulated game states, 24k steps | 77.13% | 76.73% |
| nanochat backbone, 24k steps (one seed) | 78.43% | 78.37% |
| nanochat backbone, mean of 5 seeds | 78.16% | 78.26% |
| Average of 5 nanochat seeds | 79.46% | 79.23% |
| **Average of 5 nanochat seeds + 5 GPT seeds fine-tuned with GRPO** | **79.74%** | **79.77%** |

### Compared with public results

The best published learned Hangman solvers we found report about 70–74% on words disjoint from training. All of these numbers are self-reported, and the word lists and splits differ, so treat the comparison as approximate:

| Project | Approach | Reported win rate |
|---|---|---|
| [DolbyUUU/hangman-solver-game-dynamics](https://github.com/DolbyUUU/hangman-solver-game-dynamics) | BERT + n-grams + entropy | 74.4% (65.5% in API simulation) |
| [samarthamp/Neural-Hangman](https://github.com/samarthamp/Neural-Hangman) | Transformer distilled from a Bayes teacher + self-play, 2-model ensemble | 69.6% |
| [TejasDapse/brand-buzzword-hackathon](https://github.com/TejasDapse/brand-buzzword-hackathon) | CNN + BiLSTM + Transformer | 68.4% |
| Trexquant server submissions | various | ~60–68% |

## How it works

The model sees a partly revealed word, with `_` for hidden letters, plus the set of letters already guessed wrong. It predicts a probability for every letter at every hidden slot. The player guesses the unguessed letter with the highest probability averaged over the hidden slots.

What moved the win rate (test file), in the order it was tried. Changes 1–3 went in together and took the test win rate from 70.1% to 75.4%:

1. **Train on game states, not random masks.** Each step simulates games on the GPU: words are drawn uniformly, letters are guessed in a noisy frequency order, and a random turn of each game becomes a training example. Previously every combination of hidden letters was weighted equally.
2. **Wrong guesses as an input.** A 27-dim multi-hot of missed letters is projected and added to every position.
3. **Loss only on hidden letters,** plus a second head that predicts which unguessed letters are in the word.
4. **Train longer (12k → 24k steps, +1.7).** Going to 48k steps or 3.4× the parameters did not help further.
5. **nanochat backbone (+1.25 per model, mean of 5 seeds each):** rotary positions restarting per word, QK-norm, ReLU², RMSNorm, value embeddings, softcapped output, and the Muon optimizer with a warmup/flat/warmdown schedule. Attention is bidirectional within each word.
6. **Average several models (about +1.3 for 5 seeds).** Averaging the letter probabilities of 5–10 independently seeded models; mixing the two backbones helps most.
7. **GRPO fine-tuning (+0.5 when averaged, within noise per model).** On-policy RL on win/loss: 8 sampled games per word, group-normalized advantages, a KL penalty to the starting model, temperature 0.3, and an entropy bonus, for 2,000 steps. Longer GRPO slowly hurts.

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

# Evaluate an average of checkpoints (comma-separated; ';' separates groups)
uvx modal run modal_train.py --name eval_avg \
  --ensemble /runs/nanochat_v1_24k/best.pt,/runs/gamestate_v1_24k/best.pt
```

Every run logs train/validation metrics, win rates, tokens/s and MFU to Weights & Biases.

## Files

- `modal_train.py`: training (GPT or nanochat backbone), GRPO fine-tuning, and evaluation on Modal
- `hangman.ipynb`: the original notebook model (70.40% held-out)
- `hangman.py`: game implementation and baseline solver
- `model.pth`: the original notebook model's weights (25.2M parameters)
- `training_dictionary.txt`: 224,377 training words
- `test_dictionary.txt`: 10,000 test words, disjoint from training
- `generate_dictionaries.py`: builds the dictionaries

## Citation

If you use this work, please cite it via [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE)
