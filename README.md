# Hangman Solver

**Hangman Solver** is an ensemble of 5 transformers that wins **80.3% of Hangman games on 10,000 unseen English words**, with the standard 6 wrong guesses allowed. It trains on the official Trexquant Hangman challenge word list (227,300 words) and is tested on English words that are not in that list. A single transformer wins 78.9% on average.

It combines simulated game states as training data, a bidirectional [nanochat](https://github.com/karpathy/nanochat) transformer, GRPO reinforcement-learning fine-tuning, and an ensemble that averages 5 independently trained models. Everything trains on [Modal](https://modal.com) H100s in about 15 minutes per model.

## Results

Win rate with 6 wrong guesses allowed. **Training**: all 227,300 words of the Trexquant list. **Test**: 10,000 words from [NLTK's English word list](https://www.nltk.org/nltk_data/) that are not in the Trexquant list. **Held-out**: 3,000 more such words. A further 3,000 such words are used for validation (picking checkpoints and fitting rescaling temperatures), never for reporting. At 10k games the standard error is about ±0.4 points. See [`data_trexquant/`](data_trexquant/) for the exact word lists.

| Model | Test | Held-out |
|---|---|---|
| nanochat transformer, 24k steps (mean of 5 seeds) | 77.63% | 78.78% |
| + GRPO fine-tuning (mean of 5 seeds) | 78.88% | 79.79% |
| Average of the 5 GRPO models | 80.45% | 81.33% |
| **Same 5 models, each rescaled, log-probabilities averaged** | **80.31%** | **81.70%** |

The last row is the one chosen on validation words (81.43% vs 81.23% for the plain average); on the test words the plain average happens to score 0.14 higher, well within noise.

## How it works

The model sees a partly revealed word, with `_` for hidden letters, plus the set of letters already guessed wrong. It predicts a probability for every letter at every hidden slot. The player guesses the unguessed letter with the highest probability averaged over the hidden slots.

![How one guess is made: the board t r a _ _ _ o r _ e r with wrong guesses i and l goes into the transformer, which gives letter probabilities for each hidden slot; averaged over the slots, n ranks first, so the player guesses n. Probabilities are illustrative.](assets/how-it-works.svg)

## Training

![How the models are built: Trexquant words (227,300) → simulated games on the GPU → nanochat transformer, 24k steps × 5 seeds → GRPO self-play on win/loss, 2,000 steps → rescale each model and average log-probabilities.](assets/pipeline.svg)

The recipe:

1. **Train on game states, not random masks.** Each step simulates games on the GPU: words are drawn uniformly, letters are guessed in a noisy frequency order, and a random turn of each game becomes a training example.
2. **Wrong guesses as an input.** A 27-dim multi-hot of missed letters is projected and added to every position.
3. **Loss only on hidden letters,** plus a second head that predicts which unguessed letters are in the word.
4. **nanochat backbone:** rotary positions restarting per word, QK-norm, ReLU², RMSNorm, value embeddings, softcapped output, and the Muon optimizer with a warmup/flat/warmdown schedule. Attention is bidirectional within each word. 24k training steps.
5. **GRPO fine-tuning.** On-policy RL on win/loss: 8 sampled games per word, group-normalized advantages, a KL penalty to the starting model, temperature 0.3, and an entropy bonus, for 2,000 steps.
6. **Average several models.** Several independently seeded models are combined. Each model's letter scores are first divided by a temperature fitted on validation words (GRPO leaves the models overconfident), and then their log-probabilities are averaged.

### Training examples and masks

![How training examples are made: 1. a game is simulated on the training word planet with letters guessed in a noisy frequency order, and one turn is sampled (_ _ a _ e t, wrong r i); 2. it is packed into one row with a state of cat (_ a _, wrong e), positions restart per word, each word's wrong guesses are added to its slots, and the loss is taken only at hidden slots; 3. the attention mask lets each slot see only the slots of its own word, in both directions.](assets/training-data.svg)

**Packing** makes training about 2× faster: several words share each 32-slot row, with attention blocked between words and positions restarting per word.

## Reproduce

Training and evaluation run on Modal. You need a Modal account and a Modal secret named `wandb` holding `WANDB_API_KEY`. To use a different secret name, copy `.env.example` to `.env` and set `WANDB_SECRET` there. Checkpoints go to the Modal volume `hangman-runs`.

```bash
# nanochat backbone, 24k steps (~14 min on one H100); repeat with --seed 1..4
uvx --with python-dotenv modal run --detach modal_train.py --name tq_nanochat_s0 --dataset trexquant --backbone nanochat \
  --steps 24000 --eval-every 2000

# GRPO fine-tuning from a checkpoint (~15 min)
uvx --with python-dotenv modal run --detach modal_train.py --name tq_grpo_s0 --dataset trexquant --backbone nanochat \
  --grpo --grpo-temp 0.3 --grpo-ent 0.01 --init-from /runs/tq_nanochat_s0/best.pt \
  --max-lr 1e-5 --warmup 20 --steps 2000 --eval-every 100

# Evaluate an average of checkpoints (comma-separated), rescaled, log-probabilities averaged
uvx --with python-dotenv modal run modal_train.py --name tq_eval_avg --dataset trexquant --backbone nanochat \
  --ensemble /runs/tq_grpo_s0/best.pt,/runs/tq_grpo_s1/best.pt --ensemble-combs callogprob
```

Every run logs train/validation metrics, win rates, tokens/s and MFU to Weights & Biases.

## Files

- `modal_train.py`: training, GRPO fine-tuning, and evaluation on Modal
- `data_trexquant/words_250000_train.txt`: the official Trexquant word list, used for training
- `data_trexquant/{val,oos,test}.txt`: validation, held-out and test words; `make_split.py` builds them
- `hangman.py`: game implementation and baseline solver
- `assets/`: social preview image and the script that draws it

## Citation

If you use this work, please cite it:

```bibtex
@software{weill2026hangmansolver,
  author  = {Weill, Charles},
  title   = {Hangman Solver},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/cweill/hangman-solver},
  license = {MIT}
}
```

The same details are in [`CITATION.cff`](CITATION.cff), which GitHub's "Cite this repository" button reads.

## License

[MIT](LICENSE)
