Trexquant-trained split, built by make_split.py (run from the repo root):
- words_250000_train.txt: the official Trexquant Hangman challenge word list, unchanged
  (227,300 words, a-z only, up to 29 letters). All of it is used for training.
- test.txt (10,000), oos.txt (3,000) and val.txt (3,000): NLTK English words that are
  NOT in the Trexquant list (a-z only, length <= 29), shuffled with seed 42. val picks
  checkpoints and fits rescaling temperatures; it shares no word with test, oos or legacy.
- legacy_test.txt: the original test_dictionary.txt words that are not in the
  Trexquant list (for continuity with the NLTK-trained results).
No val, test, oos or legacy word appears in train.
