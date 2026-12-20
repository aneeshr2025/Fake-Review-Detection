# Fake Review Detection and Adversarial Robustness

**Aneesh Raghavan and Tung Nguyen** · Pomona College

**Tools:** Python · scikit-learn · pandas · NumPy · NLTK · Matplotlib

Can a fake hotel review pass as genuine just by adding a few ordinary
details? We trained two text classifiers and tested how often they
changed their predictions after small edits.

**Adding three neutral sentences caused Logistic Regression to miss 39
of the 174 fake reviews it had originally caught.** Naive Bayes was
harder to fool, but it also flagged more genuine reviews.

## Baseline results

We tested both models on the same 399 reviews, treating deceptive
reviews as the positive class.

| Model                   | Accuracy | Precision | Recall | False positive rate |
|:------------------------|---------:|----------:|-------:|--------------------:|
| Multinomial Naive Bayes |   84.96% |    78.69% | 96.00% |              26.13% |
| Logistic Regression     |   85.71% |    84.88% | 87.00% |              15.58% |

The models differed by less than one percentage point in accuracy. In
practice, Naive Bayes caught 18 more fake reviews but incorrectly
flagged 21 more genuine reviews.

## How we tested robustness

We modified only the 200 deceptive reviews and left the 199 genuine
reviews unchanged. Both classifiers received the same edited texts.

- **Synonym replacement:** For each eligible word, we used a 10%, 25%,
  or 50% probability of attempting a substitution with a WordNet
  synonym.
- **Neutral sentence insertion:** We appended one, two, or three
  factual-sounding sentences, such as “We stayed for two nights.”

We measured **evasion** as the share of previously detected fake reviews
that the model classified as genuine after editing.

![Evasion rates by attack strength for both
classifiers](attack_evasion.png)

At the strongest settings, neutral sentences caused more evasions than
synonym replacement for both models. Logistic Regression’s recall fell
from 87% to 67.5%, while Naive Bayes’ recall fell from 96% to 84%.

![Accuracy and recall before and after each
edit](attack_accuracy_recall.png)

## Feature and training experiments

We changed one setting at a time: removing English stopwords, adding
two-word phrases (bigrams), or increasing regularization or smoothing.

**Logistic Regression with unigrams and bigrams achieved the highest
accuracy on unedited reviews (88.47%).** For Naive Bayes, adding bigrams
reduced synonym evasion from 6.8% to 1.0%, but increased the false
positive rate from 26.1% to 29.6%.

[Compare all configurations](options_comparison.png) · [Training
results](options_results.csv) · [Attack results](attack_results.csv)

## Data and methods

We used the [Deceptive Opinion Spam
Corpus](https://www.kaggle.com/datasets/rtatman/deceptive-opinion-spam-corpus),
which contains 1,600 hotel reviews. After removing four duplicates, we
used a stratified split with 1,197 training reviews and 399 test reviews
(seed 42).

We fit TF-IDF on the training reviews only, producing 8,354 baseline
features. Both classifiers used the same features and split.

## Reproduce the experiments

The repository stores files at the top level. The following macOS/Linux
commands create the directory layout expected by the scripts without
moving the original files.

```bash
git clone https://github.com/aneeshr2025/Fake-Review-Detection.git
cd Fake-Review-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p scripts data saved_models results
cp models.py attacks.py compare_options.py scripts/
cp 'deceptive-opinion (1).csv' data/deceptive-opinion.csv

python scripts/models.py
python scripts/attacks.py
python scripts/compare_options.py
```

The first script trains both classifiers and saves the models and test
split. The second downloads WordNet on first use and evaluates the
edits. The third compares training settings. Generated charts and CSV
files go into `results/`.

## Limitations and implications

We used one train/test split and reviews of Chicago hotels. Crowd
workers wrote the deceptive reviews, so these results may not generalize
to other platforms or real-world deception.

A detector can appear resistant to edits simply because it flags many
reviews as fake. For moderation, we recommend evaluating false positives
alongside recall and evasion, and using flags to prioritize human review
rather than automatically removing posts.
