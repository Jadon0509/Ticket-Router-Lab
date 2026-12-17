# Ticket Router Lab · Selective intent classification

How much of a support queue can be routed automatically if uncertain decisions go to a person? This experiment compares two classifiers across **77 banking intents** and measures the cost of abstaining.

| BANKING77 test set | Accuracy | Macro F1 | Decisions |
| --- | ---: | ---: | ---: |
| Complement Naive Bayes | 78.31% | 0.7756 | 3,080 |
| Linear SVM | 90.32% | 0.9034 | 3,080 |
| SVM with review gate | 94.78% | — | 2,815 |

The gate refers **265 requests** for review. Its accuracy is conditional on the 91.40% it accepts. The ungated model places the correct intent in its top three 96.92% of the time.

[Training code](router.py) · [Full results and confusions](report.json) · [API](api.py) · [CI](../../actions)

## Experiment design

1. Read [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data). Exclude seven training examples matching test text after case and whitespace normalization. Keep all official test rows.
2. Split the remaining examples by normalized text with stratified group folds. Fit on 7,995 and validate on 2,001. Fit both vocabulary and IDF on the fit partition only.
3. Combine word unigrams and bigrams with character 3–5 grams. Compare ComplementNB and a linear support vector classifier on the same sparse features.
4. Select the highest validation coverage with at least 95% empirical accuracy. Equal margins stay together. Freeze the model and cutoff for testing. The resulting 94.78% on accepted test cases falls slightly below the validation target.

## Error analysis

Five pending top-ups were classified as failed top-ups. Asking whether the transaction is still processing could help disambiguate those states. A margin is a score difference, not a probability. Unknown inputs with no features go to review. Other out-of-domain inputs can still receive confident predictions.

The API returns three candidates, a routing decision and the largest positive word contributions for the winner. Character features also affect the score. This benchmark does not model staffing, real customer traffic or financial decisions.

Dataset credit: Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020.

## Run locally

Use Python 3.12 from the repository root. The first run downloads benchmark data from a pinned Git revision and checks SHA-256 digests. Keep the fitted artifact local and load only models you trained.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python router.py
python -m unittest -v
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or run this in a second terminal.

```bash
curl -s http://127.0.0.1:8000/route -H 'Content-Type: application/json' \
  -d '{"text":"Where is my new card? It has not arrived yet."}'
```

### Docker

```bash
docker build -t ticket-router-lab .
docker run --rm -p 127.0.0.1:8000:8000 ticket-router-lab
```

The image trains during the build. GitHub Actions runs training and tests in Python and uploads the evaluation report. The [browser companion](https://jadon0509.github.io/Ticket-Router-Lab/) is a separate teaching exercise. The trained model runs through FastAPI.

[Harshit Singh Jadon](https://www.linkedin.com/in/jadon-harshit-singh) · [Portfolio](https://jadon0509.github.io/)
