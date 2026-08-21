# Review Authenticity Detector

A full-stack ML application that classifies product/restaurant reviews as **genuine** or **fabricated**, using an NLP model trained on 12,400+ labeled Yelp reviews.

## Problem

Fake reviews distort purchasing decisions at scale. This project applies a supervised text-classification pipeline to flag reviews that show the linguistic patterns of fabricated praise or manufactured criticism.

## Approach

- **Dataset:** YelpZip corpus (~608K Yelp reviews, subset of ~12,400 pre-labeled as genuine/fake via Yelp's anti-fraud filter, used as ground truth). Source: [chiragdaryani/fake-review-detection](https://github.com/chiragdaryani/fake-review-detection).
- **Feature extraction:** TF-IDF vectorization (unigrams + bigrams, 15,000 max features, sublinear term frequency scaling).
- **Models compared:** Logistic Regression vs. Linear SVM (calibrated for probability outputs). Logistic Regression selected on F1 score.
- **Result:** 69% accuracy / 0.70 F1 on a held-out test set of 2,483 reviews — in line with published text-only baselines on this dataset (full systems in the literature that add behavioral/metadata signals report higher; this project is text-only by design).

## Stack

- **Model:** Python, scikit-learn (TF-IDF, Logistic Regression)
- **Backend:** Flask REST API (`POST /predict`)
- **Frontend:** React (Vite), fetch-based API integration

## Architecture

```
React (Vite) --fetch--> Flask REST API --> TF-IDF Vectorizer --> Logistic Regression --> JSON verdict
```

## Running locally

**Backend:**
```bash
cd backend
pip install -r requirements.txt
python train_model.py   # trains and saves model.joblib + vectorizer.joblib
python app.py            # serves on http://127.0.0.1:5001
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev               # serves on http://127.0.0.1:5173
```

## API

`POST /predict`
```json
{ "review": "Absolutely incredible, best purchase ever, buy it now!" }
```
```json
{
  "prediction": "fake",
  "confidence": 0.70,
  "probabilities": { "genuine": 0.30, "fake": 0.70 }
}
```

## Limitations

- Text-only model — no reviewer behavior, timing, or metadata signals, which real-world fake-review detection systems typically combine with text features for higher accuracy.
- Trained on Yelp restaurant reviews; performance on other domains (e.g. e-commerce products) is not separately validated.
