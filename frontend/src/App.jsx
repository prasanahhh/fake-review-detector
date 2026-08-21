import { useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:5001/predict";

function App() {
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | scanning | done | error
  const [errorMsg, setErrorMsg] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!review.trim()) return;

    setStatus("scanning");
    setResult(null);
    setErrorMsg("");

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review }),
      });
      const data = await res.json();

      if (!res.ok) {
        setErrorMsg(data.error || "Something went wrong.");
        setStatus("error");
        return;
      }

      setTimeout(() => {
        setResult(data);
        setStatus("done");
      }, 550);
    } catch (err) {
      setErrorMsg("Could not reach the detection service. Is the API running?");
      setStatus("error");
    }
  };

  const reset = () => {
    setReview("");
    setResult(null);
    setStatus("idle");
    setErrorMsg("");
  };

  const isFake = result?.prediction === "fake";
  const confidencePct = result ? Math.round(result.confidence * 100) : 0;

  return (
    <div className="page">
      <div className="scanline" aria-hidden="true" />

      <header className="header">
        <span className="eyebrow">review authenticity</span>
        <h1>
          Is this review <span className="verb">real</span>?
        </h1>
        <p className="subhead">
          Paste any product or restaurant review below. A model trained on
          12,400+ labeled Yelp reviews reads it for the linguistic fingerprints
          of fabricated praise.
        </p>
      </header>

      <form className="panel" onSubmit={handleSubmit}>
        <label className="field-label" htmlFor="review-input">
          review text
        </label>
        <textarea
          id="review-input"
          value={review}
          onChange={(e) => setReview(e.target.value)}
          placeholder="e.g. Absolutely incredible service, best purchase I've ever made, five stars, buy it now..."
          rows={7}
          disabled={status === "scanning"}
        />

        <div className="actions">
          <span className="word-count">
            {review.trim() ? review.trim().split(/\s+/).length : 0} words
          </span>
          <div className="buttons">
            {status === "done" || status === "error" ? (
              <button type="button" className="btn-ghost" onClick={reset}>
                clear
              </button>
            ) : null}
            <button
              type="submit"
              className="btn-primary"
              disabled={!review.trim() || status === "scanning"}
            >
              {status === "scanning" ? "scanning…" : "analyze review"}
            </button>
          </div>
        </div>
      </form>

      {status === "scanning" && (
        <div className="verdict verdict--scanning">
          <div className="scan-bars">
            <span></span>
            <span></span>
            <span></span>
            <span></span>
            <span></span>
          </div>
          <p>reading linguistic patterns…</p>
        </div>
      )}

      {status === "error" && (
        <div className="verdict verdict--error">
          <p>{errorMsg}</p>
        </div>
      )}

      {status === "done" && result && (
        <div className={`verdict verdict--${isFake ? "fake" : "genuine"}`}>
          <div className="verdict-top">
            <span className="verdict-label">
              {isFake ? "likely fabricated" : "likely genuine"}
            </span>
            <span className="verdict-pct">{confidencePct}%</span>
          </div>

          <div className="confidence-track">
            <div
              className="confidence-fill"
              style={{ width: `${confidencePct}%` }}
            />
          </div>

          <div className="prob-breakdown">
            <div>
              <span className="prob-key">genuine</span>
              <span className="prob-val">
                {Math.round(result.probabilities.genuine * 100)}%
              </span>
            </div>
            <div>
              <span className="prob-key">fake</span>
              <span className="prob-val">
                {Math.round(result.probabilities.fake * 100)}%
              </span>
            </div>
          </div>
        </div>
      )}

      <footer className="footer">
        <span>TF-IDF + Logistic Regression · trained on YelpZip dataset</span>
      </footer>
    </div>
  );
}

export default App;
