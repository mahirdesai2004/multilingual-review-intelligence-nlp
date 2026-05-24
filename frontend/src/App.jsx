import { useState } from 'react'
import './index.css'

const BACKEND_URL = 'http://localhost:8000'

const EXAMPLES = [
  { label: '🇬🇧 English +', text: 'This product is absolutely fantastic! Best purchase I have ever made. Highly recommend to everyone.', lang: 0 },
  { label: '🇬🇧 English –', text: 'Terrible experience. The product broke after just two days and customer support was unhelpful.', lang: 0 },
  { label: '🇮🇳 Hindi +', text: 'यह उत्पाद बहुत अच्छा है! मुझे यह बहुत पसंद आया। सभी को खरीदना चाहिए।', lang: 1 },
  { label: '🇮🇳 Hindi –', text: 'यह उत्पाद बिल्कुल बेकार है। खराब गुणवत्ता और खराब सेवा।', lang: 1 },
]

const MODES = [
  {
    id: 'ml',
    label: '⚡ Fast Mode',
    sublabel: 'Classical ML',
    desc: 'TF-IDF + Logistic Regression. Near-instant inference, lightweight, production-ready.',
  },
  {
    id: 'bert',
    label: '🧠 Accurate Mode',
    sublabel: 'BERT Transformer',
    desc: 'Multilingual BERT. Understands context, sarcasm & code-mixed text. Slower first call.',
  },
]

export default function App() {
  const [text, setText] = useState('')
  const [language, setLanguage] = useState(0)
  const [mode, setMode] = useState('ml')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const handleSubmit = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyse.')
      return
    }
    setError('')
    setResult(null)
    setLoading(true)

    const t0 = performance.now()

    try {
      let res, data

      if (mode === 'ml') {
        res = await fetch(`${BACKEND_URL}/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, language }),
        })
      } else {
        res = await fetch(`${BACKEND_URL}/predict_bert`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        })
      }

      if (!res.ok) {
        const errData = await res.json()
        throw new Error(errData.detail || 'Server error')
      }

      data = await res.json()
      const clientLatency = Math.round(performance.now() - t0)

      setResult({
        ...data,
        client_latency_ms: clientLatency,
        mode,
      })
    } catch (err) {
      setError(err.message || 'Failed to connect to the prediction server. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  const handleExample = (ex) => {
    setText(ex.text)
    setLanguage(ex.lang)
    setResult(null)
    setError('')
  }

  const handleKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') handleSubmit()
  }

  const pct = result ? Math.round(result.confidence * 100) : 0
  const activeMode = MODES.find(m => m.id === mode)

  return (
    <>
      <div className="ambient" aria-hidden="true" />

      <div className="app">
        {/* Header */}
        <header className="header">
          <div className="header-badge">
            <span className="dot" /> Multilingual NLP &bull; Dual-Model System
          </div>
          <h1>Sentiment Intelligence</h1>
          <p className="subtitle">
            Choose between a fast classical ML model and a powerful multilingual BERT transformer.
            Analyse English, Hindi, and even Hinglish reviews instantly.
          </p>
        </header>

        {/* Mode Selector */}
        <div className="mode-selector" role="group" aria-label="Inference mode selection">
          {MODES.map(m => (
            <button
              key={m.id}
              className={`mode-card${mode === m.id ? ' active' : ''}`}
              onClick={() => { setMode(m.id); setResult(null) }}
            >
              <span className="mode-label">{m.label}</span>
              <span className="mode-sublabel">{m.sublabel}</span>
              <span className="mode-desc">{m.desc}</span>
            </button>
          ))}
        </div>

        {/* Main Card */}
        <div className="card">
          {/* Language Toggle — only shown in ML mode */}
          {mode === 'ml' && (
            <div className="lang-row" role="group" aria-label="Select language">
              <button
                className={`lang-btn${language === 0 ? ' active' : ''}`}
                onClick={() => { setLanguage(0); setResult(null) }}
              >
                🇬🇧 English
              </button>
              <button
                className={`lang-btn${language === 1 ? ' active' : ''}`}
                onClick={() => { setLanguage(1); setResult(null) }}
              >
                🇮🇳 Hindi
              </button>
            </div>
          )}

          {mode === 'bert' && (
            <div className="bert-note">
              🌐 BERT auto-detects language — works with English, Hindi &amp; Hinglish.
            </div>
          )}

          {/* Text Input */}
          <label className="label" htmlFor="review-input">Review Text</label>
          <div className="textarea-wrap">
            <textarea
              id="review-input"
              placeholder={
                mode === 'bert'
                  ? 'e.g. Yaar ye product ekdum bakwaas hai… (any language)'
                  : language === 0
                    ? 'e.g. The product quality exceeded my expectations…'
                    : 'e.g. यह उत्पाद बहुत अच्छा है…'
              }
              value={text}
              onChange={(e) => { setText(e.target.value); setError('') }}
              onKeyDown={handleKeyDown}
              aria-label="Review text input"
              maxLength={1000}
            />
            <span className="char-count">{text.length}/1000</span>
          </div>

          {error && (
            <p className="error-msg" role="alert">⚠ {error}</p>
          )}

          {/* Submit */}
          <button
            className="btn-submit"
            onClick={handleSubmit}
            disabled={loading}
            aria-label="Analyse sentiment"
          >
            {loading
              ? (<><span className="spinner" /> {mode === 'bert' ? 'Running BERT…' : 'Analysing…'}</>)
              : (<>{activeMode.label} — Analyse</>)
            }
          </button>

          {/* Result */}
          {result && (
            <div className={`result ${result.sentiment.toLowerCase()}`} aria-live="polite">
              <div className="result-header">
                <div className="result-label">Prediction Result</div>
                <div className="result-mode-badge">
                  {result.mode === 'ml' ? '⚡ Fast ML' : '🧠 BERT'}
                </div>
              </div>

              <div className="result-sentiment">
                <span className="sentiment-icon">
                  {result.sentiment === 'Positive' ? '😊' : '😞'}
                </span>
                <span className="sentiment-text">{result.sentiment}</span>
              </div>

              {/* BERT raw label */}
              {result.bert_label && (
                <div className="bert-stars">
                  Raw BERT rating: <strong>{result.bert_label}</strong>
                </div>
              )}

              <div className="confidence-row">
                <span>Confidence Score</span>
                <span className="confidence-pct">{pct}%</span>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${pct}%` }} />
              </div>

              <div className="result-meta">
                {result.mode === 'ml'
                  ? <span className="meta-chip">⚙ Logistic Regression</span>
                  : <span className="meta-chip">🤗 nlptown/bert-base-multilingual</span>
                }
                {result.language && (
                  <span className="meta-chip">
                    {result.language === 'English' ? '🇬🇧' : '🇮🇳'} {result.language}
                  </span>
                )}
                {result.mode === 'bert' && result.latency_ms != null && (
                  <span className="meta-chip">🕐 {result.latency_ms} ms (server)</span>
                )}
                <span className="meta-chip">🌐 {result.client_latency_ms} ms (total)</span>
              </div>
            </div>
          )}
        </div>

        {/* Example Chips */}
        <div className="examples">
          <div className="examples-title">Try an example</div>
          <div className="examples-grid">
            {EXAMPLES.map((ex, i) => (
              <button key={i} className="example-chip" onClick={() => handleExample(ex)}>
                <div className="example-chip-label">{ex.label}</div>
                <div className="example-chip-text">
                  {ex.text.length > 70 ? ex.text.slice(0, 67) + '…' : ex.text}
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Footer */}
        <footer className="footer">
          Multilingual Review Intelligence &bull; ⚡ TF-IDF + LR &nbsp;|&nbsp; 🧠 BERT &bull; FastAPI + React
        </footer>
      </div>
    </>
  )
}
