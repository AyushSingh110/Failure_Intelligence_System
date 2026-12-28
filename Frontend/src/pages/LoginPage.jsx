import { useEffect, useState, useRef } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import {
  getGoogleAuthUrl,
  saveApiKeySession,
  getGoogleRedirectUri,
  parseGoogleCallback,
  saveSession,
  isLoggedIn,
} from '../lib/auth'
import { FieGlyph } from '../components/Sidebar'
import Noise from '../components/bits/Noise'

const PERKS = [
  { icon: 'M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z', label: 'Your scan history, with every layer score' },
  { icon: 'M4 4h7v16H4zM13 4h7v16h-7z',                  label: 'A playground for testing prompts' },
  { icon: 'M18 20V10M12 20V4M6 20v-6',                   label: 'Analytics over your own traffic' },
]

export default function LoginPage() {
  const navigate       = useNavigate()
  const [loading, setLoading] = useState(false)
  const [error,   setError]   = useState('')
  const [status,  setStatus]  = useState('')
  const [showKey, setShowKey] = useState(false)
  const [apiKey,  setApiKey]  = useState('')
  const authAttempted = useRef(false)

  // redirect if already logged in
  useEffect(() => {
    const hasCode = new URLSearchParams(window.location.search).has('code')
    if (!hasCode && isLoggedIn()) navigate('/dashboard', { replace: true })
  }, [navigate])

  // API-key sign-in: a second door into the dashboard that does not depend on
  // Google's consent screen. The key is verified against /auth/me before any
  // session is stored, so a typo fails here rather than producing a broken
  // half-logged-in state.
  const signInWithKey = async () => {
    const key = apiKey.trim()
    if (!key) { setError('Enter your API key'); return }
    setLoading(true); setError(''); setStatus('Verifying key...')
    try {
      const BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1'
      const res = await fetch(`${BASE}/auth/me`, { headers: { 'X-API-Key': key } })
      if (!res.ok) {
        throw new Error(res.status === 401 ? 'That API key was not recognised' : `Verification failed (${res.status})`)
      }
      const profile = await res.json()
      saveApiKeySession(key, profile)
      navigate('/dashboard', { replace: true })
    } catch (err) {
      setError(err.message || 'Could not verify that key')
      setLoading(false); setStatus('')
    }
  }

  // handle Google OAuth callback
  useEffect(() => {
    if (authAttempted.current) return
    const { code, error: callbackError } = parseGoogleCallback()
    if (callbackError) {
      authAttempted.current = true
      window.history.replaceState(null, '', window.location.pathname)
      setError(callbackError)
      return
    }
    if (!code) return
    authAttempted.current = true
    const BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1'
    const redirectUri = getGoogleRedirectUri()
    setLoading(true)
    setStatus('Authenticating...')
    fetch(`${BASE}/auth/google-callback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code, redirect_uri: redirectUri }),
    })
      .then(async res => {
        const payload = await res.json().catch(() => null)
        if (!res.ok) throw new Error(`Login failed (${res.status})${payload?.detail ? ': ' + payload.detail : ''}`)
        return payload
      })
      .then(data => {
        saveSession(data)
        if (!localStorage.getItem('fie_session')) throw new Error('Session could not be saved.')
        window.history.replaceState(null, '', window.location.pathname)
        navigate('/dashboard', { replace: true })
      })
      .catch(err => { setError(err.message || 'Authentication failed.'); setLoading(false) })
  }, [navigate])

  return (
    <div className="login-shell">
      <style>{`
        .login-shell {
          min-height: 100vh; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
          background: var(--bg-primary); color: var(--text-primary); font-family: var(--font-body);
        }
        .login-aside {
          padding: 40px 56px; border-right: 1px solid var(--border);
          display: flex; flex-direction: column; justify-content: space-between; gap: 40px;
        }
        .login-brand { display: inline-flex; align-items: center; gap: 10px; text-decoration: none; color: inherit; }
        .login-brand b { font-family: var(--font-display); font-size: 18px; font-weight: 600; }
        .login-aside h2 {
          font-family: var(--font-display); font-weight: 600; font-size: clamp(30px, 3.4vw, 44px);
          line-height: 1.05; letter-spacing: -0.02em; max-width: 16ch; margin-bottom: 28px;
        }
        .login-perks { list-style: none; display: grid; gap: 14px; }
        .login-perks li { display: flex; gap: 12px; align-items: center; color: var(--text-secondary); font-size: 15px; }
        .login-perks svg { color: var(--text-muted); flex-shrink: 0; }
        .login-aside-foot { font-size: 13px; color: var(--text-muted); max-width: 46ch; }
        .login-aside-foot a { color: var(--text-secondary); }
        .login-main { display: flex; flex-direction: column; justify-content: center; padding: 40px 24px; }
        .login-card { width: 100%; max-width: 380px; margin: 0 auto; animation: login-in .5s cubic-bezier(.16,1,.3,1) both; }
        @keyframes login-in { from { opacity: 0; transform: translateY(12px) } to { opacity: 1; transform: none } }
        @keyframes spin { to { transform: rotate(360deg) } }
        .login-card h1 { font-family: var(--font-display); font-size: 30px; font-weight: 600; letter-spacing: -0.02em; margin-bottom: 8px; }
        .login-sub { color: var(--text-secondary); font-size: 15px; margin-bottom: 28px; }
        .google-btn {
          width: 100%; height: 46px; display: flex; align-items: center; justify-content: center; gap: 10px;
          border-radius: 6px; border: 1px solid var(--text-primary); background: var(--text-primary);
          color: var(--bg-primary); font: 500 15px var(--font-body); cursor: pointer;
          transition: background .15s ease;
        }
        .google-btn:hover { background: #fff; }
        .key-toggle {
          margin-top: 16px; background: none; border: none; cursor: pointer; padding: 0;
          color: var(--text-secondary); font-size: 14px; text-decoration: underline; text-underline-offset: 3px;
        }
        .key-toggle:hover { color: var(--text-primary); }
        .key-input {
          width: 100%; height: 44px; padding: 0 12px; margin-bottom: 10px;
          font: 14px var(--font-mono); border-radius: 6px;
        }
        .login-note { font-size: 13px; color: var(--text-muted); line-height: 1.5; margin-top: 10px; }
        .login-msg { margin-bottom: 18px; padding: 12px 14px; border-radius: 6px; font-size: 14px; display: flex; gap: 10px; align-items: center; }
        .login-legal { margin-top: 32px; font-size: 13px; color: var(--text-muted); }
        .login-legal a { color: var(--text-secondary); }
        @media (max-width: 860px) {
          .login-shell { grid-template-columns: 1fr; }
          .login-aside { border-right: 0; border-bottom: 1px solid var(--border); padding: 24px; }
          .login-aside h2, .login-perks, .login-aside-foot { display: none; }
        }
      `}</style>

      <Noise fixed opacity={0.05} fps={0} blendMode="overlay" contrast={0.5} zIndex={60} />
      <aside className="login-aside">
        <Link to="/" className="login-brand" aria-label="FIE home">
          <FieGlyph />
          <b>FIE</b>
        </Link>
        <div>
          <h2>The dashboard for your own FIE traffic.</h2>
          <ul className="login-perks">
            {PERKS.map(p => (
              <li key={p.label}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d={p.icon}/></svg>
                {p.label}
              </li>
            ))}
          </ul>
        </div>
        <p className="login-aside-foot">
          You don&apos;t need an account to try FIE. The <a href="https://ayush-singh9791-fie.hf.space" target="_blank" rel="noreferrer">live demo</a> and
          the Python package both work without signing in.
        </p>
      </aside>

      <main className="login-main">
        <div className="login-card">
          <h1>Sign in</h1>
          <p className="login-sub">Use Google, or the API key from your FIE server.</p>

          {loading && (
            <div className="login-msg" role="status" style={{ background: 'var(--bg-card)', border: '1px solid var(--border)' }}>
              <svg style={{ animation: 'spin 0.9s linear infinite', flexShrink: 0 }} width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="12" r="10" stroke="var(--border-bright)" strokeWidth="2"/>
                <path d="M12 2a10 10 0 0 1 10 10" stroke="var(--text-primary)" strokeWidth="2" strokeLinecap="round"/>
              </svg>
              <span>{status}</span>
            </div>
          )}

          {error && (
            <div className="login-msg" role="alert" style={{ background: 'rgba(229,83,75,0.08)', border: '1px solid rgba(229,83,75,0.35)', color: 'var(--text-primary)' }}>
              <span>{error}</span>
            </div>
          )}

          {!loading && (
            <>
              <button className="google-btn" onClick={() => { window.location.href = getGoogleAuthUrl() }}>
                <svg width="17" height="17" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                  <path fill="#4285F4" d="M16.51 8H8.98v3h4.3c-.18 1-.74 1.48-1.6 2.04v2.01h2.6a7.8 7.8 0 002.38-5.88c0-.57-.05-.66-.15-1.18z"/>
                  <path fill="#34A853" d="M8.98 17c2.16 0 3.97-.72 5.3-1.94l-2.6-2a4.8 4.8 0 01-7.18-2.54H1.83v2.07A8 8 0 008.98 17z"/>
                  <path fill="#FBBC05" d="M4.5 10.52a4.8 4.8 0 010-3.04V5.41H1.83a8 8 0 000 7.18l2.67-2.07z"/>
                  <path fill="#EA4335" d="M8.98 4.18c1.17 0 2.23.4 3.06 1.2l2.3-2.3A8 8 0 001.83 5.4L4.5 7.49a4.77 4.77 0 014.48-3.3z"/>
                </svg>
                Continue with Google
              </button>

              {/* API-key fallback. Kept collapsed so Google stays the primary path,
                  but always available — an operator locked out of their own console
                  by a third-party consent screen cannot fix anything. */}
              {!showKey ? (
                <button type="button" className="key-toggle" onClick={() => setShowKey(true)}>
                  Sign in with an API key instead
                </button>
              ) : (
                <div style={{ marginTop: '20px' }}>
                  <label htmlFor="api-key" style={{ display: 'block', fontSize: '14px', marginBottom: '6px', color: 'var(--text-secondary)' }}>API key</label>
                  <input
                    id="api-key"
                    className="key-input"
                    type="password"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    onKeyDown={(e) => { if (e.key === 'Enter') signInWithKey() }}
                    placeholder="fie-xxxxxxxxxxxxxxxx"
                    autoFocus
                  />
                  <button type="button" onClick={signInWithKey} className="google-btn">
                    Sign in with API key
                  </button>
                  <p className="login-note">
                    Find your key in Settings once signed in, or in the
                    <code style={{ margin: '0 4px', fontFamily: 'var(--font-mono)' }}>FIE_API_KEY</code>
                    entry of your server&apos;s .env file.
                  </p>
                </div>
              )}
            </>
          )}

          <p className="login-legal">
            By signing in you accept the <Link to="/terms">terms</Link> and the <Link to="/privacy">privacy policy</Link>.
          </p>
        </div>
      </main>
    </div>
  )
}
