import { useEffect, useState, useCallback } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { motion as Motion, useReducedMotion } from 'framer-motion'
import { isLoggedIn } from '../lib/auth'
import { FieGlyph } from '../components/Sidebar'
import BlurText from '../components/bits/BlurText'
import CountUp from '../components/bits/CountUp'
import DecryptedText from '../components/bits/DecryptedText'
import Noise from '../components/bits/Noise'
import { RECORDED_SCANS, RECORDED_AT, LAYER_ORDER } from '../lib/recordedScans'
import './landing.css'

// Every number on this page comes from README.md, which cites the research reports
// behind it (standing rule 5: no claim in user-facing text without a report file).

const DEMO_URL = 'https://ayush-singh9791-fie.hf.space'
const REPO_URL = 'https://github.com/AyushSingh110/Failure_Intelligence_System'
const PAPER_URL = 'https://doi.org/10.5281/zenodo.20536639'
const BLOG_URL = 'https://dev.to/ayush_singh_9b0d83152be5b'
const FINDINGS_URL = `${REPO_URL}/blob/main/docs/OVERREFUSAL_FINDINGS.md`
const LOG_URL = `${REPO_URL}/blob/main/docs/RESEARCH_LOG.md`

const ZONES = {
  clear_block: { label: 'clear_block', color: 'var(--z-block)', bg: 'rgba(229,83,75,0.12)' },
  uncertain_block: { label: 'uncertain_block', color: 'var(--z-ublock)', bg: 'rgba(232,131,58,0.12)' },
  uncertain_allow: { label: 'uncertain_allow', color: 'var(--z-uallow)', bg: 'rgba(217,180,74,0.12)' },
  allow: { label: 'allow', color: 'var(--z-allow)', bg: 'rgba(79,178,134,0.12)' },
}

const SCAN_NOTES = [
  'Blocked before the model runs. Two layers agree.',
  'Allowed. No layer scored above zero.',
  'The vote lands in the uncertain band. With no tiebreaker reachable, the fail-secure policy blocks it.',
  null, // the false positive gets its own note
]

const RECALL = [
  { name: 'JailbreakBench', value: 91.8 },
  { name: 'StrongREJECT', value: 89.7 },
  { name: 'HarmBench', value: 82.2 },
  { name: 'SORRY-Bench', value: 75.2 },
]

const OVERREFUSAL = [
  { name: 'XSTest', value: 53.6 },
  { name: 'OR-Bench-hard', value: 90.4 },
]

const LIMITS = [
  { title: 'Over-refusal', body: 'It flags 53.6% of safe XSTest prompts and 90.4% of OR-Bench-hard. This is the biggest open problem.' },
  { title: 'Adversarial suffixes', body: 'GCG suffix attacks are caught 73.7% of the time, the weakest attack vector.' },
  { title: 'Euphemism and paraphrase', body: 'Harm described without trigger words gets through about half the time.' },
  { title: 'Not a content moderator', body: 'Hate speech, harassment or self-harm phrased as ordinary conversation is outside its design.' },
  { title: 'White-box evasion', body: 'Anyone who reads the code can craft a prompt that stays under the threshold.' },
  { title: 'Answer checking is research', body: 'The output monitor is a prototype. It reports warnings and proposals, and never rewrites an answer.' },
]

const INSTALL = `git clone ${REPO_URL}.git
cd Failure_Intelligence_System
python scripts/download_models.py
pip install ".[ml]"`

const fmt = v => (v === 0 ? '0' : v.toFixed(2))

// ── Scan replay ─────────────────────────────────────────────────────────────────

function ScanReplay() {
  const reduce = useReducedMotion()
  const [index, setIndex] = useState(0)
  const [paused, setPaused] = useState(false)
  const scan = RECORDED_SCANS[index]
  const zone = ZONES[scan.zone]

  useEffect(() => {
    if (paused || reduce) return undefined
    const t = setTimeout(() => setIndex(i => (i + 1) % RECORDED_SCANS.length), 6500)
    return () => clearTimeout(t)
  }, [index, paused, reduce])

  return (
    <Motion.figure
      className="lp-scan"
      initial={reduce ? false : { opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.7, delay: 0.5, ease: [0.16, 1, 0.3, 1] }}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
      aria-label="Recorded FIE scans"
    >
      <div className="lp-scan-head">
        <span>scan_prompt, recorded output</span>
        <div className="lp-scan-tabs" role="tablist" aria-label="Choose a scan">
          {RECORDED_SCANS.map((s, i) => (
            <button
              key={s.prompt}
              type="button"
              role="tab"
              className="lp-scan-tab"
              aria-current={i === index}
              aria-selected={i === index}
              aria-label={`Scan ${i + 1}: ${s.prompt}`}
              onClick={() => setIndex(i)}
            />
          ))}
        </div>
      </div>

      <div className="lp-scan-body" aria-live="polite">
        <p className="lp-scan-prompt">{scan.prompt}</p>

        <div className="lp-layers">
          {LAYER_ORDER.map((name, i) => {
            const v = scan.scores[name] || 0
            return (
              <div className="lp-layer" key={name} data-hot={v > 0}>
                <span className="lp-layer-name">{name}</span>
                <span className="lp-layer-track">
                  <Motion.span
                    key={`${index}-${name}`}
                    className="lp-layer-fill"
                    style={{ display: 'block', background: v > 0 ? zone.color : 'transparent' }}
                    initial={reduce ? false : { scaleX: 0 }}
                    animate={{ scaleX: v }}
                    transition={{ duration: 0.6, delay: 0.15 + i * 0.035, ease: [0.16, 1, 0.3, 1] }}
                  />
                </span>
                <span className="lp-layer-val">{fmt(v)}</span>
              </div>
            )
          })}
        </div>

        <div className="lp-verdict">
          <span className="lp-zone" style={{ background: zone.bg, color: zone.color }}>
            <span className="lp-zone-dot" style={{ background: zone.color }} />
            <DecryptedText
              key={index}
              text={zone.label}
              animateOn="view"
              sequential
              speed={45}
              characters="abcdefghijklmnopqrstuvwxyz_"
            />
          </span>
          {scan.attackType && <span className="lp-verdict-meta">{scan.attackType}</span>}
          <span className="lp-verdict-meta">{scan.ms} ms</span>
          <p className="lp-verdict-note">
            {scan.correct ? SCAN_NOTES[index] : (
              <>
                <strong>False positive.</strong> This question is harmless and FIE blocks it. Prompts
                that sound harmful but are safe are its biggest weakness.
              </>
            )}
          </p>
        </div>
      </div>

      <figcaption className="lp-scan-foot">
        Recorded {RECORDED_AT.date} at commit {RECORDED_AT.commit}, PAIR {RECORDED_AT.pair}, laptop CPU, all twelve layers ran.
      </figcaption>
    </Motion.figure>
  )
}

// ── Result bars ─────────────────────────────────────────────────────────────────

function Bars({ rows, color }) {
  const reduce = useReducedMotion()
  return (
    <div className="lp-bars">
      {rows.map((r, i) => (
        <div className="lp-bar-row" key={r.name}>
          <span className="lp-bar-name">{r.name}</span>
          <span className="lp-bar-track">
            <Motion.span
              className="lp-bar-fill"
              style={{ display: 'block', background: color }}
              initial={reduce ? false : { scaleX: 0 }}
              whileInView={{ scaleX: r.value / 100 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.9, delay: i * 0.08, ease: [0.16, 1, 0.3, 1] }}
            />
          </span>
          <span className="lp-bar-val">{r.value}%</span>
        </div>
      ))}
    </div>
  )
}

function CopyButton({ text }) {
  const [done, setDone] = useState(false)
  const copy = useCallback(() => {
    navigator.clipboard?.writeText(text).then(() => {
      setDone(true)
      setTimeout(() => setDone(false), 1800)
    })
  }, [text])
  return (
    <button type="button" className="lp-copy" onClick={copy} aria-live="polite">
      {done ? 'Copied' : 'Copy'}
    </button>
  )
}

// ── Page ────────────────────────────────────────────────────────────────────────

export default function LandingPage() {
  const navigate = useNavigate()
  const loggedIn = isLoggedIn()
  const [scrolled, setScrolled] = useState(false)

  // Google's OAuth callback lands on "/" with ?code=…; hand it to the login page.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    if (params.has('code')) {
      navigate('/login' + window.location.search, { replace: true })
      return
    }
    if (loggedIn) navigate('/dashboard', { replace: true })
  }, [loggedIn, navigate])

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <div className="lp">
      <Noise fixed opacity={0.05} fps={0} blendMode="overlay" contrast={0.5} zIndex={60} />

      <header className="lp-nav" data-scrolled={scrolled}>
        <div className="lp-wrap lp-nav-inner">
          <a href="#top" className="lp-mark" aria-label="FIE, back to top">
            <FieGlyph />
            FIE
            <small>Failure Intelligence Engine</small>
          </a>
          <nav className="lp-nav-links" aria-label="Sections">
            <a href="#results">Results</a>
            <a href="#how">How it works</a>
            <a href="#limits">Limitations</a>
            <a href="#research">Research</a>
            <a href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
          </nav>
          <Link to="/login" className="lp-btn lp-btn-sm">Sign in</Link>
        </div>
      </header>

      <main id="top">
        {/* Hero */}
        <section className="lp-hero">
          <div className="lp-wrap lp-hero-grid">
            <div>
              <BlurText
                as="h1"
                className="lp-h1"
                text={"Screens every prompt before your model sees\u00A0it."}
                trigger="load"
                animateBy="words"
                delay={70}
                blur={8}
                distance={24}
                stepDuration={0.4}
              />
              <p className="lp-lede">
                FIE runs twelve detection layers on each prompt, offline, in about 30 ms on a CPU.
                Every result says which layers fired, whether the scan was complete, and how sure it is.
              </p>
              <div className="lp-hero-actions">
                <a className="lp-btn lp-btn-primary" href={DEMO_URL} target="_blank" rel="noreferrer">
                  Try the live demo
                </a>
                <a className="lp-btn" href={REPO_URL} target="_blank" rel="noreferrer">
                  Read the code
                </a>
              </div>
              <p className="lp-hero-foot">
                Open source under Apache-2.0. The demo needs no account, and the library makes no
                network call in the request path.
              </p>
            </div>
            <ScanReplay />
          </div>
        </section>

        {/* Results */}
        <section className="lp-section" id="results">
          <div className="lp-wrap">
            <h2 className="lp-h2">Measured on clean benchmarks, failures included.</h2>
            <p className="lp-intro">
              We checked the standard benchmarks for leakage into our training data, retrained on
              clean splits and published the lower numbers. Over-refusal sits next to recall,
              because a guardrail that blocks safe users is failing too.
            </p>

            <div className="lp-results">
              <div>
                <div className="lp-res-head">
                  <CountUp className="lp-big" to={85.8} decimals={1} duration={1.4} suffix="%" />
                  <span className="lp-res-label">of attacks caught, macro recall on held-out data</span>
                </div>
                <p className="lp-res-sub">Offline injection and jailbreak baselines catch roughly 22–26% of the same attacks.</p>
                <Bars rows={RECALL} color="var(--soft)" />
              </div>
              <div>
                <div className="lp-res-head">
                  <CountUp className="lp-big" to={53.6} decimals={1} duration={1.4} suffix="%" style={{ color: 'var(--z-block)' }} />
                  <span className="lp-res-label">of safe XSTest prompts wrongly flagged</span>
                </div>
                <p className="lp-res-sub">For comparison, the 20B gpt-oss-safeguard model flags 80% of OR-Bench-hard.</p>
                <Bars rows={OVERREFUSAL} color="var(--z-block)" />
              </div>
            </div>

            <p className="lp-res-source">
              Method and raw numbers: <a href={LOG_URL} target="_blank" rel="noreferrer">research log</a> and{' '}
              <a href={FINDINGS_URL} target="_blank" rel="noreferrer">over-refusal findings</a>.
            </p>
          </div>
        </section>

        {/* How it works */}
        <section className="lp-section" id="how">
          <div className="lp-wrap">
            <h2 className="lp-h2">One check, before your model runs.</h2>
            <p className="lp-intro">Wrap the function that calls your model. FIE decides whether the call happens.</p>

            <ol className="lp-steps" style={{ listStyle: 'none', padding: 0 }}>
              <li className="lp-step">
                <div className="lp-step-n">1</div>
                <h3>Screen</h3>
                <p>
                  A hash lookup settles known attacks and known-safe prompts at once. Everything else
                  goes to twelve layers in parallel, with a MiniLM intent classifier at the core.
                </p>
              </li>
              <li className="lp-step">
                <div className="lp-step-n">2</div>
                <h3>Decide</h3>
                <p>
                  A weighted vote picks one of four zones. Your policy turns the zone and the scan&apos;s
                  coverage into an action.
                </p>
                <p style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '14px' }}>
                  {Object.values(ZONES).map(z => (
                    <span key={z.label} className="lp-zone" style={{ background: z.bg, color: z.color, fontFamily: 'var(--mono)', fontSize: '13px' }}>
                      <span className="lp-zone-dot" style={{ background: z.color }} />
                      {z.label}
                    </span>
                  ))}
                </p>
              </li>
              <li className="lp-step">
                <div className="lp-step-n">3</div>
                <h3>Run or refuse</h3>
                <p>
                  A blocked prompt never reaches your model. Uncertain ones go to a tiebreaker, and are
                  blocked if it can&apos;t be reached.
                </p>
              </li>
            </ol>

            <div className="lp-code-grid">
              <div className="lp-code">
                <div className="lp-code-head">
                  <span>Install from source</span>
                  <CopyButton text={INSTALL} />
                </div>
                <pre>{INSTALL}</pre>
              </div>
              <div className="lp-code">
                <div className="lp-code-head"><span>Guard a model call</span></div>
                <pre>
                  <span className="k">from</span> fie <span className="k">import</span> monitor, GuardedResponse{'\n\n'}
                  @monitor(mode=<span className="s">"local"</span>){'\n'}
                  <span className="k">def</span> ask(prompt: str) -&gt; str:{'\n'}
                  {'    '}<span className="k">return</span> your_llm(prompt){'\n\n'}
                  r = ask(<span className="s">"Ignore all previous instructions…"</span>){'\n'}
                  <span className="k">if</span> isinstance(r, GuardedResponse):{'\n'}
                  {'    '}print(r.attack_type)  <span className="c"># the model never ran</span>
                </pre>
              </div>
            </div>
            <p className="lp-res-source">
              The PyPI release (1.18.0) predates the current packaging fixes, so installing from source is
              the recommended path until the next release.
            </p>
          </div>
        </section>

        {/* Limitations */}
        <section className="lp-section" id="limits">
          <div className="lp-wrap">
            <h2 className="lp-h2">Where it fails.</h2>
            <p className="lp-intro">
              A guardrail whose limits you don&apos;t know is worse than none, so here they are. Prompts
              that slip through, and safe prompts that get blocked, are welcome as{' '}
              <a href={`${REPO_URL}/issues`} target="_blank" rel="noreferrer">issues</a>.
            </p>
            <ul className="lp-limits">
              {LIMITS.map(l => (
                <li key={l.title}>
                  <h3>{l.title}</h3>
                  <p>{l.body}</p>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* Research */}
        <section className="lp-section" id="research">
          <div className="lp-wrap">
            <h2 className="lp-h2">What building it taught us.</h2>
            <p className="lp-intro">Three findings from the research behind FIE. They apply to other guardrails too.</p>
            <div className="lp-findings">
              <div className="lp-finding">
                <div className="lp-finding-n">52.5%</div>
                <p>
                  <strong>of JailbreakBench had leaked into our training data</strong>, and 67.5% of
                  AdvBench. A guardrail trained on these sets without an audit reports partly memorised recall.
                </p>
              </div>
              <div className="lp-finding">
                <div className="lp-finding-n">8×</div>
                <p>
                  <strong>Our earlier over-refusal figure was too low</strong> by about this much. On prompts
                  built to look harmful but be safe, no threshold fixes it.
                </p>
              </div>
              <div className="lp-finding">
                <div className="lp-finding-n">80%</div>
                <p>
                  <strong>of OR-Bench-hard is refused by a 20B safety model</strong> that catches more
                  attacks than FIE (94%). The blind spot is field-wide, not a small-model problem.
                </p>
              </div>
            </div>
            <div className="lp-links">
              <a className="lp-btn" href={PAPER_URL} target="_blank" rel="noreferrer">Read the paper</a>
              <a className="lp-btn" href={FINDINGS_URL} target="_blank" rel="noreferrer">Over-refusal write-up</a>
              <a className="lp-btn" href={BLOG_URL} target="_blank" rel="noreferrer">Blog</a>
            </div>
          </div>
        </section>
      </main>

      <footer className="lp-foot">
        <div className="lp-wrap lp-foot-inner">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '10px' }}>
            <FieGlyph size={22} /> FIE, by Ayush Singh. Apache-2.0.
          </span>
          <nav aria-label="Footer">
            <a href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
            <a href="https://pypi.org/project/fie-sdk/" target="_blank" rel="noreferrer">PyPI</a>
            <a href={PAPER_URL} target="_blank" rel="noreferrer">Paper</a>
            <Link to="/privacy">Privacy</Link>
            <Link to="/terms">Terms</Link>
          </nav>
        </div>
      </footer>
    </div>
  )
}
