import Sidebar from './Sidebar'
import DemoBanner from './DemoBanner'
import Noise from './bits/Noise'

export default function Layout({ children }) {
  return (
    <div className="layout-root" style={{
      display: 'flex',
      minHeight: '100vh',
      background: 'var(--bg-primary)',
    }}>
      {/* Same static grain as the landing page, so the site and the app read as one product. */}
      <Noise fixed opacity={0.05} fps={0} blendMode="overlay" contrast={0.5} zIndex={60} />
      <div className="layout-sidebar"><Sidebar /></div>
      <main style={{
        flex: 1, display: 'flex', flexDirection: 'column',
        minWidth: 0, overflowX: 'hidden',
      }}>
        {/* Renders only when the API is unreachable and the dashboard has
            fallen back to bundled sample data. Placed inside <main> so it sits
            above page content but below the sidebar chrome. */}
        <DemoBanner />
        {children}
      </main>
    </div>
  )
}