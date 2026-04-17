const SCRAPED_PAGE_SRC = '/utb-fai-index.html'

export function SitePage() {
  return (
    <iframe
      src={SCRAPED_PAGE_SRC}
      title="FAI UTB — oficiální stránka (demo snapshot)"
      className="fixed inset-0 h-screen w-screen border-0 bg-white"
      sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
    />
  )
}
