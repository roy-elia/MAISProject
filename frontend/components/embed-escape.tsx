"use client"

import { useEffect } from "react"

// When this site runs inside another page (the demo on roy-elia.com), a key pressed here
// never reaches that page: Esc could not close the demo once a visitor had clicked into
// the site. Tell the page around us instead. The message carries no data, so any parent
// may receive it.
export function EmbedEscape() {
  useEffect(() => {
    if (window.parent === window) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      window.parent.postMessage({ type: "chronolex:escape" }, "*")
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
  return null
}
