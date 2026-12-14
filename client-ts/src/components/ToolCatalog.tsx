import { useMemo, useState } from 'react'
import type { ToolSchema } from '../api/types'

interface Props {
  tools: ToolSchema[]
  error: string | null
  onPick: (tool: ToolSchema) => void
}

export function ToolCatalog({ tools, error, onPick }: Props) {
  const [query, setQuery] = useState('')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return tools
    return tools.filter(
      (t) =>
        t.name.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q),
    )
  }, [query, tools])

  return (
    <div className="catalog">
      <div className="catalog-title">
        可用工具 <span className="count">{tools.length}</span>
      </div>

      <input
        className="input"
        placeholder="搜索工具名或描述…"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />

      {error && <div className="health-error">{error}</div>}

      <ul className="tool-list">
        {filtered.map((t) => (
          <li key={t.name} className="tool-item" onClick={() => onPick(t)}>
            <div className="tool-name">{t.name}</div>
            <div className="tool-desc">{t.description}</div>
          </li>
        ))}
        {filtered.length === 0 && <li className="health-muted">没有匹配的工具</li>}
      </ul>
    </div>
  )
}
