import { useEffect, useState } from 'react'
import { getLatestTrace } from '../api/client'
import type { TraceSummary } from '../api/types'

interface Props {
  /** 每次对话结束递增，用于触发刷新 */
  refreshKey: number
}

export function TracePanel({ refreshKey }: Props) {
  const [summary, setSummary] = useState<TraceSummary | null>(null)
  const [file, setFile] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let alive = true
    if (refreshKey === 0) return

    setLoading(true)
    getLatestTrace()
      .then((res) => {
        if (!alive) return
        if (res.error) {
          setError(res.error)
          setSummary(null)
        } else {
          setError(null)
          setSummary(res.summary ?? null)
          setFile(res.file ?? null)
        }
      })
      .catch((e: unknown) => {
        if (alive) setError(e instanceof Error ? e.message : String(e))
      })
      .finally(() => {
        if (alive) setLoading(false)
      })

    return () => {
      alive = false
    }
  }, [refreshKey])

  return (
    <div className="trace">
      <div className="catalog-title">最近一次 trace</div>

      {error && <div className="health-error">{error}</div>}
      {loading && <div className="health-muted">读取中…</div>}

      {!error && !loading && !summary && (
        <div className="health-muted">还没有 trace（先提一个问题）</div>
      )}

      {summary && (
        <>
          {file && <div className="health-muted mono">{file}</div>}
          <div className="health-grid">
            <div className="kv">
              <span>span 数</span>
              <b>{summary.spans}</b>
            </div>
            <div className="kv">
              <span>工具调用</span>
              <b>{summary.tool_calls}</b>
            </div>
            <div className="kv">
              <span>LLM 调用</span>
              <b>{summary.llm_calls}</b>
            </div>
            <div className="kv">
              <span>工具耗时</span>
              <b>{summary.tool_ms} ms</b>
            </div>
            <div className="kv">
              <span>LLM 耗时</span>
              <b>{summary.llm_ms} ms</b>
            </div>
            <div className="kv">
              <span>错误</span>
              <b>{summary.errors.length}</b>
            </div>
          </div>
          {summary.tools_used.length > 0 && (
            <div className="chips">
              {summary.tools_used.map((t, i) => (
                <span className="chip" key={`${t}-${i}`}>
                  {t}
                </span>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
