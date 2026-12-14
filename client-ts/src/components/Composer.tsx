import { useState, type KeyboardEvent } from 'react'
import type { AgentMode } from '../api/types'

interface Props {
  busy: boolean
  streaming: boolean
  mode: AgentMode
  streamingEnabled: boolean
  onModeChange: (mode: AgentMode) => void
  onStreamingChange: (enabled: boolean) => void
  onSend: (question: string) => void
  onStop: () => void
  onClear: () => void
  preset: string
}

export function Composer({
  busy,
  streaming,
  mode,
  streamingEnabled,
  onModeChange,
  onStreamingChange,
  onSend,
  onStop,
  onClear,
  preset,
}: Props) {
  const [text, setText] = useState('')

  const submit = () => {
    const q = (text || preset).trim()
    if (!q || busy) return
    onSend(q)
    setText('')
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter 发送，Shift+Enter 换行
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <div className="composer">
      <div className="composer-controls">
        <label>
          编排
          <select
            value={mode}
            onChange={(e) => onModeChange(e.target.value as AgentMode)}
            disabled={busy}
          >
            <option value="loop">手写循环（快）</option>
            <option value="graph">LangGraph 多 Agent（准）</option>
          </select>
        </label>

        <label className="checkbox">
          <input
            type="checkbox"
            checked={streamingEnabled}
            onChange={(e) => onStreamingChange(e.target.checked)}
            disabled={busy}
          />
          流式输出
        </label>

        <button className="btn-ghost" onClick={onClear} disabled={busy}>
          清空对话
        </button>
      </div>

      <div className="composer-input">
        <textarea
          value={text}
          placeholder={preset || '输入问题，Enter 发送，Shift+Enter 换行'}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          rows={3}
        />
        {busy ? (
          <button className="btn-danger" onClick={onStop} disabled={!streaming}>
            {streaming ? '停止生成' : '请求中…'}
          </button>
        ) : (
          <button className="btn-primary" onClick={submit}>
            发送
          </button>
        )}
      </div>
    </div>
  )
}
