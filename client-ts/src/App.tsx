import { useCallback, useEffect, useState } from 'react'
import { getHealth, getTools } from './api/client'
import { useChat } from './api/useChat'
import type { AgentMode, HealthResponse, ToolSchema } from './api/types'
import { Composer } from './components/Composer'
import { HealthBar } from './components/HealthBar'
import { MessageList } from './components/MessageList'
import { ToolCatalog } from './components/ToolCatalog'
import { TracePanel } from './components/TracePanel'

export default function App() {
  const [mode, setMode] = useState<AgentMode>('loop')
  const [streamingEnabled, setStreamingEnabled] = useState(true)

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [healthLoading, setHealthLoading] = useState(false)

  const [tools, setTools] = useState<ToolSchema[]>([])
  const [toolsError, setToolsError] = useState<string | null>(null)

  const [preset, setPreset] = useState('')
  const [traceKey, setTraceKey] = useState(0)

  const chat = useChat(mode, streamingEnabled)

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true)
    try {
      const h = await getHealth()
      setHealth(h)
      setHealthError(null)
    } catch (e) {
      setHealth(null)
      setHealthError(e instanceof Error ? e.message : String(e))
    } finally {
      setHealthLoading(false)
    }
  }, [])

  const loadTools = useCallback(async () => {
    try {
      const t = await getTools()
      setTools(t.tools)
      setToolsError(null)
    } catch (e) {
      setTools([])
      setToolsError(e instanceof Error ? e.message : String(e))
    }
  }, [])

  useEffect(() => {
    void refreshHealth()
    void loadTools()
    const timer = window.setInterval(() => void refreshHealth(), 30_000)
    return () => window.clearInterval(timer)
  }, [refreshHealth, loadTools])

  // 每轮对话结束后刷新 trace 面板
  useEffect(() => {
    if (!chat.busy && chat.messages.length > 0) setTraceKey((k) => k + 1)
  }, [chat.busy, chat.messages.length])

  const handlePickTool = (tool: ToolSchema) => {
    setPreset(`请用 ${tool.name} 工具帮我查一下：`)
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">◎</span>
          <div>
            <div className="brand-title">渤海海洋预报 · Agent 控制台</div>
            <div className="brand-sub">React + TypeScript + Vite · FastAPI 后端</div>
          </div>
        </div>
        <div className="topbar-right">
          <span className={`pill ${health?.has_results ? 'pill-ok' : 'pill-warn'}`}>
            {health?.has_results ? '数据就绪' : '未就绪'}
          </span>
          <span className="mono muted">/api</span>
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <HealthBar
            health={health}
            error={healthError}
            loading={healthLoading}
            onRefresh={() => void refreshHealth()}
          />
          <ToolCatalog tools={tools} error={toolsError} onPick={handlePickTool} />
          <TracePanel refreshKey={traceKey} />
        </aside>

        <main className="main">
          <MessageList messages={chat.messages} streaming={chat.streaming} />
          <Composer
            busy={chat.busy}
            streaming={chat.streaming}
            mode={mode}
            streamingEnabled={streamingEnabled}
            onModeChange={setMode}
            onStreamingChange={setStreamingEnabled}
            onSend={(q) => void chat.send(q)}
            onStop={chat.stop}
            onClear={chat.clear}
            preset={preset}
          />
        </main>
      </div>
    </div>
  )
}
