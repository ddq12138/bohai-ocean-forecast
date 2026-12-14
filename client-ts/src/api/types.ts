/**
 * 与 FastAPI 的 pydantic 模型一一对应的类型定义。
 *
 * 后端定义见 `forecast_system/service/api.py`：
 *   HealthResponse / ToolListResponse / ChatRequest / ChatResponse
 */

export type AgentMode = 'loop' | 'graph'

/** GET /health */
export interface ModelStatus {
  device?: string
  model_count?: number
  data_ready?: boolean
  sst_source?: string
  window_days?: number
  horizon_days?: number
  error?: string
  [key: string]: unknown
}

export interface HealthResponse {
  status: string
  loaded_at: string | null
  has_results: boolean
  variables: string[]
  memory_items: number
  model: ModelStatus
}

/** GET /tools */
export interface ToolSchema {
  name: string
  description: string
  parameters: Record<string, unknown>
}

export interface ToolListResponse {
  count: number
  tools: ToolSchema[]
}

/** POST /chat */
export interface ChatRequest {
  question: string
  mode: AgentMode
  trace?: boolean
}

export interface ChatStep {
  /** loop 模式下后端返回 name/arguments/result；graph 模式额外带 role */
  name: string
  arguments: Record<string, unknown>
  result: unknown
  role?: string
}

export interface ChatResponse {
  answer: string
  steps: ChatStep[]
  rounds: number
  elapsed_s: number
  trace_file: string | null
}

/** GET /traces/latest */
export interface TraceSummary {
  spans: number
  tool_calls: number
  llm_calls: number
  tool_ms: number
  llm_ms: number
  errors: unknown[]
  tools_used: string[]
}

export interface TraceResponse {
  file?: string
  summary?: TraceSummary
  error?: string
}

/** 前端消息模型 */
export interface UiMessage {
  id: string
  role: 'user' | 'assistant' | 'error'
  content: string
  steps?: ChatStep[]
  rounds?: number
  elapsed?: number
  traceFile?: string | null
}
