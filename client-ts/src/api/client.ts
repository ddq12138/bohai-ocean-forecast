/**
 * HTTP 客户端封装
 *
 * 设计要点：
 * - 统一错误类型（ApiError），带 HTTP 状态码与后端 detail；
 * - GET 请求带指数退避重试（网络抖动很常见）；
 * - SSE 用 fetch + ReadableStream 手写解析（EventSource 不支持 POST/自定义头，
 *   且拿不到 HTTP 错误体）；
 * - 所有请求支持 AbortSignal，便于「停止生成」。
 */

import type {
  ChatRequest,
  ChatResponse,
  HealthResponse,
  ToolListResponse,
  TraceResponse,
} from './types'

const BASE: string = import.meta.env.VITE_API_BASE ?? '/api'

export class ApiError extends Error {
  readonly status: number
  readonly detail?: string

  constructor(message: string, status: number, detail?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

async function parseError(res: Response): Promise<ApiError> {
  let detail: string | undefined
  try {
    const data: unknown = await res.json()
    if (data && typeof data === 'object' && 'detail' in data) {
      detail = JSON.stringify((data as { detail: unknown }).detail)
    }
  } catch {
    // 响应体不是 JSON，忽略
  }
  return new ApiError(`请求失败（HTTP ${res.status}）`, res.status, detail)
}

async function request<T>(
  path: string,
  init?: RequestInit,
  retries = 2,
): Promise<T> {
  let lastError: unknown

  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch(`${BASE}${path}`, {
        ...init,
        headers: { Accept: 'application/json', ...(init?.headers ?? {}) },
      })
      if (!res.ok) throw await parseError(res)
      return (await res.json()) as T
    } catch (err) {
      lastError = err
      // 4xx 是客户端问题，重试没意义；网络错误与 5xx 才重试
      if (err instanceof ApiError && err.status < 500) throw err
      if (attempt === retries) break
      await sleep(300 * 2 ** attempt)
    }
  }
  throw lastError instanceof Error
    ? lastError
    : new Error('未知的网络错误')
}

// ----------------------------------------------------------------------
// 业务接口
// ----------------------------------------------------------------------
export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health')
}

export function getTools(): Promise<ToolListResponse> {
  return request<ToolListResponse>('/tools')
}

export function getLatestTrace(): Promise<TraceResponse> {
  return request<TraceResponse>('/traces/latest')
}

export function postChat(body: ChatRequest): Promise<ChatResponse> {
  return request<ChatResponse>(
    '/chat',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    0, // 生成类请求不重试，避免重复计费
  )
}

/**
 * 流式对话（SSE）。
 *
 * 逐块 yield 文本增量；遇到 `[DONE]` 结束。
 */
export async function* streamChat(
  question: string,
  mode: string,
  signal?: AbortSignal,
): AsyncGenerator<string, void, void> {
  const url = `${BASE}/chat/stream?question=${encodeURIComponent(question)}&mode=${encodeURIComponent(mode)}`
  const res = await fetch(url, { headers: { Accept: 'text/event-stream' }, signal })

  if (!res.ok) throw await parseError(res)
  if (!res.body) throw new ApiError('服务端没有返回流式响应体', res.status)

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      // SSE 以空行分隔事件
      let sep = buffer.indexOf('\n\n')
      while (sep !== -1) {
        const rawEvent = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)

        for (const line of rawEvent.split('\n')) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('data:')) continue
          const payload = trimmed.slice(5).trim()
          if (payload === '[DONE]') return
          try {
            const parsed = JSON.parse(payload) as { delta?: string; error?: string }
            if (parsed.error) throw new ApiError(parsed.error, 200)
            if (parsed.delta) yield parsed.delta
          } catch (e) {
            if (e instanceof ApiError) throw e
            // 非 JSON 的分片直接当文本
            if (payload) yield payload
          }
        }
        sep = buffer.indexOf('\n\n')
      }
    }
  } finally {
    reader.releaseLock()
  }
}
