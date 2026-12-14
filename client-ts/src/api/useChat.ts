/**
 * 会话状态机（自定义 hook）
 *
 * 负责：消息列表、忙碌状态、错误、流式增量写入、停止生成。
 * 组件只关心调用 send()，不用管 AbortController 与增量拼接。
 */

import { useCallback, useRef, useState } from 'react'
import { postChat, streamChat } from './client'
import type { AgentMode, UiMessage } from './types'

let seq = 0
function nextId(prefix: string): string {
  seq += 1
  return `${prefix}-${Date.now()}-${seq}`
}

export interface UseChatResult {
  messages: UiMessage[]
  busy: boolean
  streaming: boolean
  send: (question: string) => Promise<void>
  stop: () => void
  clear: () => void
}

export function useChat(mode: AgentMode, streamingEnabled: boolean): UseChatResult {
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [busy, setBusy] = useState(false)
  const [streaming, setStreaming] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  const patchLast = useCallback((patch: Partial<UiMessage>) => {
    setMessages((prev) => {
      if (prev.length === 0) return prev
      const next = [...prev]
      const last = next[next.length - 1]
      next[next.length - 1] = { ...last, ...patch }
      return next
    })
  }, [])

  const appendDelta = useCallback((delta: string) => {
    setMessages((prev) => {
      if (prev.length === 0) return prev
      const next = [...prev]
      const last = next[next.length - 1]
      next[next.length - 1] = { ...last, content: last.content + delta }
      return next
    })
  }, [])

  const send = useCallback(
    async (question: string) => {
      const q = question.trim()
      if (!q || busy) return

      setBusy(true)
      setMessages((prev) => [
        ...prev,
        { id: nextId('u'), role: 'user', content: q },
        { id: nextId('a'), role: 'assistant', content: '' },
      ])

      const controller = new AbortController()
      abortRef.current = controller

      try {
        if (streamingEnabled) {
          setStreaming(true)
          let got = false
          for await (const delta of streamChat(q, mode, controller.signal)) {
            got = true
            appendDelta(delta)
          }
          if (!got) {
            patchLast({ content: '（服务端没有返回内容）' })
          }
        } else {
          const res = await postChat({ question: q, mode, trace: true })
          patchLast({
            content: res.answer,
            steps: res.steps,
            rounds: res.rounds,
            elapsed: res.elapsed_s,
            traceFile: res.trace_file,
          })
        }
      } catch (err) {
        if (controller.signal.aborted) {
          appendDelta('\n\n（已停止生成）')
        } else {
          const msg = err instanceof Error ? err.message : String(err)
          patchLast({ role: 'error', content: `调用失败：${msg}` })
        }
      } finally {
        abortRef.current = null
        setStreaming(false)
        setBusy(false)
      }
    },
    [appendDelta, busy, mode, patchLast, streamingEnabled],
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  const clear = useCallback(() => {
    abortRef.current?.abort()
    setMessages([])
  }, [])

  return { messages, busy, streaming, send, stop, clear }
}
