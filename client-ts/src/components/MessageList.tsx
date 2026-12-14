import { useEffect, useRef } from 'react'
import type { UiMessage } from '../api/types'
import { MessageBubble } from './MessageBubble'

interface Props {
  messages: UiMessage[]
  streaming: boolean
}

export function MessageList({ messages, streaming }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  if (messages.length === 0) {
    return (
      <div className="empty">
        <h2>渤海海洋预报 · Agent 控制台</h2>
        <p>先点右上角「刷新状态」确认后端就绪，然后直接在下方提问。</p>
        <ul className="samples">
          <li>未来一周渤海海表温度整体趋势如何？</li>
          <li>哪些区域温度异常偏高？</li>
          <li>第 7 天温度最高的区域在哪？</li>
          <li>帮我用模型重新预测一下 4_4 区域</li>
        </ul>
      </div>
    )
  }

  return (
    <div className="messages">
      {messages.map((m) => (
        <MessageBubble key={m.id} message={m} streaming={streaming} />
      ))}
      <div ref={bottomRef} />
    </div>
  )
}
