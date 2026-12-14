import type { UiMessage } from '../api/types'
import { Markdown } from './Markdown'
import { ToolTimeline } from './ToolTimeline'

interface Props {
  message: UiMessage
  streaming: boolean
}

export function MessageBubble({ message, streaming }: Props) {
  const isUser = message.role === 'user'
  const isError = message.role === 'error'

  return (
    <div className={`bubble ${isUser ? 'bubble-user' : ''} ${isError ? 'bubble-error' : ''}`}>
      <div className="bubble-role">
        {isUser ? '我' : isError ? '错误' : 'Agent'}
        {message.elapsed !== undefined && (
          <span className="meta">{message.elapsed}s · {message.rounds ?? 0} 轮</span>
        )}
        {message.traceFile && <span className="meta">trace: {message.traceFile}</span>}
      </div>

      <div className="bubble-body">
        {isUser ? (
          <p>{message.content}</p>
        ) : (
          <>
            <Markdown text={message.content} />
            {streaming && !message.steps && <span className="caret">▍</span>}
          </>
        )}
      </div>

      {message.steps && message.steps.length > 0 && (
        <ToolTimeline steps={message.steps} />
      )}
    </div>
  )
}
