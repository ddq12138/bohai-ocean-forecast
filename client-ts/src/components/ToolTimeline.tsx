import type { ChatStep } from '../api/types'

interface Props {
  steps: ChatStep[]
}

function preview(value: unknown, limit = 160): string {
  let text: string
  try {
    text = JSON.stringify(value)
  } catch {
    text = String(value)
  }
  if (!text) return '（空）'
  return text.length > limit ? `${text.slice(0, limit)}…` : text
}

/** 工具调用时间线：展示每一步调了谁、传了什么、返回了什么。 */
export function ToolTimeline({ steps }: Props) {
  if (!steps.length) return null

  return (
    <details className="timeline">
      <summary>
        工具调用 <span className="count">{steps.length}</span>
      </summary>
      <ol>
        {steps.map((s, i) => (
          <li key={`${s.name}-${i}`}>
            <div className="timeline-head">
              {s.role && <span className={`role role-${s.role}`}>{s.role}</span>}
              <code>{s.name}</code>
            </div>
            <div className="timeline-row">
              <span className="label">参数</span>
              <code>{preview(s.arguments)}</code>
            </div>
            <div className="timeline-row">
              <span className="label">返回</span>
              <code>{preview(s.result)}</code>
            </div>
          </li>
        ))}
      </ol>
    </details>
  )
}
