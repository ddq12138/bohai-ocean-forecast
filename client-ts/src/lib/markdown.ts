/**
 * 极简 Markdown 渲染
 *
 * 不引入 markdown 库：模型输出以「段落 + 加粗 + 行内代码 + 标题 + 无序列表」为主，
 * 手写足够，而且**先转义再替换**，天然避免 XSS。
 */

export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function inline(text: string): string {
  return text
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
}

export function toSafeHtml(text: string): string {
  if (!text) return ''

  const escaped = escapeHtml(text)
  const lines = escaped.split('\n')
  const out: string[] = []
  let inList = false

  for (const line of lines) {
    const trimmed = line.trim()

    if (!trimmed) {
      if (inList) {
        out.push('</ul>')
        inList = false
      }
      continue
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(trimmed)
    if (heading) {
      if (inList) {
        out.push('</ul>')
        inList = false
      }
      const level = Math.min(heading[1].length + 2, 6)
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`)
      continue
    }

    const bullet = /^[-*]\s+(.*)$/.exec(trimmed)
    if (bullet) {
      if (!inList) {
        out.push('<ul>')
        inList = true
      }
      out.push(`<li>${inline(bullet[1])}</li>`)
      continue
    }

    if (inList) {
      out.push('</ul>')
      inList = false
    }
    out.push(`<p>${inline(trimmed)}</p>`)
  }

  if (inList) out.push('</ul>')
  return out.join('')
}
