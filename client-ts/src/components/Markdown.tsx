import { toSafeHtml } from '../lib/markdown'

interface Props {
  text: string
}

/** 渲染模型输出的轻量 Markdown（先转义再替换，安全）。 */
export function Markdown({ text }: Props) {
  return (
    <div
      className="markdown"
      // toSafeHtml 内部已做 HTML 转义，这里只放行我们自己生成的标签
      dangerouslySetInnerHTML={{ __html: toSafeHtml(text) }}
    />
  )
}
