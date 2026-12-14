import type { HealthResponse } from '../api/types'

interface Props {
  health: HealthResponse | null
  error: string | null
  loading: boolean
  onRefresh: () => void
}

function Badge({ ok, text }: { ok: boolean; text: string }) {
  return <span className={`badge ${ok ? 'badge-ok' : 'badge-warn'}`}>{text}</span>
}

export function HealthBar({ health, error, loading, onRefresh }: Props) {
  return (
    <div className="health">
      <div className="health-title">
        <span className="dot" />
        后端状态
        <button className="btn-ghost btn-xs" onClick={onRefresh} disabled={loading}>
          {loading ? '检查中…' : '刷新'}
        </button>
      </div>

      {error && <div className="health-error">{error}</div>}
      {!error && !health && <div className="health-muted">连接中…</div>}

      {health && (
        <div className="health-grid">
          <div className="kv">
            <span>推理设备</span>
            <b>{String(health.model?.device ?? '未知')}</b>
          </div>
          <div className="kv">
            <span>可用模型</span>
            <b>{String(health.model?.model_count ?? '-')}</b>
          </div>
          <div className="kv">
            <span>预报结果</span>
            <b>{health.has_results ? `${health.variables.length} 个变量` : '无'}</b>
          </div>
          <div className="kv">
            <span>长期记忆</span>
            <b>{health.memory_items} 条</b>
          </div>
          <div className="badges">
            <Badge ok={health.has_results} text={health.has_results ? '数据就绪' : '缺数据'} />
            <Badge ok={Boolean(health.model?.data_ready)} text={health.model?.data_ready ? '可推理' : '不可推理'} />
            {health.model?.sst_source === 'backup' && <Badge ok={false} text="SST 来自备份" />}
          </div>
          {health.loaded_at && <div className="health-muted">加载于 {health.loaded_at}</div>}
        </div>
      )}
    </div>
  )
}
