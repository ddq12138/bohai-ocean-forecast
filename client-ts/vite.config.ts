import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发时把 /api 代理到 FastAPI，避免 CORS 与端口写死
export default defineConfig({
  plugins: [react()],
  server: {
    // 显式绑 IPv4：默认可能只绑到 ::1（IPv6），导致浏览器用 127.0.0.1 打不开
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
