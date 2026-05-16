import axios from 'axios'

// dev 环境走 vite 代理，prod 环境走 nginx 反代或同源
export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE || '',
  timeout: 180_000,
})

api.interceptors.response.use(
  resp => resp,
  err => {
    const detail = err.response?.data?.detail || err.response?.data?.error || err.message
    return Promise.reject(new Error(detail))
  },
)

// 命名导出：方便在脚本里直接拿数据
const _data = p => p.then(r => r.data)

export const detectApi = {
  single: payload => _data(api.post('/api/detect/single', payload)),
  batch: payload => _data(api.post('/api/detect/batch', payload)),
  lexicon: () => _data(api.get('/api/detect/lexicon')),
}

export const ragApi = {
  query: payload => _data(api.post('/api/rag/query', payload)),
  compare: payload => _data(api.post('/api/rag/compare', payload)),
  corpusSize: () => _data(api.get('/api/rag/corpus/size')),
}

export const agentApi = {
  run: payload => _data(api.post('/api/agent/run', payload)),
}

export const statsApi = {
  summary: () => _data(api.get('/api/stats/summary')),
  recent: (limit = 20) => _data(api.get('/api/stats/recent', { params: { limit } })),
}

export const systemApi = {
  health: () => _data(api.get('/api/health')),
}
