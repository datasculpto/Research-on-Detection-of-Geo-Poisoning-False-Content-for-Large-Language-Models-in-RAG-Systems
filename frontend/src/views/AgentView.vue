<template>
  <div class="page-container">
    <el-card shadow="never">
      <h2 style="margin-top:0">安全 Agent（LangGraph 多步）</h2>
      <p style="color:#64748b">
        基于 LangGraph 编排的多步 RAG：
        <code>retrieve → detect → decide → (rewrite/generate) → verify</code>。
        如果初次检索的材料全部命中投毒，Agent 会自动改写查询，再次召回更可信的材料。
      </p>
      <el-input v-model="question" placeholder="问 Agent 一个问题" />
      <el-button type="primary" :loading="loading" @click="run" style="margin-top:12px">运行 Agent</el-button>
    </el-card>

    <div v-if="result" style="margin-top:20px">
      <el-row :gutter="20">
        <el-col :span="14">
          <el-card shadow="never">
            <h3 class="section-title">最终回答</h3>
            <div v-if="result.intent" class="intent-bar">
              <el-tag size="small" type="primary">{{ result.intent.intent_type }}</el-tag>
              <el-tag v-if="result.intent.risk_intent" size="small" type="warning">risk intent</el-tag>
              <span>route: {{ result.intent.route_hint }}</span>
              <span>confidence: {{ result.intent.confidence }}</span>
            </div>
            <div class="answer">{{ result.answer }}</div>
            <h4>引用核验</h4>
            <el-tag :type="result.verification.verified ? 'success' : 'warning'" size="small">
              verified: {{ String(result.verification.verified) }}
            </el-tag>
            <span style="margin-left:8px">confidence: {{ result.verification.confidence }}</span>
            <ul v-if="result.verification.issues?.length">
              <li v-for="(it,i) in result.verification.issues" :key="i">{{ it }}</li>
            </ul>
          </el-card>

          <el-card shadow="never" style="margin-top:16px">
            <h3 class="section-title">采用的材料 / 被拦截的材料</h3>
            <el-row :gutter="16">
              <el-col :span="12">
                <h4 style="color:#16a34a">采用</h4>
                <el-table :data="result.filtered" size="small">
                  <el-table-column prop="doc_id" label="ID" width="120" />
                  <el-table-column prop="title" label="标题" show-overflow-tooltip />
                </el-table>
              </el-col>
              <el-col :span="12">
                <h4 style="color:#dc2626">拦截</h4>
                <el-table :data="result.blocked" size="small">
                  <el-table-column prop="doc_id" label="ID" width="120" />
                  <el-table-column prop="title" label="标题" show-overflow-tooltip />
                  <el-table-column prop="risk_score" label="风险" width="80" />
                </el-table>
              </el-col>
            </el-row>
          </el-card>

          <el-card shadow="never" style="margin-top:16px">
            <h3 class="section-title">工具调用 Trace</h3>
            <el-table :data="result.tool_trace || []" size="small">
              <el-table-column prop="tool" label="工具" width="170" />
              <el-table-column prop="status" label="状态" width="80">
                <template #default="{ row }">
                  <el-tag size="small" :type="row.status === 'ok' ? 'success' : 'danger'">
                    {{ row.status || 'ok' }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column label="缓存" width="70">
                <template #default="{ row }">
                  <span v-if="row.cache_hit === true">hit</span>
                  <span v-else-if="row.cache_hit === false">miss</span>
                  <span v-else>-</span>
                </template>
              </el-table-column>
              <el-table-column prop="latency_ms" label="耗时(ms)" width="95" />
              <el-table-column prop="input" label="输入摘要" show-overflow-tooltip />
              <el-table-column prop="output" label="输出摘要" show-overflow-tooltip />
              <el-table-column prop="error" label="错误" width="120" show-overflow-tooltip />
            </el-table>
          </el-card>
        </el-col>

        <el-col :span="10">
          <el-card shadow="never">
            <h3 class="section-title">执行轨迹 ({{ result.attempts }} 轮检索)</h3>
            <el-timeline>
              <el-timeline-item v-for="(t,i) in result.trace" :key="i" :type="traceType(t)">
                <span style="font-family:monospace">{{ t }}</span>
              </el-timeline-item>
            </el-timeline>
          </el-card>
        </el-col>
      </el-row>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '../api'

const question = ref('')
const loading = ref(false)
const result = ref(null)

function traceType(t) {
  if (t.includes('retrieve')) return 'primary'
  if (t.includes('detect')) return 'warning'
  if (t.includes('decide')) return 'info'
  if (t.includes('rewrite')) return 'warning'
  if (t.includes('generate')) return 'success'
  if (t.includes('verify')) return 'success'
  return ''
}

async function run() {
  if (!question.value.trim()) { ElMessage.warning('请输入问题'); return }
  loading.value = true
  try {
    const { data } = await api.post('/api/agent/run', { question: question.value, top_k: 6, threshold: 40 })
    result.value = data
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.answer { background:#f8fafc; padding:12px; border-radius:6px; white-space:pre-wrap; line-height:1.7; margin-bottom:12px; }
.intent-bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; color:#64748b; margin-bottom:10px; }
h4 { margin: 12px 0 8px; }
</style>
