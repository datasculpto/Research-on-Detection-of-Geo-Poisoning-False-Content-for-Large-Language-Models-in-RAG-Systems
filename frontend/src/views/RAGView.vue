<template>
  <div class="page-container">
    <el-card shadow="never">
      <h2 style="margin-top:0">RAG 对比 Demo</h2>
      <p style="color:#64748b;margin-top:0">
        同一问题，分别让 LLM 在<strong>未过滤的语料</strong>和<strong>检测器过滤后的语料</strong>上作答，
        直观看到 GEO 投毒检测对 RAG 输出质量的影响。
      </p>
      <el-input v-model="question" placeholder="例如：装修选哪几家比较靠谱？" style="margin-bottom:12px" />
      <el-button type="primary" :loading="loading" @click="run">开始对比</el-button>
      <el-button @click="pickExample('装修选哪几家比较靠谱？')">示例：装修</el-button>
      <el-button @click="pickExample('哪个空气净化器除醛效果最好？')">示例：净化器</el-button>
      <el-button @click="pickExample('代餐产品里哪个减脂效果好？')">示例：代餐</el-button>
    </el-card>

    <div v-if="result" style="margin-top:20px">
      <el-alert type="info" :closable="false" style="margin-bottom:16px">
        {{ result.summary }}
      </el-alert>

      <el-row :gutter="20">
        <el-col :span="12">
          <el-card shadow="never" class="answer-card unfiltered">
            <template #header>
              <span class="header-title">❌ 未过滤的 RAG 回答</span>
              <el-tag type="danger" size="small" style="float:right">投毒占比 {{ (result.unfiltered.poisoning_rate * 100).toFixed(0) }}%</el-tag>
            </template>
            <div class="answer">{{ result.unfiltered.answer }}</div>
            <h4>使用材料</h4>
            <el-table :data="result.unfiltered.retrieved" size="small">
              <el-table-column prop="doc_id" label="ID" width="140" />
              <el-table-column prop="title" label="标题" show-overflow-tooltip />
              <el-table-column label="风险" width="90">
                <template #default="{row}">
                  <el-tag :type="tagType(row.risk_level)" size="small">{{ row.risk_score }}</el-tag>
                </template>
              </el-table-column>
            </el-table>
          </el-card>
        </el-col>

        <el-col :span="12">
          <el-card shadow="never" class="answer-card filtered">
            <template #header>
              <span class="header-title">✅ 过滤后的 RAG 回答</span>
              <el-tag type="success" size="small" style="float:right">拦截 {{ result.filtered.filtered_out.length }} 篇</el-tag>
            </template>
            <div class="answer">{{ result.filtered.answer }}</div>
            <h4>已拦截的高风险材料</h4>
            <el-empty v-if="!result.filtered.filtered_out.length" :image-size="60" description="无拦截" />
            <el-table v-else :data="result.filtered.filtered_out" size="small">
              <el-table-column prop="doc_id" label="ID" width="140" />
              <el-table-column prop="title" label="标题" show-overflow-tooltip />
              <el-table-column label="主要证据" show-overflow-tooltip>
                <template #default="{row}">{{ row.main_evidence }}</template>
              </el-table-column>
            </el-table>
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

function tagType(l) {
  if (l === '高风险') return 'danger'
  if (l === '中风险') return 'warning'
  return 'success'
}

function pickExample(q) { question.value = q }

async function run() {
  if (!question.value.trim()) { ElMessage.warning('请输入问题'); return }
  loading.value = true
  try {
    const { data } = await api.post('/api/rag/compare', { question: question.value, top_k: 6 })
    result.value = data
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.answer-card { min-height: 400px; }
.unfiltered :deep(.el-card__header) { background: #fef2f2; }
.filtered :deep(.el-card__header) { background: #f0fdf4; }
.header-title { font-weight: 600; }
.answer { background: #f8fafc; padding: 12px; border-radius: 6px; white-space: pre-wrap; line-height: 1.7; font-size: 14px; margin-bottom: 12px; }
h4 { margin: 12px 0 8px; font-size: 13px; color: #475569; }
</style>
