<template>
  <div class="page-container">
    <el-row :gutter="20">
      <el-col :span="6" v-for="m in metrics" :key="m.label">
        <el-card shadow="never" class="metric-card">
          <div class="value" :style="{color: m.color}">{{ m.value }}</div>
          <div class="label">{{ m.label }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="20" style="margin-top:20px">
      <el-col :span="12">
        <el-card shadow="never">
          <h3 class="section-title">风险等级分布</h3>
          <v-chart :option="pieOption" autoresize style="height:280px" />
        </el-card>
      </el-col>
      <el-col :span="12">
        <el-card shadow="never">
          <h3 class="section-title">最近 10 条检测</h3>
          <el-table :data="recent" size="small">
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
    </el-row>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { PieChart } from 'echarts/charts'
import { TitleComponent, TooltipComponent, LegendComponent } from 'echarts/components'
import { api } from '../api'

use([CanvasRenderer, PieChart, TitleComponent, TooltipComponent, LegendComponent])

const summary = ref({ total_detections: 0, total_rag_queries: 0, risk_level_distribution: {} })
const recent = ref([])

const metrics = computed(() => ([
  { label: '累计检测', value: summary.value.total_detections, color: '#2c6fbb' },
  { label: 'RAG 查询', value: summary.value.total_rag_queries, color: '#27ae60' },
  { label: '高风险', value: summary.value.risk_level_distribution['高风险'] || 0, color: '#d9534f' },
  { label: '中风险', value: summary.value.risk_level_distribution['中风险'] || 0, color: '#f39c12' },
]))

const pieOption = computed(() => ({
  tooltip: { trigger: 'item' },
  legend: { bottom: 0 },
  series: [{
    type: 'pie',
    radius: ['40%', '70%'],
    data: [
      { value: summary.value.risk_level_distribution['高风险'] || 0, name: '高风险', itemStyle:{color:'#d9534f'} },
      { value: summary.value.risk_level_distribution['中风险'] || 0, name: '中风险', itemStyle:{color:'#f39c12'} },
      { value: summary.value.risk_level_distribution['低风险'] || 0, name: '低风险', itemStyle:{color:'#27ae60'} },
    ],
  }],
}))

function tagType(l) {
  if (l === '高风险') return 'danger'
  if (l === '中风险') return 'warning'
  return 'success'
}

onMounted(async () => {
  try {
    const [s, r] = await Promise.all([
      api.get('/api/stats/summary'),
      api.get('/api/stats/recent?limit=10'),
    ])
    summary.value = s.data
    recent.value = r.data
  } catch (e) { /* ignore */ }
})
</script>

<style scoped>
.metric-card { text-align:center; }
.metric-card .value { font-size:34px; font-weight:700; }
.metric-card .label { color:#94a3b8; margin-top:4px; font-size:12px; }
</style>
