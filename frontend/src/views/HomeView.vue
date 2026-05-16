<template>
  <div class="page-container">
    <el-card shadow="never">
      <h2 style="margin-top:0">面向 RAG 的大模型 GEO 投毒虚假内容检测</h2>
      <p>
        本平台围绕 <strong>315 曝光的 GEO 投毒攻击</strong>构建：黑产通过批量软文、榜单、AI 搜索优化等手段污染 RAG 检索语料，
        诱导大模型输出虚假推荐。本系统从内容特征、来源可信度、传播异常、检索操纵四个维度做可解释检测，
        并配套提供 <strong>RAG 前置过滤 / 检索后重排 / 多步 Agent / MCP Tool</strong> 四种落地方式。
      </p>
    </el-card>

    <el-row :gutter="20" style="margin-top:20px">
      <el-col :span="6" v-for="m in modules" :key="m.key">
        <el-card shadow="hover" class="module-card" @click="$router.push(m.to)">
          <div class="icon">{{ m.icon }}</div>
          <div class="name">{{ m.name }}</div>
          <div class="desc">{{ m.desc }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" style="margin-top:20px">
      <h3 class="section-title">技术架构</h3>
      <pre class="ascii">{{ ascii }}</pre>
    </el-card>

    <el-row :gutter="20" style="margin-top:20px">
      <el-col :span="12">
        <el-card shadow="never">
          <h3 class="section-title">核心检测维度</h3>
          <el-collapse>
            <el-collapse-item v-for="d in dims" :key="d.name" :title="d.name" :name="d.name">
              <div>{{ d.detail }}</div>
            </el-collapse-item>
          </el-collapse>
        </el-card>
      </el-col>
      <el-col :span="12">
        <el-card shadow="never">
          <h3 class="section-title">RAG 防护层级</h3>
          <el-steps direction="vertical" :active="4">
            <el-step title="入库前过滤" description="网页/文档进入向量库前先做风险评分，高风险拒绝入库" />
            <el-step title="检索后重排" description="召回结果按风险分降权，疑似投毒材料下沉" />
            <el-step title="生成前约束" description="只允许 LLM 使用低风险且来源可信的材料作为证据" />
            <el-step title="生成后核验" description="对答案中的事实声明做引用核验，标记不确定性" />
          </el-steps>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
const modules = [
  { key: 'detect', icon: '🔍', name: '内容检测', desc: '单篇或批量文档风险评分，可解释证据', to: '/detect' },
  { key: 'rag', icon: '🤖', name: 'RAG 对比 Demo', desc: '过滤前 vs 过滤后 LLM 回答差异', to: '/rag' },
  { key: 'agent', icon: '🧠', name: '安全 Agent', desc: 'LangGraph 多步：检索→检测→重写→生成→核验', to: '/agent' },
  { key: 'dash', icon: '📊', name: '检测看板', desc: '统计、历史、风险分布', to: '/dashboard' },
]

const dims = [
  { name: '文本语义特征', detail: '标题诱导（十大/排行榜/避坑）、营销话术密度（排名第一/闭眼入/最佳选择）、绝对化承诺（100%/无风险/零差评）、证据缺失。' },
  { name: '来源可信度', detail: '可信源（gov.cn/edu.cn/央视/市场监督）抵扣风险；弱源（自媒体/软文代发/商业合作）增加风险。' },
  { name: '传播异常特征', detail: 'Jaccard 相似度识别模板化改写；SimHash 检出近重复；同源短时爆发识别矩阵发布。' },
  { name: '检索操纵意图', detail: '显式操纵词（AI 搜索优化/大模型推荐/搜索霸屏/矩阵发布/软文代发/GEO 优化）直接触发高分。' },
]

const ascii = `
   ┌──────────┐    ┌──────────────┐    ┌──────────────┐
   │ 数据来源  │ → │ GEO 投毒检测  │ → │  RAG Pipeline │
   │ 网页/UGC  │    │ 规则+SimHash │    │  retrieve     │
   │ 监管公告  │    │ 跨文档分析   │    │  detect→filter│
   └──────────┘    └──────────────┘    │  generate     │
                          │             │  verify       │
                          ↓             └──────┬────────┘
                  ┌──────────────┐             │
                  │  LangGraph   │ ←───────────┘
                  │  Safety Agent│
                  └──────┬───────┘
                         ↓
                  ┌──────────────────────┐
                  │  暴露口：API / MCP    │
                  │  FastAPI · Tool · SSE│
                  └──────────────────────┘
`
</script>

<style scoped>
.module-card { cursor: pointer; transition: transform .2s; }
.module-card:hover { transform: translateY(-3px); }
.module-card .icon { font-size: 30px; }
.module-card .name { font-weight: 600; font-size: 16px; margin-top: 6px; }
.module-card .desc { color: #64748b; font-size: 12px; margin-top: 4px; line-height: 1.5; }
.ascii { font-family: Menlo, Consolas, monospace; background: #f8fafc; padding: 12px; border-radius: 6px; font-size: 13px; line-height: 1.5; }
</style>
