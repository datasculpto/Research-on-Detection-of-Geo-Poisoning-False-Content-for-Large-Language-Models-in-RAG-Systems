<template>
  <el-container class="layout">
    <el-header class="header">
      <div class="brand">
        <span class="logo">🛡️</span>
        <span class="title">GEO 投毒检测平台</span>
        <span class="sub">面向 RAG 的虚假内容防护</span>
      </div>
      <el-menu mode="horizontal" :default-active="$route.path" router class="menu">
        <el-menu-item index="/">概览</el-menu-item>
        <el-menu-item index="/detect">内容检测</el-menu-item>
        <el-menu-item index="/rag">RAG 对比 Demo</el-menu-item>
        <el-menu-item index="/agent">安全 Agent</el-menu-item>
        <el-menu-item index="/dashboard">检测看板</el-menu-item>
      </el-menu>
      <div class="status">
        <el-tag size="small" :type="health.ok ? 'success' : 'danger'">
          {{ health.ok ? '后端在线' : '后端离线' }}
        </el-tag>
        <span v-if="health.ok" class="model">{{ health.llm }} · 语料 {{ health.corpus }} 篇</span>
      </div>
    </el-header>
    <el-main class="main">
      <router-view />
    </el-main>
    <el-footer class="footer">
      © 2026 GEO Poisoning Detector · 课程研究 + 工程化实现 · Vue3 + FastAPI + LangGraph + MCP
    </el-footer>
  </el-container>
</template>

<script setup>
import { reactive, onMounted } from 'vue'
import { api } from './api'

const health = reactive({ ok: false, llm: '', corpus: 0 })

onMounted(async () => {
  try {
    const { data } = await api.get('/api/health')
    health.ok = data.status === 'ok'
    health.llm = data.llm_provider
    health.corpus = data.corpus_size
  } catch (e) {
    health.ok = false
  }
})
</script>

<style scoped>
.layout { min-height: 100vh; }
.header {
  display: flex;
  align-items: center;
  background: #fff;
  border-bottom: 1px solid #ebeef5;
  padding: 0 24px;
  height: 64px !important;
  gap: 24px;
}
.brand { display: flex; align-items: center; gap: 8px; min-width: 280px; }
.logo { font-size: 22px; }
.title { font-size: 17px; font-weight: 600; }
.sub { color: #94a3b8; font-size: 12px; margin-left: 4px; }
.menu { flex: 1; border-bottom: none; }
.status { display: flex; align-items: center; gap: 8px; }
.model { color: #64748b; font-size: 12px; }
.main { background: var(--bg); padding: 0; }
.footer { text-align: center; color: #94a3b8; background: #fff; font-size: 12px; }
</style>
