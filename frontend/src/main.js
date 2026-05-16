import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { createRouter, createWebHistory } from 'vue-router'
import 'element-plus/dist/index.css'
import './style.css'
import App from './App.vue'

const HomeView = () => import('./views/HomeView.vue')
const DetectView = () => import('./views/DetectView.vue')
const RAGView = () => import('./views/RAGView.vue')
const AgentView = () => import('./views/AgentView.vue')
const DashboardView = () => import('./views/DashboardView.vue')

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: HomeView, meta: { title: '概览' } },
    { path: '/detect', component: DetectView, meta: { title: '内容检测' } },
    { path: '/rag', component: RAGView, meta: { title: 'RAG 对比 Demo' } },
    { path: '/agent', component: AgentView, meta: { title: '安全 Agent' } },
    { path: '/dashboard', component: DashboardView, meta: { title: '检测看板' } },
  ],
})

createApp(App).use(createPinia()).use(router).mount('#app')
