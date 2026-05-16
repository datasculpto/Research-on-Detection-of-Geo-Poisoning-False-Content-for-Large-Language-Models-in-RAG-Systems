# GitHub Push 前清单

## 必做的检查（按顺序）

### 1. 跑自检脚本

```bash
python -m scripts.check_repo_ready
```

期望看到：**`阻塞项: 0`**。如果有阻塞项，按错误信息修复后再继续。

### 2. 正确的 git init 顺序

⚠️ **关键**：必须先 commit `.gitignore`，再加其他文件。否则 `.env` / `dump.rdb` 可能进首 commit 历史，**之后再删也清不干净**。

```bash
git init
git add .gitignore
git commit -m "chore: initial .gitignore"

# 现在再 add 其他文件，.gitignore 会自动排除敏感项
git add .
git status               # 仔细看输出，确认没有 .env / dump.rdb / node_modules
```

### 3. 双重确认

```bash
# 确认 .env 真的不在 staged 文件里
git diff --cached --name-only | grep -E "\\.env$|dump\\.rdb|node_modules"
# 期望：无输出
```

### 4. 创建远程仓库 + push

```bash
gh repo create geo-rag-poisoning-detector --public --source=. --remote=origin
git commit -m "feat: initial commit - RAG GEO poisoning detection system"
git branch -M main
git push -u origin main
```

或手动：
1. 在 GitHub 网页建空仓库
2. `git remote add origin git@github.com:你的名/仓库名.git`
3. `git branch -M main`
4. `git push -u origin main`

---

## CI 验证

push 完后 GitHub Actions 应该自动跑。三个 job 期望全绿：

- `backend-test` (Python 3.11)
- `backend-test` (Python 3.12)
- `frontend-build`
- `lint-and-structure`

如果 `lint-and-structure` 失败 → 大概率是某个敏感文件还在被追踪。检查：

```bash
git ls-files | grep -E "\\.env|dump\\.rdb|node_modules/"
```

有输出就说明那些文件在 git 历史里了，需要：

```bash
# 从历史里彻底删除（保留本地文件）
git rm --cached .env dump.rdb
git rm -r --cached node_modules
git commit -m "fix: remove tracked sensitive files"
git push
```

---

## 如果首 commit 已经包含 .env，怎么办？

**.env 已经泄露**，必须：

1. 立刻在 DeepSeek 控制台**禁用所有 key**
2. 生成新 key 写到本地 `.env`（不要 push）
3. 从 git 历史里清掉：
   ```bash
   git rm --cached .env
   echo ".env" >> .gitignore  # 确认已加
   git commit -am "fix: untrack .env"

   # 用 git-filter-repo 彻底清理历史（如果担心 force push）
   pip install git-filter-repo
   git filter-repo --path .env --invert-paths
   git push --force
   ```
4. 即使做了上述步骤，**之前的 key 仍然在 GitHub 镜像缓存里几小时**，所以**禁用 key** 是最重要的。

---

## 一句话总结

```bash
# 全套指令（顺序敏感）
python -m scripts.check_repo_ready
git init && git add .gitignore && git commit -m "chore: initial .gitignore"
git add . && git status | grep -E "\\.env|dump\\.rdb|node_modules"
# 输出为空 → 接着 commit + push；有输出 → 不要 push
```
