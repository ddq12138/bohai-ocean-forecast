# Git 入门 —— 把你的代码传到 GitHub

> 面向「只想把代码传上去、不想学太深」的场景。照着敲就行。
> 你的仓库路径：`I:\game`　远端：`https://github.com/ddq12138/bohai-ocean-forecast.git`（私有）

---

## 0. 先搞懂 4 个区（一张图够了）

Git 把「你的文件夹」和「GitHub」之间隔了两层缓冲：

```
你的文件夹          暂存区            本地仓库            GitHub
(I:\game)  --add-->  (待提交清单) --commit--> (历史记录) --push--> (远端)
   工作区                               .git/             origin/main
```

| 区域 | 是什么 | 对应命令 |
|---|---|---|
| 工作区 | 你实际在改的文件 | —— |
| 暂存区 | 你挑出来「这次要提交」的改动 | `git add` |
| 本地仓库 | 已经存成一次记录的版本（在 `I:\game\.git`） | `git commit` |
| 远端 | GitHub 上的副本 | `git push` |

**为什么要分两层？** 因为你可以只提交一部分改动。比如改了 5 个文件但只想提交 2 个，就先 `add` 那 2 个再 `commit`。

---

## 1. 六个命令覆盖 95% 的场景

```bash
git status          # 看现在哪些文件改了（最常用，不会写坏任何东西）
git add -A          # 把所有改动加入暂存区（准备提交）
git commit -m "说明" # 存成一次记录
git push            # 把本地记录传到 GitHub
git log --oneline   # 看历史记录（每条一行）
git pull            # 把 GitHub 上的新改动拉下来
```

> 💡 `git status` 是安全的，随时可以敲，它只读不写。不确定的时候先敲它。

---

## 2. 你现在的状态（已经查过了）

| 项 | 状态 |
|---|---|
| 仓库是否已初始化 | ✅ 已初始化（`I:\game\.git` 存在） |
| 有没有提交 | ✅ 5 个提交已在本地 |
| 工作区 | ✅ 干净（没有未提交的改动） |
| 远端地址 | ✅ 已配置为 `origin` |
| **缺什么** | ❌ **只差最后一次 `push`** |

也就是说：**代码已经全部存进本地仓库了，只剩上传。**

---

## 3. 正常情况下，只要一条命令

```bash
cd I:\game
git push -u origin main
```

- `-u` 的作用：把本地 `main` 和远端 `main` 绑定，**以后直接敲 `git push` 就行**，不用再写 `origin main`。

---

## 4. ⚠️ 但你的网络有问题（实测）

我测了你机器到 GitHub 的连通性：

| 目标 | 结果 |
|---|---|
| `github.com:443`（HTTPS 推送用） | ❌ 连接超时 / 被重置 |
| `ssh.github.com:443`（SSH 走 443 端口） | ✅ **可连，SSH 握手成功** |
| `api.github.com` | ✅ 可用 |

所以直接 `git push` 会报这类错：

```
fatal: unable to access 'https://github.com/...': Failed to connect to github.com port 443
```

**不要反复重试**，换下面的方案。

---

## 5. 方案 A：用 SSH 走 443 端口（推荐，长期免密）

这是国内网络下最稳的做法。一共 5 步。

### 第 1 步：生成密钥（一次性）

```powershell
ssh-keygen -t ed25519 -C "115992333+ddq12138@users.noreply.github.com"
```

连按三次回车（不设密码，或设了也行）。

生成两个文件：

- `C:\Users\21396\.ssh\id_ed25519` —— **私钥，绝对不能给任何人**
- `C:\Users\21396\.ssh\id_ed25519.pub` —— 公钥，可以公开

### 第 2 步：复制公钥内容

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"
```

把打印出来的一整行（以 `ssh-ed25519` 开头）**全部复制**。

### 第 3 步：粘贴到 GitHub

浏览器打开：<https://github.com/settings/keys>

点 **New SSH key** → Title 随便填（比如 `my-laptop`）→ Key 粘贴刚才复制的内容 → **Add SSH key**。

### 第 4 步：把远端地址改成 SSH 形式

```powershell
cd I:\game
git remote set-url origin ssh://git@ssh.github.com:443/ddq12138/bohai-ocean-forecast.git
```

> 注意这里是 `ssh.github.com` 和 `:443`——**不是**普通的 `github.com`。这就是绕过封锁的关键。

### 第 5 步：验证并推送

```powershell
ssh -T -p 443 git@ssh.github.com
```

第一次会问 `Are you sure you want to continue connecting?`，输入 `yes` 回车。
看到 `Hi ddq12138! You've successfully authenticated` 就成功了。

然后推送：

```powershell
git push -u origin main
```

✅ 完成。以后每次只需要 `git push`。

---

## 6. 方案 B：换网络（最省事）

如果有手机热点或别的网络：

```powershell
cd I:\game
git push -u origin main
```

弹出登录窗口时：

- 用户名填 `ddq12138`
- 密码**不是**你的 GitHub 登录密码，而是 **Personal Access Token（PAT）**

生成 PAT：<https://github.com/settings/tokens> → Generate new token (classic) → 勾选 `repo` → 生成后**立刻复制**（只显示一次）。

---

## 7. 报错对照表

| 报错关键字 | 原因 | 怎么办 |
|---|---|---|
| `Failed to connect ... port 443`<br>`Connection was reset` | 网络被阻断 | 用方案 A 的 SSH，或换网络 |
| `Authentication failed` | 密码/凭证不对 | HTTPS 要用 **PAT**，不是登录密码 |
| `Permission denied (publickey)` | SSH 公钥没加到 GitHub | 回到方案 A 第 3 步 |
| `Updates were rejected` | 远端有你本地没有的提交 | 先 `git pull --rebase` 再 `git push` |
| `nothing to commit` | 没有新改动 | 正常，你不需要提交 |
| `fatal: not a git repository` | 不在仓库目录 | 先 `cd I:\game` |

---

## 8. 以后改完代码的标准流程

```powershell
cd I:\game
git status                    # 1. 看看改了什么
git add -A                    # 2. 全部加入暂存区
git commit -m "改了 XXX"       # 3. 存一条记录（引号里写清楚改了什么）
git push                      # 4. 传到 GitHub
```

就这四步。

---

## 9. 三条保命规则

1. **不要提交密钥**。`.env`、`*.key`、`*.pem` 已经在 `.gitignore` 里了，别手动 `git add` 它们。
   一旦提交过，就算后来删掉，**git 历史里还在**，只能吊销重发。
2. **不要提交大文件**。这个仓库的 `.gitignore` 已经排除了 `*.npy`、`*.nc`、`*.model`、`runs/`、打包产物。几百 MB 的模型传上去会让仓库变得没法用。
3. **不确定就先 `git status`**。它是只读的，随便敲不会坏。

---

## 10. 你可能想知道的几个问题

**Q：我改坏了想回到上次提交的样子？**
```bash
git checkout -- 文件名        # 撤销单个文件的改动
git reset --hard HEAD         # 撤销所有未提交的改动（危险，会丢东西）
```

**Q：我想看看某个提交改了什么？**
```bash
git show 提交号              # 提交号用 git log --oneline 查
git diff                      # 看当前未提交的改动
```

**Q：仓库是私有的，别人能看到吗？**
不能。私有仓库只有你自己（和被邀请的协作者）能看。简历上放链接的话，建议临时设为 Public，或者截个图放进简历。

**Q：以后想传到另一个新仓库？**
```bash
git remote set-url origin <新仓库地址>
git push -u origin main
```
