# 解决 Conda 「Terms of Service have not been accepted」错误

## 方法一：在 WSL 里接受条款（推荐先试）

在**出现该错误的同一个 WSL 终端**中执行（不要用 PowerShell）：

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

然后重新执行你之前的 conda 命令（如 `conda create` / `conda install`）。

若提示 `invalid choice: 'tos'`，说明当前 conda 版本较旧，请用方法二。

---

## 方法二：改用 conda-forge，不再依赖 Anaconda 官方频道

在 WSL 终端执行：

```bash
# 移除需要同意条款的默认频道
conda config --remove channels https://repo.anaconda.com/pkgs/main 2>/dev/null
conda config --remove channels https://repo.anaconda.com/pkgs/r 2>/dev/null

# 仅使用 conda-forge（无需接受 ToS）
conda config --prepend channels conda-forge
conda config --set channel_priority flexible
```

之后用 `conda install` 时优先从 conda-forge 拉包，一般不会再触发该错误。

---

## 方法三：非交互环境（脚本/CI）自动接受 ToS

若在脚本或 CI 里跑 conda，可先安装插件并设置环境变量：

```bash
conda install -n base conda-anaconda-tos
export CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes
```

然后再执行你的 conda 命令。
