# 车身几何补全与轮廓配准

**Vehicle shape completion and silhouette registration**

本项目用 ModelNet40 的汽车类别构建共享车身原型，比较八种几何补全方法在不同配准方式下的轮廓 IoU 和三维表面距离。支持直接提取网格和坐标 MLP 拟合。公开仓库仅含源码、自动化测试、安装说明与公开输入的校验清单。运行时在本机生成网格、图表和统计记录。

## 1. 安装 CPU 环境

下载 ZIP 后先解压，进入含 `pyproject.toml` 的目录。推荐 64 位 CPython 3.12、至少 3 GB 可用空间。基础流程无需显卡或 PyTorch。安装完整神经网络环境需要额外空间。Windows 11 x64 上使用 CPython 3.12.16 完成测试，Linux x86-64 仅检查了基础依赖的 wheel 可用性。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

如果系统不允许执行激活脚本，可以跳过激活，把后续命令的 `python` 换成 `.\.venv\Scripts\python.exe`。如果没有 `py`，请用本机的 Python 3.12 可执行文件创建环境。

**Linux / Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## 2. 无需下载数据的检查

```bash
python -m vehicle_completion.review doctor
python -m unittest discover -s tests -v
python -m vehicle_completion demo
```

环境检查显示包版本。基础环境预期通过 25 项测试并跳过 3 项可选测试。完整环境执行全部 28 项。示例使用程序构造的形状，输出保存在 `outputs/demo/`。可用 Blender 导入生成的 GLB。重复运行请使用新目录，例如 `python -m vehicle_completion demo --out outputs/demo-2`。

## 3. 公开数据与几何重建

数据来自 [Princeton ModelNet40](https://modelnet.cs.princeton.edu/download.html) 的 `car` 类原始 OFF 文件，限学术研究，请遵守来源说明。程序按需读取原始 ZIP，逐文件核对 [SHA-256](vehicle_completion/modelnet40.sha256)，缓存在用户主目录的 `.cache/avc/modelnet40-car` 下。完整缓存约 0.94 GiB。

```bash
python -m vehicle_completion.review run --profile quick --jobs 2
python -m vehicle_completion.review fetch --profile full
python -m vehicle_completion.review run --profile full --offline --jobs 3
python -m vehicle_completion.review audit --profile full
```

若网络不支持分段下载，可先下载[原始发行包](https://modelnet.cs.princeton.edu/ModelNet40.zip)，再用下列命令导入。替换为自己的 ZIP 路径即可，后续命令可使用 `--offline`。

```bash
python -m vehicle_completion.review fetch --profile full --archive "../ModelNet40.zip" --offline
```

## 4. 可选的神经网络拟合

先完成上面的完整数据下载。以下命令安装 CPU 版 PyTorch 和几何、融合测试依赖。神经分支使用带正弦、余弦位置特征的五层隐藏层 MLP，每层宽 128。每组目标用种子 313、314、315 分别拟合 3,800 步。

```bash
python -m pip install -r requirements-extra.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu"
python -m pip check
python -m unittest discover -s tests -v
python -m vehicle_completion.review run --profile neural --offline --jobs 4
python -m vehicle_completion.review audit --profile neural
```

## 5. 对照与复核

| 档位 | 训练 / 测试车模 | 视角数 | 评分行数 | 用途 |
|---|---:|---:|---:|---|
| `quick` | 9 / 4 | 32 | 288 | 验证安装和数据流程 |
| `full` | 197 / 100 | 800 | 7,200 | 直接提取网格 |
| `neural` | 197 / 100 | 800 | 21,600 | 8 个目标、3 个种子 |

每行包含八个候选在同一条件下的分数。完整两档共用相同测试对象。`audit` 从本次 CSV 校验配对关系并重算按测试车模配对的 95% bootstrap 区间。程序不会在已有结果目录上重新训练。内存受限时可设 `--jobs 1`。

- `outputs/<profile>/environment.json` 记录运行时依赖版本。
- `outputs/<profile>/summary.json` 和 `per-car.json` 记录统计汇总和逐车数值。
- `outputs/<profile>/<fit>/` 包含网格、`scores.csv`、`geometry.csv` 和网格诊断。`<fit>` 是 `direct` 或种子编号。

完成全部三个档位后，可以从本机评分记录生成参考文件和对照图，再对独立运行逐车核验。下列命令使用新的输出路径。

```bash
python -m vehicle_completion.public_report --runs outputs --reference outputs/reference.json --svg outputs/review.svg
python -m vehicle_completion.review check --profile neural --reference outputs/reference.json
python -m vehicle_completion.review run --profile quick --offline --out outputs/quick-repeat --verify outputs/reference.json
```

首次导出前请确认参考文件不存在。使用 `--out` 自定义结果目录时，`audit` 也要传入同一目录。`--verify` 比较的参考来自自己之前的运行。公开样本使用合成投影与固定的下部缺失，结果用于评估配准敏感性，不代表实车的毫米级精度。
