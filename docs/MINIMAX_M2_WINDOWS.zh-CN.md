# 在 Windows 上用 Strata 运行 MiniMax M2.7

适用于 64 位 Windows 和 NVIDIA 显卡。请使用本 fork 的源码和配套引擎。上游 Strata 安装器有自己的模型列表。模型权重需要单独取得。

## 准备文件

1. 安装 Python 3.12 x64，保留 Python 启动器。用 Git 克隆此仓库，或从 GitHub 下载源码 ZIP 并解压。整个过程在仓库根目录使用 PowerShell。
2. 把同一版 RP 权重的 `model.json`、`.m2rp` 文件、专家顺序 `.order` 文件、`tokenizer.json` 和 `chat_template.jinja` 放在同一目录，不要改名。保留随包的许可文件。也可以使用 Unsloth UD-Q4_K_M 全套 GGUF 分片，放在另一个目录中。
3. 运行以下命令，查看显卡的计算能力并安装服务依赖。上次已经创建过虚拟环境时可以跳过创建步骤。

```powershell
nvidia-smi --query-gpu=index,pci.bus_id,name,compute_cap,memory.free --format=csv
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r terminal/requirements.txt
```

去掉 `compute_cap` 的小数点，得到架构号。例如 8.6 对应 SM86，8.9 对应 SM89。支持的编译目标从 7.5 起。多卡推理要求所有选中的卡具有相同的计算能力。

## 取得 Windows 引擎

**下载构建产物**。在本 fork 的 Actions 页打开 MiniMax Windows CUDA，选择通过的构建。登录 GitHub 后，下载与自己显卡架构相符的 artifact。源码和构建产物尽量选用同一个提交。把整个压缩包解压到仓库的 `engine\build\m27\src\minimax_m2`，使下面这条命令能直接运行。请保留同目录的 DLL、清单和许可文件。使用打包好的引擎可以跳过编译步骤。

```powershell
.\engine\build\m27\src\minimax_m2\strata-minimax-m2.exe --help
```

**也可以自行编译**。需要 Visual Studio 2022 的 C++ 桌面开发工具和支持本卡的 CUDA Toolkit。CI 使用 CUDA 12.9。在仓库根目录打开 Developer PowerShell for VS 2022，选择 x64 编译环境。把架构号改成上一步查到的数字。

```powershell
$arch = 89
.\.venv\Scripts\python.exe -m pip install -r terminal/requirements-build.txt
$env:Path = "$PWD\.venv\Scripts;$env:CUDA_PATH\bin;$env:Path"
cl
nvcc --version
cmake -S engine -B engine/build/m27 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$arch" -DSTRATA_BUILD_MINIMAX_M2=ON -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build/m27 --target strata-minimax-m2 -j 4
```

## 先检查容量，再启动

把 `$model` 改成自己的权重目录。显卡按 PCI 总线顺序编号，单卡可用 `0`，双卡可用 `0,1`。第一次建议选 8K 上下文、关闭思考。Tier B 把放不进显存的专家保留在主存。

```powershell
$model = 'D:\Models\mindOpen60'
$gpu = '0'
$opts = @('minimax-m2', '--model-path', $model, '--gpu', $gpu, '--tier', 'B', '--context', '8192', '--thinking', 'off', '--port', '8095')
.\.venv\Scripts\python.exe terminal/strata.py @opts --plan
```

**请读最后一行。** 如果出现 `Current RAM passes this check.`，可以尝试启动。即便退出码为 0，仍可能显示 `Not enough free RAM`。规划时会检查可用物理内存和系统提交额度。多卡还会参考 Windows 驱动报告的共享内存预算。

- 如果主存或共享内存不够，可以把 `'B'` 改为 `'auto'`，重新设置 `$opts` 并运行规划。自动分层可能从磁盘读取冷专家。推荐本地 SSD，网络盘可能非常慢。
- 若显卡同时带桌面，可在规划前运行 `$opts += @('--vram-reserve-mib', '1024')`，给每张卡多留 1 GiB。主干、KV 和工作区仍需能放入显存。
- 遇到架构不匹配时，检查下载的 SM 版本和实际选中的卡。遇到 DLL 缺失时，先检查引擎压缩包是否完整解压。自己编译的版本需确保 CUDA 运行库能被找到。

```powershell
.\.venv\Scripts\python.exe terminal/strata.py @opts
```

终端显示服务就绪后，在另一个 PowerShell 窗口运行 `(Invoke-RestMethod http://127.0.0.1:8095/v1/models).data.id` 查询模型名。保持服务窗口运行，Ctrl+C 停服。

## 接入 SillyTavern

选择聊天补全和 OpenAI 兼容连接，基础地址填 `http://127.0.0.1:8095/v1`，选上一步查到的模型名。这里假设酒馆和服务都直接运行在同一台电脑上。服务会自己套用聊天模板。想开启思考时把 `'off'` 改成 `'on'`，重新设置 `$opts` 并重启。聊天补全请求还可以用 `reasoning_effort` 覆盖默认设置。

反馈时请附上提交号、显卡型号和数量、系统可用内存、权重版本、命令参数、规划结果和脱敏后的报错。请勿附带 API 密钥或私人聊天。

[内存分层、自动调优和测试命令](MINIMAX_M2.md)
