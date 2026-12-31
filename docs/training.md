# 复现实验

在仓库根目录执行。训练脚本读取本地资产，下载步骤集中在 [k12/fetch.py](../k12/fetch.py)，其中固定了各模型和数据的版本。项目不分发数据集、权重、离线依赖或训练缓存，请按上游许可使用。

## 环境与测试

建议 Python 3.12 虚拟环境。先按 [PyTorch 官方说明](https://pytorch.org/get-started/previous-versions/) 安装与设备匹配的 torch、torchvision，再安装其余依赖。Apple Silicon 用 mps，Linux 或 Windows 的 NVIDIA 显卡用 cuda，也支持 CPU 调试小模型。Windows 可设置环境变量 PYTHONUTF8=1。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

无资产时运行 16 项测试，另 8 项模型与真实数据集测试按需跳过。准备好三个模型、Qwen 处理器和几何数据后再次运行即可覆盖全部 24 项。用例覆盖图像分组、掩码位置、KV 缓存、奖励边界、组内优势、有效裁剪、冻结参考策略、断点恢复与结果复算。

## MiniMind 图表训练

```bash
python -m k12.fetch mini
python -m k12.data --device mps --external 64
python -m k12.train --device mps
python -m k12.eval --device mps --split dev
python -m k12.eval --device mps --external
python -m k12.verify --device mps
python -m k12.repeat --device mps
python -m k12.solve data/images/tiles_0_1_2.png "两列一共有多少格？" --device mps
```

- [配置](../configs/mac.json)固定起点。用 [MiniMind2-Small](https://huggingface.co/jingyaogong/MiniMind2-Small) 进行 45 步数学文本继续预训练。随后用 [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) 的冻结特征做 95 步图文对齐、420 步 SFT。每批 12 个样本，带步骤和直接作答比例为 3 比 1。每 5 批中有 1 批纯文本。
- 196 个投影向量在图表实验中池化为 4 个区域向量，左右两列共享读数网络。把读数分布映射为 2 个可微数字向量，与区域向量拼接。SFT 使用回复交叉熵与权重 0.25 的读数损失，忽略视觉前缀、题干和填充。真实几何题绕开双列读数模块。
- 每个 RL 阶段采样 40 批，每批 4 个问题、每题 4 个候选。格式可解析得 1 分，数值正确加 2 分，截断、重复答案或非法格式得 0 分。判分器按分数比较，拒绝任意表达式求值。Pass@k 用组合数估计，训练仅保留同题中既有正确又有错误答案的组。
- 使用完整温度分布，重算行为策略与参考策略的回复 token 对数概率。组内奖励按总体标准差归一化，GRPO 在 token 维裁剪比率，GSPO 先对有效 token 的对数比取均值再指数化。裁剪半径分别为 0.2 与 0.01，KL 系数为 0.04。当前实验同时改变裁剪粒度和半径，不能把差异归因于单一因素。
- 继续训练可给原命令加 `--resume`。新实验应使用独立的 `--out` 目录。默认检查点和逐步日志位于 weights/mac，预测位于 reports/mac，重复种子结果位于 reports/repeated。报告命令固定复查版本库中的 [results](../results)，不会拿新的实验覆盖已发布数据。
- 公开版通过 Transformers 实例化解码器，沿用原实验的张量命名并以原检查点复测。硬件、初始化、浮点精度和软件版本可能影响从头训练的结果。交互报告直接复算历史输出，适合快速检查判分逻辑。

## Geometry3K

```bash
python -m k12.fetch geometry
python -m k12.geometry --features --device mps
python -m k12.real --device mps
```

按测试、验证、训练的顺序保留图像，优先保护留出集。图像指纹覆盖 RGB 像素与尺寸，无法排除所有旋转、改字或近重复题。去重后过滤含根式、π 等不能由当前判分器直接处理的答案。几何题不添加伪推导，保留 196 个视觉向量，对齐 1 轮、SFT 2 轮。详细计数见[过滤统计](../results/splits.json)。

## Qwen2.5-VL-3B 单卡试验

[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 使用独立视觉塔，不加载 MiniMind 权重。下面是 CUDA 入口，正式单卡结果尚未发布。准备约 8 GB 模型下载空间及额外的缓存和训练空间。

```bash
python -m k12.fetch qwen
python -m k12.data --charts-only
python -m k12.geometry
python -m gpu.qwen
python -m gpu.train --pilot
python -m gpu.screen
python -m gpu.train
```

[默认配置](../configs/rtx.json)冻结底座和视觉塔，训练语言模型最后 16 层注意力投影的 rank 8 LoRA，共 1,638,400 个参数。使用 BF16、梯度检查点、逐候选重打分和共享底座的参考适配器。正式 SFT 为 512 次更新，每次包含 3 道真实几何题与 1 道合成图表题，仅合成部分有带步骤监督。两个 RL 分支各抽取 160 个几何题组。

快跑与正式训练使用不同目录。重复命令会校验配置并接续最近断点。先比较 weights/qwen 下的验证统计，选定一个训练阶段后执行 `python -m gpu.train --test sft`，可按验证结果将 sft 换成 grpo 或 gspo。若基座更好，同样应报告退化情况。记录有效组数和参数更新数，全错或全对时不会更新。

Mac 的小规模试跑使用 `python -m gpu.train --pilot --device mps` 与 `python -m gpu.screen --device mps`。后者仅从训练集中选出首个有奖励差异的组，检验参数更新，不计入正式评测。
