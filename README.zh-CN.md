# OrderPlace

利用大语言模型与进化搜索自动发现宏单元排序策略，通过共享引导位置上的贪心探测筛选候选，再进行 EA 布局优化。

[论文](https://arxiv.org/abs/2606.08904) · [English README](README.md)

## 快速开始

建议使用 Linux 和 Python 3.10 及以上版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

最后一条命令使用随仓库提供的四宏单元合成数据，在临时目录完成策略搜索与短程 EA 复跑，不需要 API 密钥或真实数据集。示例使用 `adaptec1` 配置名，但不是 Adaptec1 真实基准，不能用于论文结果对比。

真实实验需要自行准备数据并设置：

```bash
export ORDERPLACE_DATA_ROOT=/path/to/benchmarks
python scripts/check_environment.py --dataset adaptec1
```

安装 LLM 依赖：`python -m pip install -r requirements-llm.txt`。随后按英文 README 的完整命令配置 provider、模型、种子及搜索预算。

- [数据准备](docs/DATASETS.md)：Bookshelf 文件布局、EAPlace 与 Ariane 接入。
- [实验运行](docs/EXPERIMENTS.md)：搜索、消融、续跑、多种子复跑与输出。
- [策略接口](docs/STRATEGIES.md)：静态和动态策略的定义方式。
- [发布说明](docs/RELEASE_NOTES.md)：此次公开版的整理范围。

公开目录保留原始算法、网格数值及数据集缩放流程；路径通过参数或环境变量配置。历史实验结果、缓存、私有配置和数据集不随源码分发。上游 MIT 版权声明保留在 LICENSE 中。
