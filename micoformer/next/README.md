# GenusNEXT 训练和推理

用经过 SHA256 验收的源码执行 `python -m micoformer.next.run --help`。仅支持双 CUDA BF16、V4.5.1、固定先验与 fixed_log PMA。显式选定两张空闲卡后在独立执行目录运行，外部应先核对设备授权、输入和源码清单，保留标准输出 JSONL。每个 run 绑定一个新本地目录和一个预先创建的独占 SSH 接收目录。训练不会隐式启动。

## 输入和训练时钟

`--inputs` 指向 V4.5.1 输入包。assets.json 是三个文件名到 SHA256 的映射，须由独立验收的清单产生。representatives.h5 的 X 是原始全库行号索引的 CSR。meta.npz 包含排序的 rows、对应的 lengths / gold、首轮 train 和固定 valid 的行号矩阵（负数补齐）、observed 词表、prior 先验和 tx / ti / tp / branch 树。calibration.json 中 weights 提供 mlm、continuous、presence 和 unifrac 的系数。实际训练每轮从相同的原始行池重新构建 GOLD 批次，恢复时按绝对步定位，验证不改变遮盖。

每次必须指定 `--revision`（已核验源码的完整提交号）、`--run`、`--target SSH_ALIAS:/absolute/run`、`--inputs` 和 `--until-step`（累计完成的绝对步数）。四种模式互斥。

- `--new` 从头开始，主干 200 × 10,039 步，上限含预热。
- `--resume` 从同目录最近的完整状态接续，补发尚未验收的文件。对半写文件停止，由操作者先核验。
- `--restore PATH --sha256 HEX` 将已验收的完整归档恢复到独立新目录。主干与降温分支都保留各自时钟。
- `--fork PATH --sha256 HEX` 从主干稳定期状态在新目录分出 20 × 10,039 步降温。父检查点、目标目录都与子分支隔离。数据时钟继续前进。

完整轮固定验证，每轮和中途指定终点回传完整状态，每五轮在日志中标记 milestone。接收端保留全部已验收版本，由实验归档策略决定长期保留范围。传输经 rsync 和 SSH，远端计算 SHA256 后无覆盖发布。失败重试耗尽即停止。本地最多同时保留上一份和一份待验状态，拿到匹配回执才回收上一份。完整状态包含优化器与随机状态，只能从可信来源加载。

## 下游

从 `micoformer.next.runtime` 导入 `load_encoder(path, expected_sha256, device=...)` 与 `export_batch(model, genus_ids, abundance, padding_mask)`。输入取自 `next.data.sample_from_row`，使用未变换的 Top512 丰度，真实属 ID 从 2 起。返回同次编码的 768 维 sample、逐属 tokens、genus_ids 与 padding_mask。PAD 输出为零，做下游注意力时仍需排除 PAD。
