# MiCoFormer-NEXT-Genus-192

此分支在 e76f83b 的双视图训练入口上使用 V4.5.1 三分区、固定 B10R35 索引。训练全局 192，每张卡处理同一批的一个视图。Top512、fixed_log 输入与目标、MLM 20%、Query 10%、固定先验、标准 Encoder 和 fixed_log PMA 保持不变。模型导出仍使用 `micoformer.next.runtime.load_encoder` 与 `export_batch`。

训练及标定时，两个 DataLoader worker 仅将 UniFrac 的 `edge_mass` 作为 CPU Tensor 通过共享内存传递。主进程还原 NumPy 视图，保留既有模型输入、顺序和掩码。验证与最终测试仍走原加载方式。训练取批超时为 30 秒。启动前检查 `/dev/shm` 可用空间。在 Python 3.11 运行目录下创建短临时子目录（如 `runs/cache`）并将 `TMPDIR` 指向其绝对路径，worker 内对同一目录使用相对路径以避免 Unix socket 路径过长。

## 输入准备（CPU）

在仓库根运行以下命令。环境变量 `SELECTION` 指向已经验收的 192 选样结果目录，含 SELECTION.json、CANDIDATE.json 和二者引用的数据。`BASE` 只需要原先已验收的 V4.5.1 meta.npz 与 representatives.h5。`INPUTS` 是要新建的独立目录。

```bash
python micoformer/next/prepare192.py --selection "$SELECTION" --base "$BASE" --output "$INPUTS"
```

- 参考生成环境为 Python 3.11、NumPy 2.4.6。输入受 SHA256 限定。仅复用原始 CSR、先验、树和全体代表行号。生成后核对 assets.json 和 inputs192.EXPECTED。若首次 12 轮与冻结索引有任何差异，停止。远端传输需展开 representatives.h5 软链接，再核对四个文件的哈希。大文件不进入 Git。
- 训练 1,573,349 条，后备词表只取训练行的 7,230 个属。每轮 8,194 个完整批次和 101 条尾批，共 8,195 步。内部测试 32,779 条取自旧 160 的训练范围，不能继承其训练状态。验证 32,810 条，保留原 206 批。测试单独固定为 205 批。评估批量上限均为 160。
- 每轮固定 1,681 个同叶 F，574 个 96+96 的 A，819 个 64+64+64 的 B。部分标签批 P 用 48+144，余下进入按长度混合的批次。F 按叶内 35% 向下取整。A/B/P 限同一长度带和单 Study 连通组至多一半。轮换只在同叶同长度带内换位。为和选型实验保持一致，先按叶内 40% 预留 F，匹配 P、A、B 后再释放多余的 F。
- 预生成 plans.npy 和 kinds.npy，分别记录每批 H5AD 原始行号和批型。末尾 -1 由加载器过滤。轮换依赖历史，按顺序准备 220 轮，训练只读。200 轮属于主干，额外 20 轮保证在主干末步分出独立降温时仍有计划。按完成步数除以 8,195 得到绝对轮和轮内批次偏移。训练掩码以原始行号与绝对轮为键，验证与测试分别使用固定的第 2、3 随机流。

## 单独标定与训练

仅在获准的双 CUDA BF16 设备上执行。先核对实际加载的源码和完整提交号 `REV`，选择两张空闲卡。程序不会自动选卡或回退到 CPU。初始梯度校准只读第 0 轮前 12 个训练批次，不创建优化器。命令只标定，不启动训练。

```bash
python -m micoformer.next.calibration --inputs "$INPUTS" --revision "$REV"
```

结果写入新的 calibration.json，保留梯度内积矩阵、批次摘要和四个系数。沿用 Encoder 梯度比例 1、0.3、0.1，UniFrac 相对于其他目标合力为 0.0002。正式入口验证源码标识、输入、批次顺序与权重复算结果。跨机器恢复时保留完全相同的校准文件。

启动训练必须显式指定以下参数。可先用 `python -m micoformer.next.run --help` 查看。保留标准输出 JSONL，传输和状态回执在本次独立目录中。

- `--inputs`、`--revision`、`--run`、`--target SSH_ALIAS:/absolute/unique/run`、`--until-step` 必填。终点为已经完成的绝对步数。接收目录须预先创建且独占。
- `--new` 从头开始，前 20,000 步线性预热，随后保持 1.5e-4。主干上限 1,639,000 步。无自动降温。
- `--resume` 恢复本地最近的完整检查点并补发回执。`--restore PATH --sha256 HEX` 从可信的完整归档恢复到新目录。两者核验合同并恢复优化器状态和随机状态。分区、计划、校准、提交号和设备数必须一致。
- `--fork PATH --sha256 HEX` 从主干稳定期检查点分出独立 163,900 步的降温分支，沿用绝对数据时钟。训练模式互斥。
- 每轮固定验证。每轮和中途指定终点回传完整状态。每五轮标记 milestone。远端 SHA256 验收后才回收上一份，失败保留待验文件并停止。接收端保留已验收版本。

## 最终内部测试

选模结束后，才显式运行 `python -m micoformer.next.final_test`，需要 `--inputs`、`--revision`、`--checkpoint`、`--sha256` 和新的 `--output`。只读取可信的本版本完整检查点。训练每轮只调用验证，独立测试不参与权重标定或选模。测试来源不能支持对原 160 的共同盲测，也不能替代外部新注释宏基因组评估。
