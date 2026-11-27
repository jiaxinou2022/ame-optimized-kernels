# 验证证据

`history/` 保存整理前原工作区的测量结果。JSON 保留逐轮 ROI、指令数、输入输出
SHA256 和 ELF SHA256；本机绝对路径统一替换为 `$LOCAL_WORKSPACE`。
原始 ELF、输入输出二进制、完整仿真日志和工具链未上传。

- `history/final-v4/`：最终候选，9 个 case，A/B/A/B。
- `history/control-fullzero-vs-selective-v2/`：相同 ABI 下只切换清零策略。
- `history/control-selective-vs-candidate-v3/`：相同 ABI 下只切换 top-k fast path。
- `history/final-v2/`、`final-v3/`、`pad-test/`：保留布局回退与定位证据。
- `history/correctness/`：原工作区 78 项正确性测试的报告、JUnit 和执行摘要。

历史 correctness 报告中的链接指向原工作区产物；本目录只包含上述文本证据。
独立仓库重新构建和测试的记录见 `current/`；常规复现产物写入忽略的 `build/`。
