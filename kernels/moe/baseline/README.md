# SF 优化前基线

这里保存 `transplant/ame` 中 SF 优化前的两个 MLIR 文件和配套 driver，
与当前候选分别构建；两者共享 runtime、链接脚本和工具链。
它已包含更早的 mapping/expand 优化，不是最初的标量实现。

运行 `bash scripts/build.sh baseline` 后，产物位于 `build/baseline/`。
当前 SF driver 的 ABI 已增加参数，不能与这里的旧 SF MLIR 混用。
