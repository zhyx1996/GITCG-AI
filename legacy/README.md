# 早期模型

这里保留 V1 的原始模型（`model.py`）、多目标适配（`policy.py`）、离线训练和模拟器测试。公共数据转换模块 `bridge.py` 仍位于仓库根目录。当前 V2、V3 代码在 [nextgen/](../nextgen/)。

旧版脚本改用模块方式，从仓库根目录运行。

```powershell
python -m unittest legacy.test_bridge
python -m legacy.train --help
python -m legacy.smoke --help
```

旧代码中的 `from model import ...` 改为 `from legacy.policy import ...`。实战测试入口为 `python -m legacy.smoke --live`。
