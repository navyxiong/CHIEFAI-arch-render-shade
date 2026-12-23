"""重建 docs/assets/modes_contact_sheet.png 预览图。

运行：
    python docs/assets/generate_preview.py
依赖：torch、numpy、pillow（与节点一致）。
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(os.path.dirname(here))
out = os.path.join(here, "modes_contact_sheet.png")
subprocess.check_call([sys.executable, os.path.join(root, "tests", "test_arch.py"), out])
print("已生成：", out)
