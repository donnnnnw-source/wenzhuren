#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单源 HTML 同步与一致性校验工具
================================
说明：
- index.html 为唯一源文件（Single Source of Truth），便于 GitHub Pages 直接托管；
- 本脚本自动将其同步为「文主任多因子选股工具.html」，方便 Mac/Windows 访达双击离线打开；
- 支持 --check 模式用于自动化测试与提交前检查，防止双份文件漂移。

用法：
  python3 sync_html.py          # 同步 index.html -> 文主任多因子选股工具.html
  python3 sync_html.py --check  # 仅校验两份文件 SHA256 是否完全一致
"""

import argparse
import hashlib
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_HTML = os.path.join(BASE_DIR, "index.html")
DST_HTML = os.path.join(BASE_DIR, "文主任多因子选股工具.html")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="同步 index.html 至 文主任多因子选股工具.html")
    parser.add_argument("--check", action="store_true", help="仅检查一致性，不执行写入")
    args = parser.parse_args()

    if not os.path.exists(SRC_HTML):
        print(f"[错误] 未找到源文件: {SRC_HTML}", file=sys.stderr)
        return 1

    if args.check:
        if not os.path.exists(DST_HTML):
            print(f"[失败] 缺失目标文件: {DST_HTML}", file=sys.stderr)
            return 1
        src_hash = sha256_file(SRC_HTML)
        dst_hash = sha256_file(DST_HTML)
        if src_hash != dst_hash:
            print("[失败] index.html 与 文主任多因子选股工具.html 内容不一致，请运行 python3 sync_html.py 同步！", file=sys.stderr)
            return 1
        print(f"[通过] 两份 HTML 文件完全一致 (SHA256: {src_hash[:12]}...)")
        return 0

    shutil.copyfile(SRC_HTML, DST_HTML)
    digest = sha256_file(DST_HTML)
    print(f"[完成] 已同步 index.html -> 文主任多因子选股工具.html (SHA256: {digest[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
