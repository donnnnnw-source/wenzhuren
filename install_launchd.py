#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
macOS 用户级 launchd 常驻保活管理工具（六盘 30 秒准实时盯盘与收盘无损备份）
================================================================================
用途：
  将 auto_monitor_trader.py 注册为当前登录用户的 LaunchAgent，使守护进程彻底脱离对话窗口：
  - 系统重启 / 休眠唤醒后自动拉起；
  - 进程意外退出时 15 秒自动重启（KeepAlive + ThrottleInterval）；
  - 日志输出到项目目录下的 .launchd_monitor.log（不入 Git）。

用法示例：
  python3 install_launchd.py --print-plist    # 仅预览生成的 plist 内容（不改系统）
  python3 install_launchd.py --install        # 安装并立即启动 LaunchAgent
  python3 install_launchd.py --status         # 查看运行状态与最近日志
  python3 install_launchd.py --uninstall      # 停止并卸载 LaunchAgent
"""

import argparse
import os
import plistlib
import subprocess
import sys
from typing import Any, Dict

LABEL = "com.wenzhuren.multifactor.monitor"


def get_plist_path() -> str:
    return os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")


def build_plist_dict(repo_dir: str, python_bin: str = "") -> Dict[str, Any]:
    py = os.path.abspath(python_bin or sys.executable)
    script = os.path.join(os.path.abspath(repo_dir), "auto_monitor_trader.py")
    log_file = os.path.join(os.path.abspath(repo_dir), ".launchd_monitor.log")
    env_vars = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONUNBUFFERED": "1",
        "LC_ALL": "zh_CN.UTF-8",
    }
    webhook = os.environ.get("WEN_ALERT_WEBHOOK_URL", "").strip()
    if webhook:
        env_vars["WEN_ALERT_WEBHOOK_URL"] = webhook

    return {
        "Label": LABEL,
        "ProgramArguments": [
            py,
            script,
            "--market",
            "全部",
            "--race-v2",
            "--watch",
            "--interval",
            "30",
            "--confirm-ticks",
            "2",
            "--eod-backup",
        ],
        "WorkingDirectory": os.path.abspath(repo_dir),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 15,
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "EnvironmentVariables": env_vars,
    }


def _launchctl(args: list) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl"] + args, capture_output=True, text=True)


def install_agent(repo_dir: str) -> int:
    if sys.platform != "darwin":
        print("[错误] 仅支持 macOS (darwin) 系统。", file=sys.stderr)
        return 1
    plist_path = get_plist_path()
    os.makedirs(os.path.dirname(plist_path), exist_ok=True)
    data = build_plist_dict(repo_dir)

    # 若已存在则先优雅卸载，避免双进程并跑
    uid = os.getuid()
    _launchctl(["bootout", f"gui/{uid}", plist_path])

    with open(plist_path, "wb") as f:
        plistlib.dump(data, f)

    res = _launchctl(["bootstrap", f"gui/{uid}", plist_path])
    if res.returncode != 0:
        # 兜底兼容旧版 macOS launchctl load
        res2 = _launchctl(["load", "-w", plist_path])
        if res2.returncode != 0:
            print(f"[失败] 启动 LaunchAgent 失败: {(res.stderr or res2.stderr).strip()}", file=sys.stderr)
            return 1

    print(f"[已安装并启动] {LABEL}")
    print(f"  配置文件: {plist_path}")
    print(f"  运行日志: {data['StandardOutPath']}")
    return 0


def uninstall_agent() -> int:
    if sys.platform != "darwin":
        print("[错误] 仅支持 macOS (darwin) 系统。", file=sys.stderr)
        return 1
    plist_path = get_plist_path()
    uid = os.getuid()
    _launchctl(["bootout", f"gui/{uid}", plist_path])
    _launchctl(["unload", "-w", plist_path])
    if os.path.exists(plist_path):
        os.remove(plist_path)
    print(f"[已停止并卸载] {LABEL}")
    return 0


def status_agent(repo_dir: str) -> int:
    plist_path = get_plist_path()
    print(f"配置文件: {plist_path} ({'存在' if os.path.exists(plist_path) else '未安装'})")
    if sys.platform == "darwin":
        uid = os.getuid()
        res = _launchctl(["print", f"gui/{uid}/{LABEL}"])
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if any(k in line for k in ("state =", "pid =", "last exit code", "runs =")):
                    print(" ", line.strip())
        else:
            print("  服务状态: 未运行")
    log_file = os.path.join(os.path.abspath(repo_dir), ".launchd_monitor.log")
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            tail = f.readlines()[-10:]
        print("--- 最近日志 ---")
        for ln in tail:
            print(ln.rstrip())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="macOS launchd 常驻盯盘保活服务管理工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--install", action="store_true", help="安装并立即启动常驻服务")
    group.add_argument("--uninstall", action="store_true", help="停止并卸载常驻服务")
    group.add_argument("--status", action="store_true", help="查看服务运行状态与最近日志")
    group.add_argument("--print-plist", action="store_true", help="仅打印将生成的 plist XML（不写入）")
    args = parser.parse_args()

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    if args.print_plist:
        xml_bytes = plistlib.dumps(build_plist_dict(repo_dir))
        print(xml_bytes.decode("utf-8"))
        return 0
    if args.install:
        return install_agent(repo_dir)
    if args.uninstall:
        return uninstall_agent()
    return status_agent(repo_dir)


if __name__ == "__main__":
    raise SystemExit(main())
