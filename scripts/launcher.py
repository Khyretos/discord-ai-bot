#!/usr/bin/env python3
"""
Launcher for Discord AI Bot and Settings UI.
Starts both processes and handles shutdown.
"""

import os
import signal
import subprocess
import sys
import time

# Get the directory where this launcher script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Full paths to the bot and UI scripts
BOT_SCRIPT = os.path.join(BASE_DIR, "bot.py")
UI_SCRIPT = os.path.join(BASE_DIR, "settings_ui.py")
4355322

# Optional: Set to True to auto‑restart the bot if it crashes
AUTO_RESTART_BOT = True

processes = []
restart_bot = AUTO_RESTART_BOT


def signal_handler(sig, frame):
    """Handle Ctrl+C and termination signals."""
    global restart_bot
    restart_bot = False  # prevent auto‑restart loops during shutdown
    print("\n🛑 Shutting down...")
    for proc in processes:
        if proc.poll() is None:  # still running
            proc.terminate()
    sys.exit(0)j