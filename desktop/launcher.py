
"""
InkSense Desktop Application

Launches the existing Flask application
inside a native macOS window.
"""

import threading

import webview

from werkzeug.serving import make_server

import sys
from pathlib import Path

# Resolve the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python module search path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app


class FlaskServer:
    """Run Flask in a background thread."""

    def __init__(self):
        self.app = create_app()

        # Automatically select an available local port.
        self.server = make_server(
            "127.0.0.1",
            0,
            self.app
        )

        self.port = self.server.server_port

        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True
        )

    def start(self):
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.thread.join(timeout=5)


def main():
    """Start the InkSense desktop application."""

    print("Initializing InkSense Desktop...")

    flask_server = FlaskServer()

    try:
        flask_server.start()

        url = (
            f"http://127.0.0.1:"
            f"{flask_server.port}"
        )

        print("Flask server started.")
        print("Application URL:", url)

        window = webview.create_window(
            title="InkSense - Chinese Painting Aesthetic Classification",
            url=url,
            width=1250,
            height=850,
            min_size=(1000, 700),
            resizable=True
        )

        webview.start(debug=False)

    finally:
        flask_server.stop()
        print("InkSense Desktop stopped.")


if __name__ == "__main__":
    main()
