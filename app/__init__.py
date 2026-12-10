
"""
Chinese Painting Aesthetic Classification
Flask application initialization.
"""

from flask import Flask

from app.routes import main


def create_app():
    """Create and configure the Flask application."""

    app = Flask(__name__)

    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
    app.config["SECRET_KEY"] = "local-research-application"

    app.register_blueprint(main)

    return app
