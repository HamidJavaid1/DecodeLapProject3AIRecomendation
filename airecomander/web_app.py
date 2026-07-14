"""Project-level launcher for the Flask web application."""

from web.app import app


if __name__ == "__main__":
    app.run(debug=True)
