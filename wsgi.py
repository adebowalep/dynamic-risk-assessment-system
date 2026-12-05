"""WSGI entry point for serving the Flask app with a production server such
as gunicorn, e.g. ``gunicorn wsgi:app``.
"""

from app import app

if __name__ == "__main__":
    app.run()
