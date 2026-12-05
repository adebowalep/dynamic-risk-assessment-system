"""Production entry point: ``gunicorn risk_assessment.wsgi:app``."""

from risk_assessment.api import create_app

app = create_app()
