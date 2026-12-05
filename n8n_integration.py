import os
from pathlib import Path

import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def send_report_to_n8n(payload):
    """Send a completed InsightIQ report to the n8n webhook."""

    webhook_url = os.getenv("N8N_WEBHOOK_URL")
    webhook_secret = os.getenv("N8N_WEBHOOK_SECRET")

    if not webhook_url or not webhook_secret:
        return {
            "configured": False,
            "success": False,
            "message": "n8n integration is not configured in .env.",
        }

    headers = {
        "Content-Type": "application/json",
        "x-insightiq-key": webhook_secret,
    }

    try:
        response = requests.post(
            webhook_url,
            json=payload,
            headers=headers,
            timeout=30,
        )

        try:
            response_data = response.json()
        except ValueError:
            response_data = {"message": response.text[:1000]}

        return {
            "configured": True,
            "success": response.ok,
            "status_code": response.status_code,
            "response": response_data,
        }

    except requests.RequestException as exc:
        return {
            "configured": True,
            "success": False,
            "message": f"Could not reach n8n: {exc}",
        }
