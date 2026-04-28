"""
Alert system — sends drift notifications.
Console logging is always on. Email + Slack are optional and only fire
if the env vars are set. Both free services.
"""
import json
import logging
import smtplib
from email.mime.text import MIMEText
from typing import Optional

import requests

from config.settings import ALERT_EMAIL, SLACK_WEBHOOK_URL

logger = logging.getLogger(__name__)


def send_drift_alert(
    n_drifted: int,
    n_total: int,
    top_drifted_features: list[str],
    drift_score_summary: Optional[dict] = None,
):
    """
    Fire all configured alert channels when drift is detected.
    At minimum always logs to console.
    """
    msg = _build_alert_message(n_drifted, n_total, top_drifted_features)

    # always log — this is the free, no-config alert
    logger.warning("=" * 60)
    logger.warning("🚨 DATA DRIFT ALERT — RETRAINING RECOMMENDED")
    logger.warning(msg)
    logger.warning("=" * 60)

    # optional Slack webhook — totally free, just needs a webhook URL
    if SLACK_WEBHOOK_URL:
        _send_slack(msg)

    # optional email — needs SMTP config
    if ALERT_EMAIL:
        _send_email(msg)


def _build_alert_message(n_drifted: int, n_total: int, features: list[str]) -> str:
    pct = round(n_drifted / n_total * 100) if n_total > 0 else 0
    feat_list = ", ".join(features[:5])  # truncate to avoid spam
    return (
        f"Data drift detected in {n_drifted}/{n_total} features ({pct}%).\n"
        f"Most affected: {feat_list}\n"
        f"Recommendation: Review recent data and consider retraining the model."
    )


def _send_slack(message: str):
    try:
        payload = {
            "text": f"*MLForge Drift Alert* 🚨\n{message}",
            "username": "MLForge Monitor",
        }
        resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=5)
        if resp.status_code == 200:
            logger.info("Slack alert sent")
        else:
            logger.warning(f"Slack alert failed: {resp.status_code}")
    except Exception as e:
        logger.warning(f"Slack alert error: {e}")


def _send_email(message: str):
    """
    Basic SMTP email. Needs SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS in env.
    Gmail works fine — create an app password and set SMTP_USER/PASS.
    """
    import os
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", 587))
    smtp_user = os.getenv("SMTP_USER", "")
    smtp_pass = os.getenv("SMTP_PASS", "")

    if not smtp_user or not smtp_pass:
        logger.warning("Email alert configured but SMTP_USER/SMTP_PASS not set — skipping")
        return

    try:
        msg = MIMEText(message)
        msg["Subject"] = "🚨 MLForge: Data Drift Detected — Retraining Recommended"
        msg["From"] = smtp_user
        msg["To"] = ALERT_EMAIL

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        logger.info(f"Email alert sent to {ALERT_EMAIL}")
    except Exception as e:
        logger.warning(f"Email alert failed: {e}")
