"""Email newly created high/critical Dependabot alerts using successful-run checkpoints."""
### SMTP server to be determined, if we choose to continue with this path ###

import json
import os
import smtplib
import ssl
import subprocess
from datetime import datetime
from email.message import EmailMessage
from typing import Any
from urllib.parse import urlencode


def _github_api(
    endpoint: str, token: str, *, paginate: bool = False
) -> Any:
    command = ["gh", "api", endpoint]
    if paginate:
        command.extend(["--paginate", "--slurp"])
    result = json.loads(
        subprocess.check_output(
            command,
            env={**os.environ, "GH_TOKEN": token},
            text=True,
            timeout=120,
        )
    )
    if paginate:
        return [item for page in result for item in page]
    return result


def _new_alerts(
    alerts: list[dict[str, Any]], start: str, end: str
) -> list[dict[str, Any]]:
    return [
        alert
        for alert in alerts
        if alert["state"] == "open"
        and alert["security_vulnerability"]["severity"] in {"high", "critical"}
        and datetime.fromisoformat(start)
        < datetime.fromisoformat(alert["created_at"])
        <= datetime.fromisoformat(end)
    ]


def _send_email(repository: str, alerts: list[dict[str, Any]]) -> None:
    message = EmailMessage()
    message["Subject"] = (
        f"[Dependabot] {repository}: {len(alerts)} new high/critical alert(s)"
    )
    message["From"] = os.environ["SMTP_FROM"]
    message["To"] = os.environ["SLACK_EMAIL"]
    lines = [f"New high/critical Dependabot alerts in {repository}:", ""]
    for alert in alerts:
        lines.extend(
            [
                (
                    f'{alert["security_vulnerability"]["severity"].upper()}: '
                    f'{alert["security_advisory"]["summary"]}'
                ),
                f'Package: {alert["dependency"]["package"]["name"]}',
                alert["html_url"],
                "",
            ]
        )
    message.set_content("\n".join(lines))
    with smtplib.SMTP(
        os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=30
    ) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        smtp.login(os.environ["SMTP_USERNAME"], os.environ["SMTP_PASSWORD"])
        smtp.send_message(message)


def main() -> None:
    """Notify Slack, leaving checkpoint advancement to workflow success."""
    required = (
        "GITHUB_TOKEN",
        "GITHUB_REPOSITORY",
        "GITHUB_RUN_ID",
        "DEPENDABOT_ALERTS_TOKEN",
        "SMTP_HOST",
        "SMTP_USERNAME",
        "SMTP_PASSWORD",
        "SMTP_FROM",
        "SLACK_EMAIL",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required configuration: {', '.join(missing)}")
    repository = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]
    run = _github_api(
        f'repos/{repository}/actions/runs/{os.environ["GITHUB_RUN_ID"]}', token
    )
    query = urlencode(
        {"status": "success", "branch": run["head_branch"], "per_page": 1}
    )
    previous_runs = _github_api(
        f'repos/{repository}/actions/workflows/{run["workflow_id"]}/runs?{query}',
        token,
    )["workflow_runs"]
    alerts = _github_api(
        f"repos/{repository}/dependabot/alerts"
        "?state=open&severity=high,critical&per_page=100",
        os.environ["DEPENDABOT_ALERTS_TOKEN"],
        paginate=True,
    )
    if not previous_runs:
        print("Baseline established. Existing alerts were not sent.")
        return
    alerts = _new_alerts(
        alerts, previous_runs[0]["created_at"], run["created_at"]
    )
    if alerts:
        _send_email(repository, alerts)
        print(f"Sent {len(alerts)} new high/critical alert(s).")
    else:
        print("No new high/critical alerts.")


if __name__ == "__main__":
    main()