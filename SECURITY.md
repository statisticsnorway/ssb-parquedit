# Security Policy

SSB takes the security of our software products and services seriously, which
includes all source code repositories managed through our GitHub organization.

We believe that responsible disclosure of security vulnerabilities helps us ensure
the security and privacy of all our users.

## Reporting a Vulnerability

If you believe you have found a security vulnerability in any of SSB's GitHub
repositories, please report it to us using the
[Github Private vulnerability reporting tool](https://github.com/statisticsnorway/ssb-parquedit/security/advisories).

## Dependabot notifications in Slack

The `Dependabot notifications` workflow checks daily at 06:17 UTC for newly created, open
Dependabot alerts with high or critical severity and emails a summary to Slack.
GitHub Actions does not support a native `dependabot_alert` trigger.
This is a proposal for sprint planning; SMTP setup and adoption are still pending.
Daily polling can delay notification by about 24 hours, leaving little margin
for a one-work-day remediation target. Review the schedule against that target
before enabling the workflow.
The first successful run establishes a baseline without emailing existing alerts.
Subsequent runs only include alerts created after the previous successful run's
creation time, up to the current run's creation time. Reopened alerts and severity
changes to older alerts are not treated as new alerts.

Before enabling notifications, configure these Actions secrets in repository
settings. Do not commit credentials or the Slack channel's email address.

| Secret | Value |
| --- | --- |
| `DEPENDABOT_ALERTS_TOKEN` | Fine-grained token scoped to this repository with **Dependabot alerts: read** permission, including organization approval if required. The workflow's `GITHUB_TOKEN` cannot read Dependabot alerts. |
| `DEPENDABOT_SLACK_EMAIL` | The Slack email-to-channel address. |
| `SMTP_HOST` | Hostname of an SMTP submission service reachable from GitHub-hosted runners. |
| `SMTP_USERNAME` | SMTP login username. |
| `SMTP_PASSWORD` | SMTP password or app password. |
| `SMTP_FROM` | Sender email address authorized by the SMTP service. |

The sender must support password authentication over mandatory STARTTLS.
The default SMTP port is 587; set the Actions variable `SMTP_PORT` to override it.
Implicit TLS on port 465 is not supported. The Slack email address is a recipient,
not an SMTP service; sending email still requires a separate SMTP account.
The Slack channel must allow email from the configured sender.

After merging to the default branch and configuring the secrets, use
**Actions > Dependabot notifications > Run workflow** on the default branch to establish
the baseline. No historical alerts are emailed. Later runs send nothing when
there are no matching new alerts. API and mail delivery errors fail the run so
the next run retries from the last successful checkpoint. If email is accepted
just before a run fails, a retry can deliver a duplicate; SMTP cannot guarantee
exactly-once delivery.

Successful workflow-run history is the checkpoint: do not delete it. If no
successful history remains, the next run establishes a fresh baseline rather
than sending a historical backlog. Monitor failed runs and token expiry.
GitHub may delay scheduled runs, and public repositories have scheduled workflows
disabled after 60 days without repository activity.

The notification script uses only Python's standard library and the runner's
GitHub CLI. Run its focused tests with:

```console
python3 -m unittest discover -s .github/scripts -p 'test_*.py'
```
