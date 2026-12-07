"""Write alert CSV, JSON summary and a simple HTML report."""
import json
from pathlib import Path

import pandas as pd

import config


def write_reports(df: pd.DataFrame, metrics: dict, out_dir: str = "output") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    alerts = df[df["alert"]].sort_values("risk_score", ascending=False)
    cols = ["txn_id", "customer_id", "timestamp", "amount", "channel", "country",
            "triggered_rules", "ml_score", "risk_score", "severity"]
    alerts[cols].to_csv(out / "alerts.csv", index=False)
    df.to_csv(out / "scored_transactions.csv", index=False)

    rule_counts = {n: int(df[f"rule_{n}"].sum()) for n in config.RULE_WEIGHTS}
    summary = {
        "total_transactions": int(len(df)),
        "total_alerts": int(len(alerts)),
        "alerts_by_severity": alerts["severity"].value_counts().to_dict(),
        "rule_trigger_counts": rule_counts,
        "top_customers_by_alerts": alerts["customer_id"].value_counts().head(5).to_dict(),
        "evaluation": metrics,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    top = alerts.head(25)[cols].copy()
    top["timestamp"] = top["timestamp"].astype(str)
    sev_rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>"
                       for k, v in summary["alerts_by_severity"].items())
    rule_rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rule_counts.items())
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Transaction Monitoring Report</title>
<style>body{{font-family:Arial,sans-serif;margin:2rem;color:#222}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:4px 10px;font-size:13px}}
th{{background:#f0f0f0}}</style></head><body>
<h1>Intelligent Financial Transaction Monitoring</h1>
<p>{summary['total_transactions']} transactions analysed &middot; {summary['total_alerts']} alerts raised.</p>
<h2>Alerts by severity</h2><table>{sev_rows}</table>
<h2>Rule triggers</h2><table>{rule_rows}</table>
<h2>Model evaluation (vs. labelled data)</h2><pre>{json.dumps(metrics, indent=2)}</pre>
<h2>Top 25 alerts</h2>{top.to_html(index=False, border=0)}
</body></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")
