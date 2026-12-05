"""Command line interface: ``risk-platform <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from risk_assessment import pipeline
from risk_assessment.config import load_settings
from risk_assessment.data.synthetic import generate
from risk_assessment.models.registry import ModelRegistry, RegistryError
from risk_assessment.storage import append_jsonl


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "ts": self.formatTime(record),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="risk-platform", description=__doc__)
    parser.add_argument("--config", help="TOML profile (default: configs/demo.toml)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run one monitoring and retraining cycle")
    commands.add_parser("status", help="show production model and versions")
    commands.add_parser("traffic", help="check drift in features received by the API")
    commands.add_parser("demo", help="replay the SYNTHETIC demonstration")
    rollback = commands.add_parser("rollback", help="restore the previous production model")
    rollback.add_argument("--reason", required=True)
    serve = commands.add_parser("serve", help="run the development API server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    batch = commands.add_parser("generate", help="write a SYNTHETIC batch into the input folder")
    batch.add_argument("name")
    batch.add_argument("--rows", type=int, default=3000)
    batch.add_argument("--seed", type=int, default=0)
    batch.add_argument("--activity-scale", type=float, default=1.0)
    batch.add_argument("--concept", choices=["baseline", "shifted"], default="baseline")
    batch.add_argument("--unlabeled", action="store_true")
    args = parser.parse_args(argv)

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    settings = load_settings(args.config)
    registry = ModelRegistry(settings.workspace)

    try:
        if args.command == "run":
            report = pipeline.run(settings)
            candidate = report.get("candidate") or {}
            result = {
                "outcome": report["outcome"],
                "reasons": report.get("retrain_reasons"),
                "candidate": candidate.get("version"),
                "decision": (candidate.get("decision") or {}).get("reason"),
                "production": registry.production_version(),
            }
        elif args.command == "status":
            result = {
                "production": registry.production_version(),
                "versions": [
                    {k: v.get(k) for k in ("version", "algorithm", "status")}
                    for v in registry.versions()
                ],
                "history": registry.state()["history"],
            }
        elif args.command == "traffic":
            result = pipeline.check_traffic(settings)
        elif args.command == "demo":
            from risk_assessment.demo import run_demo

            result = run_demo(settings)
        elif args.command == "rollback":
            version = registry.rollback(args.reason)
            append_jsonl(
                pipeline.events_path(settings), {"event": "rollback", "production": version}
            )
            result = {"production": version}
        elif args.command == "generate":
            target = settings.input_dirs[0] / f"{args.name}.csv"
            if target.exists():
                raise ValueError(f"{target} already exists")
            target.parent.mkdir(parents=True, exist_ok=True)
            generate(
                args.rows,
                args.seed,
                batch=args.name,
                activity_scale=args.activity_scale,
                concept=args.concept,
                labeled=not args.unlabeled,
            ).to_csv(target, index=False)
            result = {"written": str(target), "label": "SYNTHETIC"}
        else:
            from risk_assessment.api import create_app

            create_app(settings).run(host=args.host, port=args.port, debug=False)
            return 0
    except (RegistryError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logging.getLogger("risk_assessment").error("%s", exc)
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
