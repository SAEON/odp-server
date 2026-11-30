import os
from dataclasses import dataclass


@dataclass(frozen=True)
class QueuerSettings:
    interval_seconds: int = 300
    concurrency: int = 3
    batch_size: int = 20
    max_retries: int = 5
    retention_days: int = 7
    stale_syncing_minutes: int = 120

    @classmethod
    def from_env(cls) -> 'QueuerSettings':
        def get(name, default):
            return int(os.environ.get(f'QUEUER_{name.upper()}', default))

        return cls(
            interval_seconds=get('interval_seconds', cls.interval_seconds),
            concurrency=get('concurrency', cls.concurrency),
            batch_size=get('batch_size', cls.batch_size),
            max_retries=get('max_retries', cls.max_retries),
            retention_days=get('retention_days', cls.retention_days),
            stale_syncing_minutes=get('stale_syncing_minutes', cls.stale_syncing_minutes),
        )
