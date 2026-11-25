"""Run the upload queuer: `python -m odp.queuer [--once]`."""
import argparse
import logging
import signal
import threading

from odp.queuer.settings import QueuerSettings
from odp.queuer.worker import run_cycle

logger = logging.getLogger('odp.queuer')


def main():
    parser = argparse.ArgumentParser(description='Transfer staged dataset uploads to their remote repositories.')
    parser.add_argument('--once', action='store_true', help='run a single sync pass and exit')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    settings = QueuerSettings.from_env()

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    logger.info(f'Queuer started: {settings}')
    while not stop.is_set():
        try:
            run_cycle(settings)
        except Exception:
            logger.exception('Sync cycle failed')
        if args.once:
            break
        stop.wait(settings.interval_seconds)
    logger.info('Queuer stopped')


if __name__ == '__main__':
    main()
