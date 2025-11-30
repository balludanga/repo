"""
Simple scheduler that runs the RSS ingestion periodically using APScheduler.

By default this schedules `fetch_and_process` every 24 hours. For testing you
can change the `hours` parameter or run the script directly.
"""
from apscheduler.schedulers.blocking import BlockingScheduler
from ingest import rss_ingest
import logging

logging.basicConfig()
log = logging.getLogger('rss-scheduler')
log.setLevel(logging.INFO)

sched = BlockingScheduler()

# Run once at startup
@sched.scheduled_job('date')
def startup_run():
    log.info('Running initial ingestion')
    try:
        rss_ingest.fetch_and_process()
    except Exception as e:
        log.exception('Initial ingestion failed')

# Then schedule daily (every 24 hours). Adjust hours for testing.
@sched.scheduled_job('interval', hours=24)
def periodic_run():
    log.info('Running scheduled ingestion')
    try:
        rss_ingest.fetch_and_process()
    except Exception:
        log.exception('Scheduled ingestion failed')

if __name__ == '__main__':
    log.info('Starting RSS scheduler (runs every 24 hours)')
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info('Scheduler stopped')
