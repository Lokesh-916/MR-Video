#!/bin/bash
set -e

WORKER_HOST="worker1"
WORKER_USER="chandru_hadoop"
WORKER_DIR="/home/chandru_hadoop/mr_video"
MASTER_DIR="/home/lokesh2_hadoop/bds_project/mr_video"

echo "Syncing code and virtual environment to $WORKER_HOST..."
# Remove --exclude=venv/ so the master's pre-compiled venv is exactly replicated on worker1
# which avoids any pip failures or missing headers on worker node.
rsync -avz --delete \
    --exclude=data/ --exclude=__pycache__/ --exclude=*.pyc \
    $MASTER_DIR/ $WORKER_USER@$WORKER_HOST:$WORKER_DIR/

echo "Worker setup complete."
