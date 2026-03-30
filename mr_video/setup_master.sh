#!/bin/bash
set -e

echo "Setting up virtual environment on MASTER..."
cd /home/lokesh2_hadoop/bds_project/mr_video

if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Created venv."
fi

echo "Installing requirements..."
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

echo "Master setup complete. To run baseline, use:"
echo "source ./venv/bin/activate"
echo "python3 run_baseline.py"
