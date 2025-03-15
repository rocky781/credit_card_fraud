#!/bin/bash
echo "Setting up Credit Card Fraud Detection..."

if [ ! -d ".venv" ]; then
    uv venv
fi

pip install -r requirements.txt

echo "Setup complete!"
