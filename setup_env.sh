#!/bin/bash
VENV_DIR=".venv312"

uv venv $VENV_DIR --python=python3.12

source $VENV_DIR/bin/activate

cat << EOF > requirements.txt
PyYAML==6.0.2
torch==2.7.1
torch-geometric==2.6.1
pandas==2.3.0i
matplotlib==3.10.5
scipy==1.16.0
sentence-transformers==5.0.0
EOF

uv pip install -r requirements.txt

uv pip install torch-scatter==2.1.2 --no-build-isolation

uv pip list | grep -E "PyYAML|torch|torch-geometric|torch-scatter|pandas|sentence-transformers"

