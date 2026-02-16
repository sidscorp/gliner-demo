# GLiNER Demo

Interactive named entity recognition demo powered by [GLiNER](https://github.com/urchade/GLiNER) and [GLiNER2](https://github.com/lightonai/GLiNER2). Extract entities from any text using custom labels.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open http://localhost:8000.
