# Compare Model Temperature Responses

## Description
Compares how two watsonx.ai models — IBM Granite and Meta Llama — respond
to the same prompts under two different temperature settings: a
**creative** high-temperature setting (0.8) and a **precise**
low-temperature setting (0.1). Three prompts (a poem, a technical
question, and a listicle) are sent to both models at both temperatures so
you can directly compare how temperature affects creativity, wording, and
consistency.

## Requirements
- Python 3.10+
- Access to IBM watsonx.ai
- `ibm-watsonx-ai`, `ibm-watson-machine-learning` (see `requirements.txt`
  in the repo root)

```bash
pip install ibm-watsonx-ai==1.0.8 ibm-watson-machine-learning==1.0.367
```

## Configuration
Works out of the box inside the IBM Skills Network JupyterLab environment.
To run locally, edit the `CREDENTIALS` and `PROJECT_ID` values near the
top of the script:

```python
CREDENTIALS = {
    "url": "https://us-south.ml.cloud.ibm.com",
    "apikey": "YOUR_WATSONX_API_KEY_HERE",
}
PROJECT_ID = "YOUR_WATSONX_PROJECT_ID_HERE"
```

## How to use

```bash
python compare_model_temperature_responses.py
```

The script prints each prompt followed by four responses: Granite
creative, Llama creative, Granite precise, Llama precise.

## Notes
- No internet resources beyond the watsonx.ai API are required.
- Increase/decrease `max_new_tokens` in `get_llm()` if you want
  longer/shorter responses.
