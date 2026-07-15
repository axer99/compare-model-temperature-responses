"""
compare_model_temperature_responses.py
=======================================

Compares how the Granite and Llama models (via IBM watsonx.ai + LangChain)
respond to the same prompts under two different temperature settings:
a "creative" high-temperature setting and a "precise" low-temperature
setting. Useful for observing how temperature affects creativity,
consistency, and appropriateness for different types of tasks.

Usage
-----
    python compare_model_temperature_responses.py

See README.md for setup / credential instructions.
"""

import os
import warnings

warnings.filterwarnings("ignore")
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM

# ---------------------------------------------------------------------------
# watsonx.ai configuration
# ---------------------------------------------------------------------------
# NOTE: This works out of the box inside the IBM Skills Network JupyterLab
# environment. To run locally, add your own "apikey" below and a real
# PROJECT_ID from your watsonx.ai account.
CREDENTIALS = {
    "url": "https://us-south.ml.cloud.ibm.com",
    # "apikey": "YOUR_API_KEY_HERE",
}
PROJECT_ID = "skills-network"

GRANITE_MODEL_ID = "ibm/granite-4-h-small"
LLAMA_MODEL_ID = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"


def get_llm(model_id, temperature, max_new_tokens=256):
    """Build a LangChain-compatible watsonx.ai chat model at a given temperature."""
    parameters = {
        GenParams.MAX_NEW_TOKENS: max_new_tokens,
        GenParams.TEMPERATURE: temperature,
    }
    model = ModelInference(
        model_id=model_id,
        params=parameters,
        credentials=CREDENTIALS,
        project_id=PROJECT_ID,
    )
    return WatsonxLLM(model=model)


def main():
    granite_llm_creative = get_llm(GRANITE_MODEL_ID, temperature=0.8)
    granite_llm_precise = get_llm(GRANITE_MODEL_ID, temperature=0.1)
    llama_llm_creative = get_llm(LLAMA_MODEL_ID, temperature=0.8)
    llama_llm_precise = get_llm(LLAMA_MODEL_ID, temperature=0.1)

    prompts = [
        "Write a short poem about artificial intelligence",
        "What are the key components of a neural network?",
        "List 5 tips for effective time management",
    ]

    for prompt in prompts:
        print(f"\n\nPrompt: {prompt}")
        print("\nGranite Creative response (Temperature = 0.8):")
        print(granite_llm_creative.invoke(prompt))
        print("\nLlama Creative response (Temperature = 0.8):")
        print(llama_llm_creative.invoke(prompt))
        print("\nGranite Precise response (Temperature = 0.1):")
        print(granite_llm_precise.invoke(prompt))
        print("\nLlama Precise response (Temperature = 0.1):")
        print(llama_llm_precise.invoke(prompt))


if __name__ == "__main__":
    main()
