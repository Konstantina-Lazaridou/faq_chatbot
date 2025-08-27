# FAQ chatbot

An interactive Streamlit app featuring a structured FAQ chatbot powered by Haystack. The user can ask questions in natural language and if the answer is known to the app, it will return the answer together with supporting evidence. The RAG pipeline uses semantic search for document retrieval and Gemini for generating the final answer.

# Prerequisites

## Google API Key
To run the app, you need to provide a valid Google API Key in a `.env` file in this repository. Currently, accessing the gemini flash model is provided via a free billing plan. 
- In order to get a free key, visit the Google ai studio page: https://aistudio.google.com/. 
- Log in with your personal Google account. 
- In the pop-up window, next to "Build with Gemini API", there is a "Get API Key" button. Please click that button and in the next step accept to the terms.
- In the next page, click "Create API Key" on the top right corner. 
- Then select "Create API key in new project". 
- The API key will be generated. Click "Copy" to copy the key.
- If you close the pop-up window, you will see the new key with today's date in the table of all your available keys.
- Paste the key locally in an `.env` file and assign it to the `GOOGLE_API_KEY` environment variable.

If you prefer the OpenAI generator, here is the documentation on how to set it up: https://docs.haystack.deepset.ai/docs/openaichatgenerator#in-a-pipeline and an example usage for RAG pipelines: https://haystack.deepset.ai/tutorials/27_first_rag_pipeline.

## Environment variables

The only necessary variable is `GOOGLE_API_KEY`, the rest have default values provided in the code.
The `.env_` contains an example of the parameters used to run the code. 
```
GOOGLE_API_KEY="api key used for the answer generation"
EMBEDDING_MODEL="defaults to sentence transformers"
PROMPT_TEMPLATE_FILE="defaults to provided file with generic QA RAG prompt"
TOP_K_DOCS="defaults to 5 for this application"
INPUT_QUESTION="used to optionally run a toy example and show verbose results in the command line"
APP_TITLE="defaults to generic title"
APP_HEADER="defaults to generic header"
```

## Input data

The app expects a `faq.json` as input in the repository directory, with a list of QA pairs like:

```
[
 {
 "questions": [
 "",
 "",
 ],
 "answer": ""
 },
 {
 "questions": [
 "",
 "",
 "",
 ],
  "answer": ""
 },
]
```

# How to run

- Clone the repository and [install anaconda/miniconda](/docs/getting-started/miniconda/install#macos-linux-installation)
- cd in the repository and run `conda env create -f rag_env.yml`
- Run `conda activate rag_env` to activate the conda environment
- Run `streamlit run faq_rag_pipeline.py` to launch the app

The app will appear in your browser in `http://localhost:8501/`. The document database is stored in the disk and loaded if it already exists. In order to reindex, the `.db` file needs to be deleted.
