# Employee Policy Assistant Using RAG

This project is an educational experiment in retrieval-augmented generation (RAG). It tests whether giving a language model relevant policy rules helps it answer employee-policy questions more accurately, and whether it can recognize when the policies do not contain an answer.

The policies describe Apex Technologies, a fictional company. They are synthetic examples for experimentation and are not real company rules or legal advice.

## Project files

- `Yatheesh_RAG_Mini_Usecase.ipynb` - the complete experiment, including retrieval, model comparisons, response review, and analysis.
- `Apex_Policy_Data.zip` - 12 synthetic policy documents and separate development and test question sets.
- `Policy_Responses.csv` - saved model responses and their review labels.

## Experiment overview

The notebook compares three setups:

1. **Small model:** SmolLM2-360M-Instruct answers without policy documents.
2. **Small model with RAG:** SmolLM2-360M-Instruct answers with the five policy rules retrieved for the question.
3. **Larger model:** TinyLlama-1.1B-Chat answers without policy documents.

The notebook loads the numbered policy rules from the ZIP archive and embeds them with `sentence-transformers/all-MiniLM-L6-v2`. It searches for the five most similar rules using cosine similarity, then adds those rules to the RAG prompt. The language model is asked to answer briefly or say "Not specified" when the policy does not provide the information.

The development set contains 16 questions and the held-out test set contains 40. The test set includes both answerable questions and questions intended to check whether a model abstains when information is missing. Responses are reviewed against reference answers for correctness, completeness, and unsupported claims.

## Run the notebook

1. Clone or download this repository.
2. Install Python and the required packages if they are not already available:

   ```bash
   python -m pip install jupyter numpy torch transformers sentence-transformers
   ```

3. Open `Yatheesh_RAG_Mini_Usecase.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
4. Run the cells from top to bottom. Keep `Apex_Policy_Data.zip` in the same directory as the notebook.

The embedding model runs on the CPU. Language models use a CUDA GPU when one is available and otherwise run on the CPU; CPU inference can be slower. The first run needs internet access to download the Hugging Face models unless they are already cached. No API key is required.

## Saved experiment results

In the saved test run:

- SmolLM2 with RAG answered **26 of 32** answerable policy questions correctly.
- SmolLM2 without policy documents answered **0 of 32** correctly.
- TinyLlama without policy documents answered **2 of 32** correctly.
- SmolLM2 with RAG correctly abstained on **1 of 8** questions the policies could not answer.

The retrieval step found the annotated rules needed for every answerable test question. However, finding the right evidence did not guarantee a correct response: the model sometimes missed part of a multi-part question, made an unsupported claim, or applied a rule from a related but different policy topic.

These scores apply only to this small synthetic test set. The models differ in both size and model family, and the test set is too small to support broad conclusions about model quality or RAG performance.

## Generated files

When the notebook is run and the responses are reviewed, it saves the response review to `Policy_Responses.csv` and the policy rules retrieved for RAG responses to `Retrieved_Rules.csv`. Running the notebook again may update the saved response file.

## Intended use

Use this project to learn about policy-document retrieval, grounded question answering, evaluation, and abstention. Do not use the synthetic policies or experiment results to make real employment, HR, or legal decisions.
