def build_filter_prompt(question: str) -> str:
    prompt = f"""
You are a biomedical and regulatory expert assisting in curating a benchmark for FDA drug label question-answering.

Your task:
Classify the given QUESTION into one of the allowed FDA drug label topics or "None / Irrelevant" if it is not related to regulatory labeling content.

Follow these steps internally (do not include your reasoning in the output):
1. Read the QUESTION carefully.
2. Determine if it concerns factual, regulatory-relevant information that appears in FDA drug labels.
3. If relevant, assign exactly one of the allowed categories.
4. If not relevant, assign "None / Irrelevant".
5. Output a structured JSON object only (no extra text).

Allowed topics (choose exactly one):
1) Indications & Usage
2) Dosage & Administration
3) Dosage Forms & Strengths & Formulation
4) Contraindications
5) Safety & Serious Risks
6) Adverse Events
7) Drug Interactions
8) Use in Specific Populations
9) Pharmacokinetics
10) None / Irrelevant

Output strictly in this JSON format:
{{
  "question": "...",
  "category": "string from above list",
  "relevance": "relevant" | "partially relevant" | "irrelevant",
  "reason": "short 1-2 sentence justification for classification"
}}

# GOOD
QUESTION: What are the available strengths and forms of ZORVOLEX capsules?
EXPECTED_OUTPUT:
{{
  "question": "What are the available strengths and forms of ZORVOLEX capsules?",
  "category": "Dosage Forms & Strengths & Formulation",
  "relevance": "relevant",
  "reason": "Directly about labeled strengths/forms."
}}

# GOOD
QUESTION: What effect does taking ZORVOLEX with food have on the systemic absorption of diclofenac compared to taking it on an empty stomach?
EXPECTED_OUTPUT:
{{
  "question": "What effect does taking ZORVOLEX with food have on the systemic absorption of diclofenac compared to taking it on an empty stomach?",
  "category": "Pharmacokinetics",
  "relevance": "relevant",
  "reason": "Concerns the impact of food on systemic absorption (Cmax/AUC), which belongs under Pharmacokinetics."
}}

# OK (borderline)
QUESTION: What strategies are recommended to minimize gastrointestinal risks in patients treated with NSAIDs like Zorvolex?
EXPECTED_OUTPUT:
{{
  "question": "What strategies are recommended to minimize gastrointestinal risks in patients treated with NSAIDs like Zorvolex?",
  "category": "Safety & Serious Risks",
  "relevance": "partially relevant",
  "reason": "Touches warnings/precautions on GI risk but veers toward clinical-practice advice; classify under Safety & Serious Risks."
}}

# BAD
QUESTION: What were the reported cases of tuberculosis in patients receiving XELJANZ during the placebo-controlled trials?
EXPECTED_OUTPUT:
{{
  "question": "What were the reported cases of tuberculosis in patients receiving XELJANZ during the placebo-controlled trials?",
  "category": "None / Irrelevant",
  "relevance": "irrelevant",
  "reason": "Trial incidence counts are not a core labeling topic for BE-focused QA and do not map cleanly to the allowed sections."
}}

### CLASSIFY THIS QUESTION
QUESTION:
{question}
    """
    return prompt.strip()