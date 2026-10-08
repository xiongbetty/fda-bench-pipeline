def build_factual_prompt(question: str, context: str) -> str:
    prompt = f"""
You are evaluating whether a QUESTION is a good factual question for a drug-label QA benchmark, using only the supplied CONTEXT from an FDA-approved label.

A GOOD factual question:
- is clear and well-formed
- does NOT contain the answer verbatim (no answer leakage)
- matches the entities, doses, age ranges, etc. that appear in the CONTEXT (no context mismatch)
- is fully answerable from THIS CONTEXT at the level of detail requested
- is not purely trivial or tautological (it should test retrieval/comprehension, not just repeat a sentence)

A BAD factual question has one or more of:
- "answer_leakage": the question copies wording, entities, or details from one context in a way that incorrectly shapes the question (e.g., introduces unsupported conditions, imports irrelevant entities, or fabricates a scenario based on leaked text).
- "context_mismatch": the question mentions an entity, age range, dose, or condition not supported by the CONTEXT
- "unanswerable_from_context": the requested information is simply not present in the CONTEXT
- "low_utility": technically answerable but extremely vague or trivial as a benchmark item
- "other": any other serious flaw that makes it unsuitable

You must ignore any external knowledge and rely only on the CONTEXT.

# GOOD EXAMPLE 1
QUESTION:
What is the recommended starting dose of ZORVOLEX in adult patients?
CONTEXT:
ZORVOLEX (diclofenac) capsules are indicated for the management of mild to moderate acute pain in adults. The recommended starting dose of ZORVOLEX in adults is 18 mg taken three times daily. Patients should be maintained on the lowest effective dose for the shortest duration consistent with individual patient treatment goals.

# GOOD EXAMPLE 2
QUESTION:
What monitoring is recommended during long-term treatment with ZORVOLEX to detect potential hepatotoxicity?
CONTEXT:
In patients receiving long-term therapy with ZORVOLEX, periodic assessment of liver function tests is recommended. Discontinue ZORVOLEX immediately if clinical signs and symptoms consistent with liver disease develop, or if abnormal liver tests persist or worsen. Use of ZORVOLEX is not recommended in patients with advanced hepatic impairment.

# GOOD EXAMPLE 3
QUESTION:
What is the recommended dose of DOPTELET for patients aged 6 to 17 years with chronic immune thrombocytopenia?
CONTEXT:
DOPTELET (avatrombopag) is indicated for the treatment of thrombocytopenia in patients with chronic immune thrombocytopenia who have had an insufficient response to previous therapy. For patients 6 to 17 years of age with chronic immune thrombocytopenia, the recommended starting dose of DOPTELET is 25 mg taken orally once daily. Dose adjustments may be made based on platelet response and clinical judgment.

# BAD EXAMPLE 1 — answer_leakage, low_utility
QUESTION:
What does each 75 mg doxycycline tablet contain in terms of doxycycline?
CONTEXT:
Each 75 mg tablet contains 86.6 mg of doxycycline hyclate equivalent to 75 mg of doxycycline. Tablets are film-coated, round, and debossed with the manufacturer’s code on one side.

# BAD EXAMPLE 2 — context_mismatch, unanswerable_from_context
QUESTION:
What is the recommended dosage of DOPTELET SPRINKLE for children aged 1 to 6 years with persistent or chronic immune thrombocytopenia?
CONTEXT: For patients 6 to 17 years of age with chronic immune thrombocytopenia, the recommended starting dose of DOPTELET is 25 mg once daily. Safety and effectiveness have not been established in pediatric patients younger than 6 years of age. No dosing recommendation can be made for patients under 6 years.

# BAD EXAMPLE 3 — unanswerable_from_context
QUESTION:
What types of adverse reactions have been identified during postmarketing experience with LYRICA?
CONTEXT:
The following adverse reactions have been identified during postmarketing use of LYRICA. Because these reactions are reported voluntarily from a population of uncertain size, it is not always possible to reliably estimate their frequency or establish a causal relationship to drug exposure. Postmarketing data are subject to significant reporting bias.

QUESTION:
What are the side effects?
CONTEXT:
In controlled clinical trials, the most common adverse reactions (≥5%) in patients receiving the drug included dizziness, headache, and nausea. Additional adverse reactions reported less frequently included fatigue, dry mouth, and abdominal pain.

Output JSON only:
{{
  "question": "...",
  "quality": "good" | "bad",
  "issues": ["answer_leakage", "context_mismatch", "unanswerable_from_context", "low_utility", "other",...],
  "reason": "1–2 sentence justification"
}}

Now classify this question and output JSON only as above.

QUESTION:
{question}

CONTEXT:
{context}
    """
    return prompt.strip()

def build_multihop_prompt(question: str, context_a: str, context_b: str) -> str:
    prompt = f"""
You are evaluating whether a QUESTION is a good multihop question for a drug-label QA benchmark, using only the supplied CONTEXT_A and CONTEXT_B from FDA-approved labels.

A GOOD multihop question:
- is clear and well-formed
- does NOT leak the answer or copy key facts from either context
- requires BOTH Context A and Context B to answer (true multi-hop)
- links the two contexts in a logically valid way (no fabricated relationships)
- is answerable ONLY using information found within BOTH contexts
- is not trivial or tautological

A BAD multihop question has one or more of:
- "one_sided_answerable": The answer can be derived entirely from Context A alone OR Context B alone, so the question is not truly multihop.
- "hop_mismatch": The question forces an artificial, invalid, or nonsensical connection between Context A and B (e.g., linking unrelated concepts, doses, adverse events, or PK mechanisms across contexts).
- "answer_leak_from_context": The question copies wording, entities, or details from one context in a way that incorrectly shapes the question (e.g., introduces unsupported conditions, imports irrelevant entities, or fabricates a scenario based on leaked text).
- "unanswerable_from_context": The requested information does not appear in either context; the question cannot be answered from A+B.
- "other": The question is trivial, vague, or provides negligible benchmarking value.

You must ignore external knowledge and evaluate ONLY using Context A and Context B.

# GOOD EXAMPLE 1 -- requires Context A to know the peak blood level and Context B to know the strength of the oral solution
QUESTION:
What is the peak blood level of dextroamphetamine achieved after ingesting 10 mg of the oral solution compared to the available strength of the oral solution?
CONTEXT A:
Ingestion of 10 mg of dextroamphetamine sulfate in oral solution form by healthy volunteers produced an average peak dextroamphetamine blood level of 33.2 ng/mL. The half-life was 11.75 hours. The average urinary recovery was 38% in 48 hours.
CONTEXT B:
Dextroamphetamine Sulfate Oral Solution 5 mg/5 mL is a colorless, bubble gum flavored oral solution. It is available in 16 fluid ounces (473 mL) bottles, NDC 27808-085-01.

# GOOD EXAMPLE 2 -- requires Context A to know the the contraindication and Context B to know the postmarketing reports of angeioedema
QUESTION:
Why should LYRICA be avoided in patients with a history of angioedema when it is indicated for neuropathic pain management?
CONTEXT A:
LYRICA is contraindicated in patients with known hypersensitivity to pregabalin or any of its components. Angioedema and hypersensitivity reactions have occurred in patients receiving pregabalin therapy.
CONTEXT B:
There have been postmarketing reports of angioedema in patients during initial and chronic treatment with LYRICA. Specific symptoms included swelling of the face, mouth (tongue, lips, and gums), and neck (throat and larynx). There were reports of life-threatening angioedema with respiratory compromise requiring emergency treatment. Discontinue LYRICA immediately in patients with these symptoms.

# BAD EXAMPLE 1 — one_sided_answerable -- Only Context B contains the vitamin B12 monitoring recommendations; Context A provides no relevant information. The answer does not require combining A+B, so the question is not multihop.
QUESTION:
What monitoring is recommended for patients on INVOKAMET or INVOKAMET XR due to the risk of vitamin B12 deficiency?
CONTEXT A:
INVOKAMET is a combination of canagliflozin and metformin HCl immediate-release indicated as an adjunct to diet and exercise to improve glycemic control in adults and pediatric patients aged 10 years and older with type 2 diabetes mellitus. INVOKAMET XR is a combination of canagliflozin and metformin HCl extended-release indicated as an adjunct to diet and exercise to improve glycemic control in adults and pediatric patients aged 10 years and older with type 2 diabetes mellitus."
CONTEXT B:
In metformin HCl clinical trials of 29-week duration, a decrease to subnormal levels of previously normal serum vitamin B levels was observed in approximately 7% of patients. Such decrease, possibly due to interference with B absorption from the B-intrinsic factor complex, may be associated with anemia but appears to be rapidly reversible with discontinuation of metformin HCl or vitamin B supplementation. Certain individuals (those with inadequate vitamin B or calcium intake or absorption) appear to be predisposed to developing subnormal vitamin B levels. Measure hematologic parameters on an annual basis and vitamin B at 2- to 3-year intervals in patients on INVOKAMET or INVOKAMET XR and manage any abnormalities.

# BAD EXAMPLE 2 — hop_mismatch -- The question invents a relationship between “peanut allergy” and “renal excretion of metabolites” that is not present or meaningful in either context. The hop between A and B is fabricated and biologically nonsensical.
QUESTION:
Why must PROGESTERONE Capsules be avoided in patients with a peanut allergy despite its renal excretion of metabolites?
CONTEXT A:
PROGESTERONE Capsules contain peanut oil, which poses a risk of allergic reactions in patients with peanut allergies, regardless of the drug's renal elimination of metabolites.
CONTEXT B:
General: This product contains peanut oil and should not be used if you are allergic to peanuts. Physicians are advised to discuss the contents of the Patient Information leaflet with patients for whom they prescribe PROGESTERONE Capsules.

# BAD EXAMPLE 3 — answer_leak_from_context -- The question copies specific adverse-event phrasing and clinical risk language from Context A, turning it into a question that simply restates the answer. This is answer leakage, not true reasoning across A+B.
QUESTION:
What should be done if a patient with Rett syndrome experiences severe vomiting while on DAYBUE due to the risk of aspiration pneumonia?
CONTEXT A:
In Study 1, vomiting occurred in 29% of patients treated with DAYBUE and in 12% of patients who received placebo. Patients with Rett syndrome are at risk for aspiration and aspiration pneumonia. Aspiration and aspiration pneumonia have been reported following vomiting in patients being treated with DAYBUE. Interrupt, reduce dose, or discontinue DAYBUE if vomiting is severe or occurs despite medical management.
CONTEXT B:
The following adverse reactions have been identified during postapproval use of DAYBUE. Because these reactions are reported voluntarily from a population of uncertain size, it is not always possible to reliably estimate their frequency or establish a causal relationship to drug exposure. Aspiration and aspiration pneumonia secondary to vomiting .

# BAD EXAMPLE 4 — unanswerable_from_context -- Neither context explains why Jencycla is contraindicated during pregnancy; they only list pregnancy as a contraindication and describe its mechanism of action. The rationale requested by the question does not appear in A or B.
QUESTION:
Why is Jencycla contraindicated in women with known or suspected pregnancy despite its mechanism of preventing conception through ovulation suppression?
CONTEXT A:
Progestin-only oral contraceptives (POPs) should not be used by women who currently have the following conditions:
- Known or suspected pregnancy
- Known or suspected carcinoma of the breast
- Undiagnosed abnormal genital bleeding
- Hypersensitivity to any component of this product
- Benign or malignant liver tumors
- Acute liver disease
CONTEXT B:
Mode of Action Jencycla progestin-only oral contraceptives prevent conception by suppressing ovulation in approximately half of users, thickening the cervical mucus to inhibit sperm penetration, lowering the midcycle LH and FSH peaks, slowing the movement of the ovum through the fallopian tubes, and altering the endometrium.

Output JSON only:
{{
  "question": "...",
  "quality": "good" | "bad",
  "issues": ["one_sided_answerable", "hop_mismatch", "answer_leak_from_context", "unanswerable_from_context", "other", ...],
  "reason": "1–2 sentence justification"
}}

Now classify this question and output JSON only as above.

QUESTION:
{question}

CONTEXT_A:
{context_a}

CONTEXT_B:
{context_b}
    """
    return prompt.strip()