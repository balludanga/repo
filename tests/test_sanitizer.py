import re
import sys
import os
# Ensure project root is on sys.path so `backend` package can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.app import main

SAMPLES = [
    # filename + inline banner with tabs
    "Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Holism_in_Anthropology_2.pdf\nVAJIRAM\t&\tRAVI\t\t|\tDO\tNOT\tCOPY,\tSHARE\tOR\tREPRODUCE\t|\tPage\t2\tExamples of Holistic Perspective: 1. The Yanomami Tribe...",
    # inline banner and content on same line
    "VAJIRAM & RAVI | DO NOT COPY, SHARE OR REPRODUCE | Page 2 Examples of Holistic Perspective: The Yanomami...",
    # email at start
    "kartic.anthro@gmail.com | Page 2 understand how cultural practices...",
    # simple Source: path only then content on next lines
    "Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Repeated Themes in Anthropology.pdf\nBased on contemporary anthropology curricula and theoretical frameworks, several core themes...",
    # another banner with many separators
    "VAJIRAM & RAVI | DO NOT COPY, SHARE OR REPRODUCE | Page 2 human behaviour and cultural evolution.",
    # Additional real-world failing samples extracted from debug outputs and index
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Anthropology Crash Course - Handout 01.pdf Anthropology Crash Course 2025Handout - 011.1 Meaning, scope, and development of AnthropologyAnthropology is the study of origin and development of human societies and cultures.Anthropologists study the characteristics of past and present human communities, investigating anddescribing the live',
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Anthropology Crash Course - socio cultural.pdf Anthropology Crash Course 2025Handout - 011.1 Meaning, scope, and development of AnthropologyAnthropology is the study of origin and development of human societies and cultures.Anthropologists study the characteristics of past and present human communities, investigating anddescribing the ',
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Holism_in_Anthropology.pdf VAJIRAM\t&\tRAVI\t\t|\tDO\tNOT\tCOPY,\tSHARE\tOR\tREPRODUCE\t|\tkartic.anthro@gmail.com\t|\tPage\t2\tunderstand how cultural practices, economic conditions, and social structures influence the spread of the disease and the effectiveness of interventions. 4. Temporal and Spatial Breadth: Holism in anthropology also implies a ',
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Holism_in_Anthropology_2.pdf VAJIRAM\t&\tRAVI\t\t\t\t\t\t\t\t\t\t\t\t|\tDO\tNOT\tCOPY,\tSHARE\tOR\tREPRODUCE\t|\tPage\t2\tExamples of Holistic Perspective: 1. The Yanomami Tribe: The Yanomami, indigenous people living in the Amazon rainforest, have been extensively studied by anthropologists. A holistic approach here would involve understanding their soc',
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Morgan_and_Tylor_Contributions_to_American_and_British_Social_Anthropology.pdf VAJIRAM\t&\tRAVI\t\t\t\t\t\t\t\t\t\t\t\t|\tDO\tNOT\tCOPY,\tSHARE\tOR\tREPRODUCE\t|\tPage\t2\thuman behaviour and cultural evolution. This perspective encouraged American anthropologists to approach their work with a scientific mindset, using empirical data and systematic metho',
    'Source: /Users/balveerdanga/Desktop/projects/upsc-ai-prep/data/Repeated Themes in Anthropology.pdf Based on contemporary anthropology curricula and theoretical frameworks, several core themes repeatedly emerge across the discipline. These recurring themes reflect anthropology\'s ongoing engagement with fundamental questions about human society , culture, and experience. Kinship and Exchange  remain',
    'VAJIRAM\t&\tRAVI\t\t\t\t\t\t\t\t\t\t\t|\tDO\tNOT\tCOPY,\tSHARE\tOR\tREPRODUCE\t|\tPage\t11\tunusually severe cold stress.  Researchers have found that brown adipose tissue (BAT) is present in human infants and plays important roles in maintaining high core temperatures and in promoting non-shivering thermogenesis.  Normal fat as a percentage of the body weight is at its lowest at birth.  Between birth and age one,',
    'VAJIRAM & RAVI | DO NOT COPY, SHARE OR REPRODUCE | Page 2 Examples of Holistic Perspective: 1.',
    'VAJIRAM & RAVI | DO NOT COPY, SHARE OR REPRODUCE | Page 2 human behaviour and cultural evolution.',
    'VAJIRAM & RAVI |DO NOT COPY, SHARE OR REPRODUCE|© Kartic Godavarthy | kartic.anthro@gmail.com Page 13 Conclusion While protein is an essential part of the diet, its overconsumption, particularly in the context of a high-calorie diet, can lead to health problems. Understanding the balance and moderation necessary in protein intake is crucial. Public health strategies should focus on educating people',
    'com | Page 2 understand how cultural practices, economic conditions, and social structures influence the spread of the disease and the effectiveness of interventions.',
    'www.insightsonindia.com                                                           1                        ',
    "|DO NOT COPY, SHARE OR REPRODUCE|© Kartic Godavarthy|kartic.anthro@gmail.com Page 23  different cultures consider most important or significant.  As cultures change or borrow new concepts from other cultures, the changes tend to be reflected in new words and phrases.  Thus, the linguistic anthropologist can contribute to cultural anthropology's understanding of the nature and direction of the proc",
]

FORBIDDEN_PREFIXES = [
    r'^source\b',
    r'^vajiram\b',
    r'^do not\b',
    r'^kartic',
    r'^\S+@',
    r'^http',
]

failed = []

for i, s in enumerate(SAMPLES, 1):
    cleaned = main._drop_leading_artifacts(s)
    cleaned = main._normalize_whitespace(cleaned)
    head = cleaned.strip()[:120].lower()

    # Print before/after for visibility
    print(f"--- Sample {i} ---")
    print("ORIG:", s[:200].replace('\n','\\n'))
    print("CLEAN:", cleaned[:200].replace('\n','\\n'))

    # Check forbidden prefixes
    bad = False
    for pat in FORBIDDEN_PREFIXES:
        if re.match(pat, head, flags=re.I):
            bad = True
            break

    if bad:
        failed.append((i, s, cleaned))

if failed:
    print('\nFAILED SAMPLES:')
    for t in failed:
        i, orig, clean = t
        print(f"Sample {i} still fails. Cleaned head: {clean[:120]!r}")
    sys.exit(2)

print('\nAll sanitizer samples passed the acceptance checks.')
sys.exit(0)
