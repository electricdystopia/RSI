"""Distillation trace source: BBH practice families with no counterpart in the BBEH evaluation families.

Teacher traces come from here (``rsi.distill.export --problem experiments/distill/bbh_traces.py:make``); the student
is evaluated on sealed BBEH holdout/OOD (``experiments/bbeh/families.json``). BBEH tasks are built from BBH ones, so
BBH families whose BBEH analogue is evaluated are excluded (BBEH-eval family -> excluded BBH family):
causal_understanding -> causal_judgement, web_of_lies -> web_of_lies, shuffled_objects -> tracking_shuffled_objects_*,
object_properties -> reasoning_about_colored_objects, boolean_expressions -> boolean_expressions,
geometric_shapes -> geometric_shapes, temporal_sequence -> temporal_sequences, sportqa -> sports_understanding,
sarc_triples -> snarks.
"""

from __future__ import annotations

from rsi.domains.bbh import BBHDomain, make_suite

TRAIN_FAMILIES = [
    "date_understanding",
    "disambiguation_qa",
    "formal_fallacies",
    "logical_deduction_three_objects",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "movie_recommendation",
    "navigate",
    "penguins_in_a_table",
    "ruin_names",
    "salient_translation_error_detection",
    "word_sorting",
]
EXCLUDED_ANALOGUES = [
    "boolean_expressions",
    "causal_judgement",
    "geometric_shapes",
    "reasoning_about_colored_objects",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_three_objects",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "web_of_lies",
]
# families the suite requires as its (never exported) OOD split
UNUSED_OOD = ["object_counting", "hyperbaton"]

PER_FAMILY = {"evolve": 30, "holdout": 4, "ood": 2}


def make():
    suite = make_suite(TRAIN_FAMILIES, UNUSED_OOD, per_family=PER_FAMILY)
    return BBHDomain(suite)
