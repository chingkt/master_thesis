"""Build matching Mermaid, PlantUML and draw.io views from a source-audited map.

Offline export only. Optional local rendering is a separate script. Does not
modify matcher code, datasets, prompts or historical experiment artifacts.
"""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/diagrams/gepa'
COLORS = {
    'data': ('#eff6ff', '#2563eb'), 'process': ('#f0fdf4', '#15803d'),
    'model': ('#faf5ff', '#9333ea'), 'gate': ('#fff7ed', '#c2410c'),
    'reference': ('#fffbeb', '#a16207'), 'note': ('#f8fafc', '#64748b'),
    'upcoming': ('#fff1f2', '#be123c'),
}


def n(key, title, detail, kind='process', x=0, y=0, source=None):
    return {'id': key, 'title': title, 'detail': detail, 'kind': kind,
            'x': x * 350 + 40, 'y': y * 160 + 115, 'source': source}


def e(a, b, label='', dashed=False):
    return {'from': a, 'to': b, 'label': label, 'dashed': dashed}


# Explicit geometry keeps dataset lineage and experiment dependencies readable.
DRAWIO_LAYOUTS = {
    '04_gepa_optimization_loop': {
        'title_width': 4000,
        'nodes': {
            'datasets': (1800, 120, 520, 150), 'initial': (1800, 430, 520, 160),
            'state': (1800, 740, 520, 180), 'parent': (1800, 1080, 520, 170),
            'analyst': (800, 1450, 520, 180), 'reflector': (1800, 1450, 520, 180),
            'quality': (1800, 1810, 520, 170), 'child': (1800, 2140, 520, 170),
            'mini': (1800, 2470, 520, 170), 'replay': (1800, 2800, 520, 170),
            'replaygate': (1800, 3130, 520, 170), 'validation': (1800, 3460, 520, 170),
            'next': (2900, 2700, 620, 180), 'winner': (800, 740, 520, 180),
            'external': (800, 430, 520, 160),
        },
        'edges': {
            ('datasets', 'initial'): ((.5, 1), (.5, 0), []),
            ('initial', 'state'): ((.5, 1), (.5, 0), []),
            ('datasets', 'parent'): ((0, .5), (0, .5), [(300, 195), (300, 1165)]),
            ('state', 'parent'): ((.5, 1), (.5, 0), []),
            ('parent', 'next'): ((1, .5), (0, .15), [(2600, 1165), (2600, 2727)]),
            ('parent', 'analyst'): ((.25, 1), (.5, 0), [(1930, 1350), (1060, 1350)]),
            ('parent', 'reflector'): ((.75, 1), (.75, 0), []),
            ('analyst', 'reflector'): ((1, .5), (0, .5), []),
            ('reflector', 'quality'): ((.5, 1), (.5, 0), []),
            ('quality', 'next'): ((1, .25), (0, .35), [(2500, 1852.5), (2500, 2763)]),
            ('quality', 'child'): ((.5, 1), (.5, 0), []),
            ('child', 'mini'): ((.5, 1), (.5, 0), []),
            ('mini', 'next'): ((1, .5), (0, .65), [(2400, 2555), (2400, 2817)]),
            ('mini', 'replay'): ((.5, 1), (.5, 0), []),
            ('replay', 'replaygate'): ((.5, 1), (.5, 0), []),
            ('replaygate', 'next'): ((1, .5), (0, .85), [(2700, 3215), (2700, 2853)]),
            ('replaygate', 'validation'): ((.5, 1), (.5, 0), []),
            ('validation', 'state'): ((1, .5), (.75, 0), [(3800, 3545), (3800, 650), (2190, 650)]),
            ('next', 'state'): ((.5, 0), (1, .5), [(3210, 830)]),
            ('state', 'winner'): ((0, .5), (1, .5), []),
            ('winner', 'external'): ((.5, 0), (.5, 1), []),
        },
    },
    '05_analyst_reflector_interfaces': {
        'title_width': 4000,
        'nodes': {
            'row': (1600, 120, 600, 180), 'task': (1600, 500, 600, 180),
            'score': (1600, 880, 600, 180), 'observed': (1600, 1260, 600, 180),
            'analysis': (1600, 1700, 600, 200), 'read': (2600, 1920, 600, 180),
            'readserver': (2600, 1500, 600, 200), 'finish': (1600, 2300, 600, 220),
            'filter': (1600, 2700, 600, 180), 'feedback': (600, 2500, 600, 220),
            'writer': (1600, 3160, 600, 240), 'proposal': (1600, 3600, 600, 180),
            'quality': (1600, 3980, 600, 180), 'boundary': (2700, 120, 600, 180),
        },
        'edges': {
            ('row', 'task'): ((.5, 1), (.5, 0), []),
            ('row', 'score'): ((0, .5), (0, .25), [(1300, 210), (1300, 925)]),
            ('task', 'score'): ((.5, 1), (.5, 0), []),
            ('score', 'observed'): ((.5, 1), (.5, 0), []),
            ('score', 'feedback'): ((0, .75), (.5, 0), [(900, 1015)]),
            ('observed', 'analysis'): ((.5, 1), (.5, 0), []),
            ('analysis', 'read'): ((1, .7), (.5, 0), [(2900, 1840)]),
            ('read', 'readserver'): ((.75, 0), (.75, 1), []),
            ('readserver', 'analysis'): ((0, .5), (1, .3), [(2400, 1600), (2400, 1760)]),
            ('analysis', 'finish'): ((.5, 1), (.5, 0), []),
            ('finish', 'filter'): ((.5, 1), (.5, 0), []),
            ('filter', 'analysis'): ((0, .5), (0, .5), [(1450, 2790), (1450, 1800)]),
            ('filter', 'writer'): ((.5, 1), (.5, 0), []),
            ('feedback', 'writer'): ((.5, 1), (.25, 0), [(900, 3070), (1750, 3070)]),
            ('writer', 'proposal'): ((.5, 1), (.5, 0), []),
            ('proposal', 'quality'): ((.5, 1), (.5, 0), []),
            ('quality', 'task'): ((1, .5), (1, .5), [(3700, 4070), (3700, 590)]),
            ('row', 'boundary'): ((1, .5), (0, .5), []),
        },
    },
    '06_debug_artifact_map': {
        'title_width': 3000,
        'nodes': {
            'dataset': (600, 150, 600, 180), 'provenance': (1600, 150, 600, 180),
            'evaluation': (1100, 540, 600, 180), 'analysis': (500, 930, 600, 180),
            'mainanalysis': (1700, 930, 600, 180), 'proposal': (1100, 1320, 600, 200),
            'gate': (1100, 1710, 600, 180), 'summary': (1100, 2100, 600, 180),
            'whole': (1100, 2490, 600, 200), 'logic': (2200, 2490, 600, 200),
        },
        'edges': {
            ('dataset', 'evaluation'): ((.5, 1), (.25, 0), [(900, 440), (1250, 440)]),
            ('provenance', 'evaluation'): ((.5, 1), (.75, 0), [(1900, 440), (1550, 440)]),
            ('evaluation', 'analysis'): ((.25, 1), (.5, 0), [(1250, 820), (800, 820)]),
            ('evaluation', 'mainanalysis'): ((.75, 1), (.5, 0), [(1550, 820), (2000, 820)]),
            ('analysis', 'proposal'): ((.5, 1), (.25, 0), [(800, 1210), (1250, 1210)]),
            ('mainanalysis', 'proposal'): ((.5, 1), (.75, 0), [(2000, 1210), (1550, 1210)]),
            ('proposal', 'gate'): ((.5, 1), (.5, 0), []),
            ('gate', 'summary'): ((.5, 1), (.5, 0), []),
            ('summary', 'whole'): ((.5, 1), (.5, 0), []),
            ('whole', 'logic'): ((1, .5), (0, .5), []),
            ('gate', 'logic'): ((1, .5), (.5, 0), [(2500, 1800)]),
        },
    },
    '03_matcher_runtime': {
        'title_width': 3630,
        'nodes': {
            'input': (1600, 100, 500, 160),
            'main': (1600, 800, 500, 200),
            'search': (650, 600, 500, 160),
            'index': (650, 350, 500, 150),
            'inspect': (2500, 450, 500, 160),
            'original': (700, 1400, 500, 180),
            'binary': (2500, 1400, 500, 180),
            'subagent': (1600, 1850, 500, 180),
            'originalout': (100, 1850, 500, 180),
            'binaryout': (3100, 1850, 500, 180),
            'final': (2200, 1080, 500, 160),
            'pdf': (1600, 1400, 500, 180),
            'judge': (2200, 1280, 500, 100),
        },
        'edges': {
            ('input', 'main'): ((.5, 1), (.5, 0), []),
            ('main', 'search'): ((0, .25), (1, .4375), [(1500, 850), (1500, 670)]),
            ('search', 'main'): ((1, .6875), (0, .5), [(1250, 710), (1250, 900)]),
            ('search', 'index'): ((.25, 0), (.25, 1), []),
            ('index', 'search'): ((.75, 1), (.75, 0), []),
            ('main', 'inspect'): ((1, .25), (0, .4375), [(2200, 850), (2200, 520)]),
            ('inspect', 'main'): ((0, .6875), (1, .5), [(2450, 560), (2450, 900)]),
            ('main', 'original'): ((0, .75), (.5, 0), [(950, 950)]),
            ('main', 'binary'): ((1, .75), (.5, 0), [(2750, 950)]),
            ('original', 'subagent'): ((.5, 1), (.25, 0), [(950, 1750), (1725, 1750)]),
            ('binary', 'subagent'): ((.5, 1), (.75, 0), [(2750, 1750), (1975, 1750)]),
            ('subagent', 'originalout'): ((0, .5), (1, .5), []),
            ('subagent', 'binaryout'): ((1, .5), (0, .5), []),
            ('originalout', 'main'): ((.5, 0), (.25, 0), [(350, 300), (1725, 300)]),
            ('binaryout', 'main'): ((.5, 0), (.75, 0), [(3350, 300), (1975, 300)]),
            ('main', 'pdf'): ((.5, 1), (.5, 0), []),
            ('pdf', 'original'): ((0, .5), (1, .5), []),
            ('pdf', 'binary'): ((1, .5), (0, .5), []),
            ('main', 'final'): ((1, .95), (.3, 0), [(2350, 990)]),
            ('final', 'judge'): ((.5, 1), (.5, 0), []),
        },
    },
    '01_original_dataset_lineage': {
        'title_width': 2680,
        'nodes': {
            'source': (900, 110, 440, 140),
            'early': (220, 350, 440, 150),
            'sweep': (900, 350, 440, 150),
            'failures': (500, 650, 420, 160),
            'success': (1250, 650, 420, 160),
            'hard': (900, 950, 440, 160),
            'split': (180, 1250, 440, 160),
            'withheld': (1100, 1250, 500, 180),
            'packets': (1100, 1570, 500, 220),
            'corpus': (2100, 1570, 500, 180),
            'main': (1100, 1930, 500, 190),
            'endtest': (1050, 2260, 600, 240),
        },
        'edges': {
            ('source', 'early'): ((0, .5), (.5, 0), [(440, 180)]),
            ('source', 'sweep'): ((.5, 1), (.5, 0), []),
            ('early', 'sweep'): ((1, .5), (0, .5), []),
            ('sweep', 'failures'): ((.25, 1), (.5, 0), [(1010, 575), (710, 575)]),
            ('sweep', 'success'): ((.75, 1), (.5, 0), [(1230, 575), (1460, 575)]),
            ('failures', 'hard'): ((.5, 1), (.25, 0), [(710, 880), (1010, 880)]),
            ('success', 'hard'): ((.5, 1), (.75, 0), [(1460, 880), (1230, 880)]),
            ('hard', 'split'): ((.25, 1), (.5, 0), [(1010, 1180), (400, 1180)]),
            ('hard', 'withheld'): ((.75, 1), (.5, 0), [(1230, 1180), (1350, 1180)]),
            ('withheld', 'packets'): ((.5, 1), (.5, 0), []),
            ('packets', 'main'): ((.5, 1), (.5, 0), []),
            ('sweep', 'corpus'): ((1, .3), (.5, 0), [(2350, 395)]),
            ('corpus', 'main'): ((0, .5), (1, .5), [(1850, 1660), (1850, 2025)]),
            ('main', 'endtest'): ((.5, 1), (.5, 0), []),
            ('sweep', 'endtest'): ((0, .7), (0, .5), [(800, 455), (800, 550), (60, 550), (60, 2380)]),
        },
    },
    '02_binary_dataset_lineage': {
        'title_width': 2200,
        'nodes': {
            'sweep': (1000, 110, 420, 140),
            'required': (600, 350, 380, 160),
            'controls': (1440, 350, 380, 160),
            'omitted': (80, 350, 340, 160),
            'cohort': (1000, 620, 420, 160),
            'train': (200, 850, 400, 150),
            'val': (1800, 850, 400, 150),
            'comparison_gepa': (1000, 850, 420, 150),
            'pilottrain': (200, 1150, 400, 170),
            'main': (1000, 1150, 420, 170),
            'fourarms': (1000, 1510, 420, 170),
            'luna_results': (480, 1830, 650, 300),
            'sol_results': (1400, 1830, 650, 300),
            'warning': (80, 1700, 360, 200),
            'upcoming_main': (1000, 2290, 500, 180),
            'upcoming_evaluation': (1000, 2610, 500, 180),
        },
        # source anchor, target anchor, intermediate orthogonal waypoints
        'edges': {
            ('sweep', 'required'): ((.25, 1), (.5, 0), [(1105, 295), (790, 295)]),
            ('sweep', 'controls'): ((.75, 1), (.5, 0), [(1315, 295), (1630, 295)]),
            ('sweep', 'omitted'): ((0, .5), (.5, 0), [(250, 180)]),
            ('required', 'cohort'): ((.5, 1), (.25, 0), [(790, 560), (1105, 560)]),
            ('controls', 'cohort'): ((.5, 1), (.75, 0), [(1630, 560), (1315, 560)]),
            ('cohort', 'train'): ((.25, 1), (.5, 0), [(1105, 805), (400, 805)]),
            ('cohort', 'val'): ((.75, 1), (.5, 0), [(1315, 805), (2000, 805)]),
            ('train', 'pilottrain'): ((.5, 1), (.5, 0), []),
            ('pilottrain', 'fourarms'): ((.5, 1), (0, .5), [(400, 1595)]),
            ('val', 'fourarms'): ((.5, 1), (1, .5), [(2000, 1595)]),
            ('train', 'comparison_gepa'): ((1, .5), (0, .5), []),
            ('val', 'comparison_gepa'): ((0, .5), (1, .5), []),
            ('comparison_gepa', 'main'): ((.5, 1), (.5, 0), []),
            ('omitted', 'warning'): ((0, .5), (0, .3), [(30, 430), (30, 1760)]),
            ('fourarms', 'warning'): ((0, .9), (1, .5), [(470, 1663), (470, 1800)]),
            ('fourarms', 'luna_results'): ((.25, 1), (.5, 0), [(1105, 1750), (805, 1750)]),
            ('fourarms', 'sol_results'): ((.75, 1), (.5, 0), [(1315, 1750), (1725, 1750)]),
            ('luna_results', 'upcoming_main'): ((.5, 1), (.25, 0), [(805, 2200), (1125, 2200)]),
            ('sol_results', 'upcoming_main'): ((.5, 1), (.75, 0), [(1725, 2200), (1375, 2200)]),
            ('upcoming_main', 'upcoming_evaluation'): ((.5, 1), (.5, 0), []),
        },
    },
}


GRAPHS = [
    {
        'id': '01_original_dataset_lineage', 'title': 'Original setup: how the datasets were built',
        'subtitle': 'Historical datasets; the initial and later 1,000-query samples are different.',
        'direction': 'TB', 'nodes': [
            n('source', 'Normalized Alessandro snapshot', '20,290 studies; 28,055 publications\nSource membership provides reference labels', 'data', 1, 0, 'docs/gepa_and_statistics_chronological_summary_2026-10-11.md'),
            n('early', 'Early development samples', '100-case MVP + initial 1,000 GEPA queries\nExcluded from the later 2,000-query sweep', 'data', 0, 1),
            n('sweep', 'Original seed sweep: 2,000 queries', '1,000 existing-study + 1,000 new-study\nHide incoming publication from candidate records', 'process', 2, 1, 'docs/alessandro_seed_sweep.md'),
            n('failures', '275 final failures', '95 search; 76 comparison; 51 inspection\n25 final decision; 24 retrieval; 4 execution', 'data', 1, 2),
            n('success', '1,725 successful queries', 'Select 725 controls for the development dataset\nHistorical success can change on rerun', 'data', 3, 2),
            n('hard', 'Development dataset: 1,000 queries', 'All 275 failures + 725 successes\nBalanced 500 existing / 500 new', 'data', 2, 3, 'docs/alessandro_hard_gepa.md'),
            n('split', 'Training / validation split: 800 / 200', 'Train: 220 failures + 580 successes\nValidation: 55 failures + 145 successes', 'data', 1, 4),
            n('withheld', 'Later reserved-76 replacement', 'Exclude 76 comparison-failure sources and evidence\nReplace queries; keep 1,000 total: 199 failures + 801 controls', 'process', 3, 4, 'docs/comparison_subagent_weekly_progress_2026-10-16.md'),
            n('packets', 'Comparison-only GEPA: 800 train / 200 validation', 'Five candidates; correct study supplied in matching cases\nBest: comparison C1 (200 selection cases)\nAccuracy: 79% → 84%; utility: .600 → .725', 'process', 2, 5, 'docs/comparison_gepa_v4_results_2026-10-15.md'),
            n('main', 'Main-agent GEPA: same 800 / 200 split', 'Complete matcher; comparison C1 frozen\nBest: main-agent C4 (200 selection cases)\nAccuracy: 82% → 86%; utility: .800 → .830', 'process', 3, 6, 'docs/main_agent_gepa_frozen_c1_results_2026-10-19.md'),
            n('corpus', 'Retrieval corpus is larger than query split', '2,000 source studies; 4,564 publications\nEach query masks its incoming publication', 'data', 0, 5),
            n('endtest', 'Complete matcher: 2,000-query regression check', 'Original seeds vs main C4 + comparison C1\nAccuracy: 86.35% → 86.50%; utility: .8165 → .8210\nIncludes optimization cases; not an independent test\nGain not statistically conclusive', 'process', 2, 7, 'docs/frozen_pair_historical_evaluation_2026-10-19.md'),
        ], 'edges': [
            e('source', 'early'), e('source', 'sweep'), e('early', 'sweep', 'exclude these query sources', True),
            e('sweep', 'failures', 'automatic primary diagnoses'), e('sweep', 'success'),
            e('failures', 'hard', 'all 275'), e('success', 'hard', 'sample 725'),
            e('hard', 'split', 'early broad main-agent experiments'), e('hard', 'withheld', 'later component branch'),
            e('withheld', 'packets', 'rebuild 800 / 200 packets'), e('packets', 'main', 'Use the same training/validation datasets'),
            e('sweep', 'corpus', 'background evidence', True), e('corpus', 'main', 'Serve as the retrieval corpus', True),
            e('main', 'endtest', 'freeze prompts'), e('sweep', 'endtest', 'reuse 2,000 query identities', True),
        ],
    },
    {
        'id': '02_binary_dataset_lineage', 'title': 'Binary setup: datasets, results and upcoming experiments',
        'subtitle': 'Recorded dataset construction and completed experiments. Red boxes mark Upcoming work, not completed runs.',
        'direction': 'TB', 'nodes': [
            n('sweep', 'Binary seed sweep: same 2,000 queries', '1,684 correct; 316 final failures\nAlso save actual publication-candidate verifier calls', 'process', 1, 0, 'docs/pairwise_sweep2000_results_2026-10-19.md'),
            n('required', '166 comparison-primary failures', 'Select latest relevant failed call per query\n140 false no + 26 false yes; one packet per source', 'data', 0, 1, 'src/study_matcher/pairwise_failure_training.py'),
            n('omitted', 'Upcoming: use the other 150 failures', 'Not selected in the current optimization dataset\n69 search; 39 inspection; 22 retrieval\n10 final decision; 10 execution', 'upcoming', 2, 1),
            n('controls', '834 controls from successful queries', 'Actual correct yes on existing-study queries\nActual correct no on successful new-study queries', 'data', 3, 1),
            n('cohort', 'Comparison dataset: 1,000 fixed pairs', '166 failures + 834 controls\n500 expected yes / 500 expected no\nOne incoming publication + one candidate per case', 'data', 1, 3, 'docs/pairwise_gepa_all_failures_v3_2026-10-20.md'),
            n('train', 'Training: 800', '112 false no + 21 false yes + 667 controls\n400 positive / 400 negative pairs', 'data', 0, 4),
            n('val', 'Selection-validation: 200', '28 false no + 5 false yes + 167 controls\n100 positive / 100 negative pairs', 'data', 2, 4),
            n('pilottrain', 'Four-arm training: same 200 cases in EVERY arm', 'Cost-controlled subset of the 800; preserve case-group mix\n28 false no + 5 false yes + 167 controls', 'data', 0, 5, 'src/study_matcher/four_arm_pilot.py'),
            n('comparison_gepa', 'Comparison GEPA — Gemma only', '800 training / 200 selection-validation pairs\nBest: comparison C3\nAccuracy: 85.5% → 89.0%; utility: .825 → .850', 'process', 1, 4, 'docs/pairwise_gepa_all_failures_v3_results_2026-10-20.md'),
            n('fourarms', 'Later four-arm comparison pilot', 'Same unoptimized seed prompt in every arm\nGemma task model fixed; same 200 train / 200 validation\nA: Gemma/Gemma; B: paid/Gemma\nC: Gemma/paid; D: paid/paid — analyst/reflector', 'process', 1, 6, 'docs/binary_comparison_four_arm_one_pager_2026-10-26.md'),
            n('main', 'Main-agent GEPA — comparison C3 fixed', 'Full 800 / 200 query split; uses the earlier Gemma winner\nSeed retained: 88.5% accuracy; utility .830\nNo main-agent run followed the later four-arm winners', 'process', 3, 5, 'docs/manager_pairwise_c3_gepa_results_2026-10-21.md'),
            n('luna_results', 'Four-arm outcomes: GPT-6 Luna in paid roles', 'Each entry = accuracy / utility; SEED → SELECTED on 200 cases\nA: 86.5% / .840 → 89.0% / .865\nB: 85.0% / .825 → 85.0% / .825 (seed retained)\nC: 86.0% / .830 → 87.5% / .835\nD: 85.0% / .820 → 88.5% / .850\nRecorded results from separate runs\nSame seed text; baseline scores measured in each run\nDevelopment-selection results, not an independent test', 'process', 0, 8, 'docs/binary_comparison_four_arm_one_pager_2026-10-26.md'),
            n('sol_results', 'Four-arm outcomes: GPT-6 Sol in paid roles', 'Each entry = accuracy / utility; SEED → SELECTED on 200 cases\nA: 86.0% / .840 → 87.0% / .845\nB: 86.0% / .830 → 86.0% / .830 (seed best so far)\nC: 85.0% / .820 → 86.0% / .835\nD: 85.5% / .830 → 85.5% / .830 (seed retained)\nSame seed text; fresh executions yield different baseline scores\nB stopped early at its budget guard\nNo demonstrated advantage from paid optimizer roles\nDevelopment-selection results, not an independent test', 'process', 2, 8, 'docs/gpt6_sol_four_arm_results_2026-10-24.md'),
            n('warning', 'Upcoming: broaden development coverage', 'Include the omitted failure categories in future datasets\nCurrent optimization used comparison-focused cases\nNot run yet', 'upcoming', 2, 7),
            n('upcoming_main', 'Upcoming: main-agent prompt optimization', 'Select and freeze a comparison prompt from the four-arm results\nOptimize the main-agent prompt with that comparison fixed\nPlanned; no results yet', 'upcoming', 1, 10),
            n('upcoming_evaluation', 'Upcoming: full-matcher evaluation', 'Compare the baseline and newly optimized prompt pair\n2,000-query development regression check\nReport accuracy, utility, fixes/regressions and paired intervals\nNot run yet; not an independent test', 'upcoming', 1, 12),
        ], 'edges': [
            e('sweep', 'required'), e('sweep', 'omitted'), e('sweep', 'controls', 'mine successful call controls'),
            e('required', 'cohort'), e('controls', 'cohort'),
            e('cohort', 'train', '80% of each case group'), e('cohort', 'val', '20% of each case group'),
            e('train', 'pilottrain', 'subsample within training only'),
            e('pilottrain', 'fourarms', 'Use these 200 training cases'), e('val', 'fourarms', 'Same 200 validation cases'),
            e('train', 'comparison_gepa', '800 training pairs'), e('val', 'comparison_gepa', '200 selection cases'),
            e('comparison_gepa', 'main', 'Freeze comparison C3'),
            e('omitted', 'warning', 'Broaden coverage', True), e('fourarms', 'warning', 'Future development', True),
            e('fourarms', 'luna_results', 'Luna pilot'), e('fourarms', 'sol_results', 'Sol pilot'),
            e('luna_results', 'upcoming_main', 'Candidate prompts', True), e('sol_results', 'upcoming_main', 'Candidate prompts', True),
            e('upcoming_main', 'upcoming_evaluation', 'Freeze main + comparison prompts', True),
        ],
    },
    {
        'id': '03_matcher_runtime', 'title': 'Complete matcher: original and binary comparison interfaces',
        'subtitle': 'The main agent chooses searches and the final assignment. The comparison subagent has no search or filesystem tools.',
        'direction': 'TB', 'nodes': [
            n('input', 'Task-visible incoming publication', 'Title, abstract, authors, dates, identifiers\nReference membership hidden; incoming record masked', 'data', 1, 0, 'src/study_matcher/agent.py'),
            n('main', 'MAIN AGENT', 'Prompt + query + tool descriptions + observed tool results\nChooses routes, depth, candidates and final decision', 'model', 1, 1),
            n('search', 'Independent search tools', 'Semantic, lexical, identifier and four aspect routes\nArgs: rationale, top_k, page; rationale is audit-only', 'process', 0, 2),
            n('index', 'Stored profiles and retrieval indexes', 'Stored vectors reused via embedding cache\nRoutes derive queries from the incoming publication', 'data', 0, 3),
            n('inspect', 'get_candidate_study(study_id, rationale)', 'Discovered IDs only; all available linked publications\nNo incoming query publication in candidate list', 'process', 1, 3),
            n('original', 'ORIGINAL: compare_candidate_studies', 'Args: study_ids[1..5], rationale\nPayload: identity_question + query_publication\n+ candidate_studies[] + collected excerpts', 'process', 0, 4),
            n('binary', 'BINARY: verify_candidate_study', 'Args: one study_id, rationale (audit-only)\nPayload: neutral identity_question + query_publication\n+ candidate_study + collected excerpts', 'process', 2, 4),
            n('subagent', 'COMPARISON SUBAGENT', 'Fixed model call: prompt + payload + output schema\nCannot search, open PDFs or see reference labels', 'model', 1, 5),
            n('originalout', 'Original output: CandidateComparison', 'best_study_id / compatible / contradictory IDs\nEvidence + dimension support/conflict/unknown', 'data', 0, 6, 'src/study_matcher/models.py'),
            n('binaryout', 'Binary output: StudyVerification', 'same_study, insufficient_evidence, rationale\nsupporting/conflicting evidence + publication citations', 'data', 2, 6, 'src/study_matcher/pairwise_contract.py'),
            n('final', 'Main-agent final decision', 'match_existing + matched_study_id OR create_new\nreason_codes + evidence_publication_ids', 'data', 1, 7),
            n('pdf', 'Optional PDF tool; OFF in four-arm runs', 'read_full_text_evidence(publication_id, question, ...)\nMain agent reads excerpts; reverify after new evidence', 'note', 3, 3),
            n('judge', 'Evaluator outside the agents', 'Compare final decision with hidden source membership\nSave correctness, failure diagnosis and resource use', 'reference', 1, 8),
        ], 'edges': [
            e('input', 'main'), e('main', 'search', 'tool arguments'), e('search', 'index', 'stored-query retrieval'),
            e('index', 'search', 'ranked publication hits grouped by study'), e('search', 'main', 'IDs, scores, titles, abstracts'),
            e('main', 'inspect', 'inspect plausible candidates'), e('inspect', 'main', 'full available candidate metadata'),
            e('main', 'original', 'original mode'), e('main', 'binary', 'binary mode; one study each call'),
            e('original', 'subagent'), e('binary', 'subagent'), e('subagent', 'originalout', 'original schema'),
            e('subagent', 'binaryout', 'binary schema'), e('originalout', 'main', 'may trigger further search'),
            e('binaryout', 'main', 'no + insufficient = uncertainty'), e('main', 'pdf', 'optional evidence request', True),
            e('pdf', 'original', 'only excerpts already collected', True), e('pdf', 'binary', 'only relevant collected excerpts', True),
            e('main', 'final', 'when ready'), e('final', 'judge', 'reference never enters task payload'),
        ],
    },
    {
        'id': '04_gepa_optimization_loop', 'title': 'GEPA: generation, evaluation, replay and selection',
        'subtitle': 'Shared logical loop. Component mode executes fixed packets; main-agent mode executes the entire matcher.',
        'direction': 'TB', 'nodes': [
            n('datasets', 'Frozen inputs and provenance', 'train / validation files; seed prompt; config\nStable split-prefixed IDs + source/packet hashes', 'data', 1, 0),
            n('initial', 'Evaluate seed on all validation cases', 'Initial selection score; 200 cases\nValidation case feedback is not sent to optimizer LLMs', 'reference', 1, 1),
            n('state', 'GEPA candidate state', 'Select a parent branch, not always the last proposal\nMaintain scores; check iteration/metric/budget limits', 'process', 1, 2),
            n('parent', 'Evaluate parent on training minibatch', 'Usually 32 cases; eligible cached results may be reused\nPerfect minibatch may skip revision', 'process', 1, 3),
            n('analyst', 'Optional failure ANALYST', 'Observed training cases for exact parent only\nInvestigate evidence and controls; supply supported findings', 'model', 0, 4),
            n('reflector', 'REFLECTOR proposes replacement prompt', 'Parent + objective/schema + minibatch feedback\n+ optional filtered analyst findings; one coherent change', 'model', 2, 4),
            n('quality', 'Proposal format and quality gate', 'Parse JSON; reject wrong schema, copied case IDs\nunchanged/cosmetic/repeated or undeployable instructions', 'gate', 2, 5),
            n('child', 'Evaluate child on SAME training minibatch', 'Task call uses only prompt + actual task input\nScore valid answers, errors and citations', 'process', 2, 6),
            n('mini', 'Strict minibatch improvement?', 'Sum(child utility) > sum(parent utility)\nThis is an optimization gate, not a significance test', 'gate', 2, 7),
            n('replay', 'Fresh parent/child training replay', 'Usually 32 other training cases\nPrioritize previous fixes/successes and balance classes', 'process', 2, 8),
            n('replaygate', 'Replay acceptance', 'Child utility >= parent AND zero newly incorrect cases\nReject if replay/validation budget cannot fit', 'gate', 2, 9),
            n('validation', 'Full validation for admitted candidate', 'Evaluate all 200 selection cases\nCan still score worse than seed or other candidates', 'reference', 2, 10),
            n('next', 'Next iteration / branch selection', 'Replay rejection is saved; not a complete cumulative\nrejection-history dossier supplied to next reflector', 'process', 0, 8),
            n('winner', 'Selected prompt artifact', 'best_prompt.txt + optimization_summary.json\nA seed may remain selected; acceptance is not promotion', 'data', 0, 11),
            n('external', 'Separate complete-matcher evaluation', 'Explicit later script; matching fresh baseline + challenger\nFour-arm selected prompts did NOT receive this test', 'note', 0, 12),
        ], 'edges': [
            e('datasets', 'initial'), e('initial', 'state'), e('datasets', 'parent', 'training examples', True),
            e('state', 'parent'), e('parent', 'next', 'all perfect: skip', True), e('parent', 'analyst'),
            e('parent', 'reflector', 'minibatch feedback'), e('analyst', 'reflector', 'filtered findings'),
            e('reflector', 'quality'), e('quality', 'next', 'invalid / unchanged'), e('quality', 'child', 'eligible'),
            e('child', 'mini'), e('mini', 'next', 'no'), e('mini', 'replay', 'yes'), e('replay', 'replaygate'),
            e('replaygate', 'next', 'reject'), e('replaygate', 'validation', 'pass'),
            e('validation', 'state', 'selection score updates state'), e('next', 'state', 'continue'),
            e('state', 'winner', 'search completed'), e('winner', 'external', 'manual experimental follow-up', True),
        ],
    },
    {
        'id': '05_analyst_reflector_interfaces', 'title': 'Binary optimization: exactly what crosses each interface',
        'subtitle': 'Gold labels exist outside task input. Complete prepared evidence can be read by the analyst; reflector feedback is bounded.',
        'direction': 'TB', 'nodes': [
            n('row', 'Dataset row: wrapper + task input', 'Wrapper: example_id, split, source/query IDs, expected label\ninput: identity_question, query_publication, candidate_study, excerpts', 'data', 0, 0, 'src/study_matcher/pairwise_dataset.py'),
            n('task', 'Gemma task call', 'ONLY input + current comparison prompt + StudyVerification schema\nNo expected label, mining outcome, analyst or diagnostics', 'model', 0, 1, 'src/study_matcher/agent.py'),
            n('score', 'PairwiseEvaluator / judge_pair', 'Output versus expected_same_study + citation ownership\nReturn numeric utility AND structured feedback', 'process', 1, 2, 'src/study_matcher/pairwise_optimization.py'),
            n('observed', 'Observed records: exact parent + train only', 'Latest recorded observation per example\nMay include earlier minibatches and replay; not all prior runs', 'data', 0, 3),
            n('analysis', 'Analyst initial request', 'Objective, current prompt, schema, exact errors/diagnostics\nObserved counts + case index; select up to 4 failures + 2 successes', 'model', 0, 4, 'src/study_matcher/comparison_feedback.py'),
            n('read', 'Analyst read request JSON', 'action=read; 1..4 requests\ncase=E#, section, study_id if candidate, offset / optional find', 'data', 0, 5),
            n('readserver', 'Local evidence reader', 'query / candidate / input / output / errors\ndiagnostics / execution / reference; paginated with read receipts', 'process', 1, 5),
            n('finish', 'Analyst finish JSON', 'Assessments: observation, alternative_explanation, uncertainty\nrecommendation: cases, reason, change, test; control_comparison\nOr recommendation=null + no_change_reason', 'data', 0, 6),
            n('filter', 'Evidence coverage and scope checks', 'Attach technical facts + receipts; enforce complete relevant reads\nOnly findings with prompt_actionable=true are forwarded', 'gate', 1, 7),
            n('feedback', 'Minibatch feedback: bounded excerpts', 'Outcomes + output + exact errors + technical diagnostics\nReference boolean; query/candidate snippets; explicit truncation flags', 'data', 3, 4),
            n('writer', 'Reflector request sections', 'OBJECTIVE; OUTPUT SCHEMA; ERROR DEFINITIONS\nCURRENT PROMPT; MINIBATCH COUNTS\nOPTIONAL TRAINING ANALYSIS; TRAINING FEEDBACK', 'model', 2, 8, 'src/study_matcher/comparison_optimization.py'),
            n('proposal', 'Reflector output JSON', 'failure_pattern; proposed_change; expected_effect\nregression_risk; preserve; prompt = full replacement text', 'data', 2, 9),
            n('quality', 'Parse and validate proposal', 'Hypothesis saved for audit; only replacement prompt\nbecomes candidate task instructions after checks', 'gate', 2, 10),
            n('boundary', 'Evidence-access boundary', 'Labels help scoring and training diagnosis, not deployment evidence\nE# = analyst case handle; S# / P# = packet-local study/publication IDs', 'reference', 3, 2),
        ], 'edges': [
            e('row', 'task', 'row.input only'), e('row', 'score', 'expected label outside task', True),
            e('task', 'score', 'output + trace + usage'), e('score', 'observed', 'save records'),
            e('score', 'feedback', 'current training minibatch'), e('observed', 'analysis'), e('analysis', 'read'),
            e('read', 'readserver'), e('readserver', 'analysis', 'reads + errors + next_offset + coverage'),
            e('analysis', 'finish', 'finish when ready'), e('finish', 'filter'), e('filter', 'analysis', 'one repair opportunity if calls remain', True),
            e('filter', 'writer', 'eligible findings; raw assessments withheld'), e('feedback', 'writer'),
            e('writer', 'proposal'), e('proposal', 'quality'), e('quality', 'task', 'eligible replacement used for new evaluations', True),
            e('row', 'boundary', 'supervised training boundary', True),
        ],
    },
    {
        'id': '06_debug_artifact_map', 'title': 'Debugging map: question to artifact to code',
        'subtitle': 'Read immutable run artifacts first; compare hashes before attributing score differences to a prompt.',
        'direction': 'LR', 'nodes': [
            n('dataset', 'Why was this case selected?', 'Dataset manifest.json + selection.json / mining_records.jsonl\ntrain.jsonl / validation.jsonl include wrapper + exact input', 'data', 0, 0),
            n('provenance', 'What configuration actually ran?', 'Run provenance_manifest.json + paid_arm_plan.json\nPrompt/model/config/source/input hashes; usage and budget ledger', 'data', 0, 1),
            n('evaluation', 'What happened on this case?', 'metric_evaluations.jsonl: split, prompt hash, packet hash\noutput, outcome, errors, utility, trace events and tokens', 'data', 1, 2),
            n('analysis', 'What did the component analyst read?', 'analysis/NNN.json: history, reads, case_sources\nresult.analysis, investigation_complete, withheld findings', 'data', 2, 3),
            n('mainanalysis', 'What did the main-agent analyst read?', 'failure_analysis/NNN/report.json + snapshot.json\ntranscript.json and read/visibility evidence', 'data', 3, 3),
            n('proposal', 'What exactly reached the reflector?', 'proposals/NNN.json: reflection_input + raw_response\nproposed_prompt + hypothesis + quality/error + role usage', 'data', 2, 4),
            n('gate', 'Why was a proposal rejected?', 'proposal_decisions.jsonl: parent/candidate scores\nminibatch IDs; replay cases; regressions; reason', 'data', 2, 5),
            n('summary', 'What does the selected score mean?', 'optimization_summary.json + best_prompt.txt\nSelection validation, not independent/end-to-end performance', 'data', 2, 6),
            n('whole', 'Did the complete matcher improve?', 'runs/ID: predictions + traces + diagnostic_cases\ncomparisons/ID: report.md + summary.json + paired cases', 'data', 1, 7),
            n('logic', 'Locate the mechanism in source', 'Dataset builders -> agent.py / models.py -> evaluator\ncomparison_feedback.py -> comparison_optimization.py\nMain-agent path uses optimization_analysis / optimization_strategy', 'process', 3, 7),
        ], 'edges': [
            e('dataset', 'evaluation', 'input and reference'), e('provenance', 'evaluation', 'same hashes?'),
            e('evaluation', 'analysis', 'component path: train + exact parent'),
            e('evaluation', 'mainanalysis', 'full-matcher optimization path'),
            e('analysis', 'proposal', 'filtered findings'), e('mainanalysis', 'proposal', 'main-agent findings'),
            e('proposal', 'gate', 'actual proposed prompt'), e('gate', 'summary', 'admitted candidates'),
            e('summary', 'whole', 'separate end-to-end evaluation if executed', True),
            e('whole', 'logic', 'outcome / diagnosis / behavior'), e('gate', 'logic', 'acceptance rules', True),
        ],
    },
]


def label(node):
    return node['title'] + '\n' + node['detail']


def mermaid(graph):
    rows = [f'flowchart {graph["direction"]}']
    for node in graph['nodes']:
        text = html.escape(label(node), quote=True).replace('\n', '<br/>')
        shape = ('{', '}') if node['kind'] == 'gate' else ('[', ']')
        rows.append(f'  {node["id"]}{shape[0]}"{text}"{shape[1]}:::{node["kind"]}')
    for edge in graph['edges']:
        line = '-.->' if edge['dashed'] else '-->'
        caption = f'|"{html.escape(edge["label"], quote=True)}"|' if edge['label'] else ''
        rows.append(f'  {edge["from"]} {line}{caption} {edge["to"]}')
    for kind, (fill, stroke) in COLORS.items():
        rows.append(f'  classDef {kind} fill:{fill},stroke:{stroke},color:#0f172a,stroke-width:1.5px')
    return '\n'.join(rows) + '\n'


def plantuml(graph):
    rows = ['@startuml', '!pragma layout smetana', 'skinparam backgroundColor white',
            'skinparam shadowing false', 'skinparam roundcorner 12',
            'skinparam defaultFontName Helvetica', 'skinparam defaultFontSize 13',
            'skinparam ArrowColor #64748B', 'skinparam nodesep 45', 'skinparam ranksep 50',
            'skinparam rectangleBorderColor #64748B',
            'left to right direction' if graph['direction'] == 'LR' else 'top to bottom direction',
            'title ' + graph['title']]
    for node in graph['nodes']:
        text = label(node).replace('"', "'").replace('\n', '\\n')
        fill, _ = COLORS[node['kind']]
        rows.append(f'rectangle "{text}" as {node["id"]} {fill}')
    for edge in graph['edges']:
        line = '..>' if edge['dashed'] else '-->'
        caption = ' : ' + edge['label'].replace('"', "'") if edge['label'] else ''
        rows.append(f'{edge["from"]} {line} {edge["to"]}{caption}')
    rows += ['@enduml', '']
    return '\n'.join(rows)


def drawio_graph(graph, parent, geometry=None):
    layout = DRAWIO_LAYOUTS.get(graph['id'])
    diagram = ET.SubElement(parent, 'diagram', {'id': graph['id'], 'name': graph['title']})
    model = ET.SubElement(diagram, 'mxGraphModel', {'dx': '1600', 'dy': '1200', 'grid': '1',
        'gridSize': '10', 'guides': '1', 'tooltips': '1', 'connect': '1', 'arrows': '1',
        'fold': '1', 'page': '0', 'pageScale': '1', 'pageWidth': '1654', 'pageHeight': '2339',
        'math': '0', 'shadow': '0'})
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', {'id': '0'})
    ET.SubElement(root, 'mxCell', {'id': '1', 'parent': '0'})
    title = ET.SubElement(root, 'mxCell', {'id': 'diagram_title', 'parent': '1', 'vertex': '1',
        'value': html.escape(graph['title']) + '<br><span style="font-size:12px">' + html.escape(graph['subtitle']) + '</span>',
        'style': 'text;html=1;align=left;verticalAlign=middle;fontSize=22;fontStyle=1;whiteSpace=wrap;'})
    ET.SubElement(title, 'mxGeometry', {'x': '40', 'y': '10', 'width': str(layout['title_width'] if layout else 1300), 'height': '85', 'as': 'geometry'})
    for node in graph['nodes']:
        fill, stroke = COLORS[node['kind']]
        style = f'rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor=#0f172a;fontSize=13;spacing=10;'
        cell = ET.SubElement(root, 'mxCell', {'id': 'node_' + node['id'], 'parent': '1', 'vertex': '1',
            'value': '<b>' + html.escape(node['title']) + '</b><br>' + html.escape(node['detail']).replace('\n', '<br>'),
            'style': style})
        box = (geometry or {}).get(node['id'])
        pos = {'x': str(box['x'] + 40), 'y': str(box['y'] + 115), 'width': str(box['width']), 'height': str(box['height'])} if box else {
            'x': str(node['x']), 'y': str(node['y']), 'width': '310', 'height': '118'}
        if layout:
            pos = {key: str(value) for key, value in zip(('x', 'y', 'width', 'height'), layout['nodes'][node['id']])}
        ET.SubElement(cell, 'mxGeometry', {**pos, 'as': 'geometry'})
    for i, edge in enumerate(graph['edges']):
        style = 'edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;endArrow=block;endFill=1;strokeColor=#64748b;fontSize=11;labelBackgroundColor=#ffffff;'
        if edge['dashed']:
            style += 'dashed=1;'
        route = layout['edges'][(edge['from'], edge['to'])] if layout else None
        if route:
            start, end, _ = route
            style += f'exitX={start[0]};exitY={start[1]};exitPerimeter=0;entryX={end[0]};entryY={end[1]};entryPerimeter=0;'
        cell = ET.SubElement(root, 'mxCell', {'id': f'edge_{i}', 'parent': '1', 'edge': '1',
            'source': 'node_' + edge['from'], 'target': 'node_' + edge['to'], 'value': edge['label'], 'style': style})
        edge_geometry = ET.SubElement(cell, 'mxGeometry', {'relative': '1', 'as': 'geometry'})
        if route and route[2]:
            points = ET.SubElement(edge_geometry, 'Array', {'as': 'points'})
            for x, y in route[2]:
                ET.SubElement(points, 'mxPoint', {'x': str(x), 'y': str(y)})


def export_drawio(geometries=None):
    document = ET.Element('mxfile', {'host': 'app.diagrams.net', 'version': '24.7.17', 'type': 'device', 'compressed': 'false'})
    for graph in GRAPHS:
        single = ET.Element('mxfile', {'host': 'app.diagrams.net', 'type': 'device', 'compressed': 'false'})
        geom = (geometries or {}).get(graph['id'])
        drawio_graph(graph, document, geom)
        drawio_graph(graph, single, geom)
        ET.indent(single)
        ET.ElementTree(single).write(OUT / 'drawio' / f'{graph["id"]}.drawio', encoding='utf-8', xml_declaration=True)
    ET.indent(document)
    ET.ElementTree(document).write(OUT / 'drawio' / 'gepa_system_map.drawio', encoding='utf-8', xml_declaration=True)


def main():
    for name in ('mermaid', 'plantuml', 'drawio', 'previews', 'examples'):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    for graph in GRAPHS:
        ids = {node['id'] for node in graph['nodes']}
        assert len(ids) == len(graph['nodes'])
        assert all(edge['from'] in ids and edge['to'] in ids for edge in graph['edges'])
        for node in graph['nodes']:
            if node['source']:
                assert (ROOT / node['source']).exists(), node['source']
        (OUT / 'mermaid' / f'{graph["id"]}.mmd').write_text(mermaid(graph))
        (OUT / 'plantuml' / f'{graph["id"]}.puml').write_text(plantuml(graph))
    export_drawio()
    (OUT / 'diagram_spec.json').write_text(json.dumps(GRAPHS, indent=2) + '\n')
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (ROOT / 'src/study_matcher').glob('*.py')}
    (OUT / 'source_snapshot.json').write_text(json.dumps({'documentation_date': '2026-10-26',
        'scope': 'Current interfaces plus explicitly labelled historical cohort lineage; no new runs.',
        'source_sha256': hashes}, indent=2) + '\n')
    guide = ['# Diagram sources and previews', '',
             'Documentation snapshot: 26 October 2026. Each numbered view has equivalent Mermaid, PlantUML and draw.io sources.', '',
             'See [the reading and debugging guide](README.md) for contracts, caveats and actual example payloads.', '']
    for graph in GRAPHS:
        key = graph['id']
        guide += [f'## {graph["title"]}', '', graph['subtitle'], '',
            f'[Mermaid](mermaid/{key}.mmd) · [PlantUML](plantuml/{key}.puml) · [draw.io](drawio/{key}.drawio)', '',
            '```mermaid', mermaid(graph).rstrip(), '```', '']
    (OUT / 'mermaid_views.md').write_text('\n'.join(guide))
    print(f'Exported {len(GRAPHS)} views in three editable formats to {OUT}')


if __name__ == '__main__':
    main()
