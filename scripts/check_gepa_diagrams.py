"""Offline content/link/native-source checks and local gallery visual QA."""
from pathlib import Path
import base64
import hashlib
import json
from itertools import combinations
import re
import xml.etree.ElementTree as ET

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'docs/diagrams/gepa'


def check_layout(graph_id, geometry_file):
    """Check actual mxGraph-rendered routes and text, not just intended positions."""
    geometry = json.loads((BASE/geometry_file).read_text())
    assert geometry['source_xml_sha256'] == hashlib.sha256((BASE/'drawio'/f'{graph_id}.drawio').read_bytes()).hexdigest()
    nodes, edges = geometry['nodes'], geometry['edges']

    def overlap(a, b):
        return (min(a['x']+a['width'], b['x']+b['width'])-max(a['x'], b['x']) > .5
                and min(a['y']+a['height'], b['y']+b['height'])-max(a['y'], b['y']) > .5)

    def hits_box(a, b, r):
        if abs(a['y']-b['y']) < .1:
            return (r['y']+.5 < a['y'] < r['y']+r['height']-.5
                    and min(max(a['x'], b['x']), r['x']+r['width'])-max(min(a['x'], b['x']), r['x']) > .5)
        assert abs(a['x']-b['x']) < .1, 'Expected orthogonal routes'
        return (r['x']+.5 < a['x'] < r['x']+r['width']-.5
                and min(max(a['y'], b['y']), r['y']+r['height'])-max(min(a['y'], b['y']), r['y']) > .5)

    def crosses(a, b, c, d):
        ah, ch = abs(a['y']-b['y']) < .1, abs(c['y']-d['y']) < .1
        if ah == ch:
            axis, fixed = ('x', 'y') if ah else ('y', 'x')
            return (abs(a[fixed]-c[fixed]) < .1
                    and min(max(a[axis], b[axis]), max(c[axis], d[axis]))-max(min(a[axis], b[axis]), min(c[axis], d[axis])) > .5)
        if not ah:
            a, b, c, d = c, d, a, b
        return (min(a['x'], b['x'])-.1 <= c['x'] <= max(a['x'], b['x'])+.1
                and min(c['y'], d['y'])-.1 <= a['y'] <= max(c['y'], d['y'])+.1)

    for a, b in combinations(nodes, 2):
        assert not overlap(a, b), ('overlapping boxes', a['id'], b['id'])
    for edge in edges:
        for node in nodes:
            if node['id'] not in (edge['source'], edge['target']):
                assert not any(hits_box(a, b, node) for a, b in zip(edge['points'], edge['points'][1:])), ('arrow crosses box', edge['id'], node['id'])
            if edge['label_bounds']:
                assert not overlap(edge['label_bounds'], node), ('label overlaps box', edge['id'], node['id'])
    for a, b in combinations(edges, 2):
        assert not any(crosses(p, q, r, s) for p, q in zip(a['points'], a['points'][1:]) for r, s in zip(b['points'], b['points'][1:])), ('arrows cross', a['id'], b['id'])
        if a['label_bounds'] and b['label_bounds']:
            assert not overlap(a['label_bounds'], b['label_bounds']), ('labels overlap', a['id'], b['id'])
        for label, other in ((a, b), (b, a)):
            if label['label_bounds']:
                assert not any(hits_box(p, q, label['label_bounds']) for p, q in zip(other['points'], other['points'][1:])), ('arrow crosses label', other['id'], label['id'])
    return {'nodes_including_title': len(nodes), 'arrows': len(edges), 'box_overlaps': 0,
            'arrow_box_collisions': 0, 'arrow_crossings': 0, 'label_collisions': 0}


def main():
    graphs = json.loads((BASE/'diagram_spec.json').read_text())
    links = 0
    for page in BASE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)', page.read_text()):
            if '://' not in target:
                assert (page.parent/target.split('#')[0]).exists(), (page, target)
                links += 1
    for graph in graphs:
        key = graph['id']
        if key in ('01_original_dataset_lineage', '02_binary_dataset_lineage'):
            assert {node['kind'] for node in graph['nodes']} <= {'data', 'process', 'upcoming'}
        if key == '02_binary_dataset_lineage':
            assert not any(re.search(r'\b\d{1,2}(?:[–-]\d{1,2})?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b', node['title']+' '+node['detail']) for node in graph['nodes'])
        for fmt, ext in [('mermaid','mmd'),('plantuml','puml'),('drawio','drawio')]:
            assert (BASE/fmt/f'{key}.{ext}').exists()
            svg = ET.parse(BASE/'previews'/f'{key}.{fmt}.svg')
            assert svg.getroot().tag.endswith('svg')
        xml = ET.parse(BASE/'drawio'/f'{key}.drawio')
        cells = xml.findall('.//mxCell')
        assert sum(c.get('vertex') == '1' for c in cells) == len(graph['nodes'])+1
        assert sum(c.get('edge') == '1' for c in cells) == len(graph['edges'])
    snapshot = json.loads((BASE/'source_snapshot.json').read_text())
    stale = [name for name, sha in snapshot['source_sha256'].items()
             if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha]
    assert not stale, f'Documentation source snapshot changed: {stale}'
    cohort = ROOT/'.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3'
    manifest = json.loads((cohort/'manifest.json').read_text())
    assert manifest['selection']['comparison_failure_studies'] == 166
    assert manifest['selection']['successful_controls'] == 834
    assert manifest['splits']['train']['historical_call_outcomes'] == {'correct':667,'false_support':21,'missed_match':112}
    pilot = json.loads((cohort.parent/'alessandro-pairwise-paid-pilot-200-v1/manifest.json').read_text())
    assert all(x['historical_call_outcomes'] == {'correct':167,'false_support':5,'missed_match':28} for x in pilot['splits'].values())
    sample = json.loads((BASE/'examples/actual_training_case.json').read_text())
    assert 'expected_same_study' not in sample['task_input']
    assert sample['dataset_wrapper_NOT_task_input']['split'] == 'train'
    assert sample['task_input'] == sample['evaluator_feedback_BEFORE_bounding']['input']
    assert hashlib.sha256(json.dumps(sample['task_input'],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest() == sample['dataset_wrapper_NOT_task_input']['packet_sha256']
    forwarded = json.loads((BASE/'examples/analyst_report_forwarded_to_reflector.json').read_text())
    assert 'assessments' not in forwarded['analysis'] and 'recommendation' not in forwarded['analysis']
    assert all(f['prompt_actionable'] for f in forwarded['analysis']['findings'])
    binary_layout = check_layout('02_binary_dataset_lineage', 'binary_layout_geometry.json')
    original_layout = check_layout('01_original_dataset_lineage', 'original_layout_geometry.json')
    matcher_layout = check_layout('03_matcher_runtime', 'matcher_layout_geometry.json')
    optimization_layout = check_layout('04_gepa_optimization_loop', 'optimization_layout_geometry.json')
    interfaces_layout = check_layout('05_analyst_reflector_interfaces', 'interfaces_layout_geometry.json')
    debug_layout = check_layout('06_debug_artifact_map', 'debug_layout_geometry.json')
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True,args=['--no-sandbox'])
        page = browser.new_page(viewport={'width':1550,'height':1100})
        page.route('http://**/*',lambda route:route.abort())
        page.route('https://**/*',lambda route:route.abort())
        page.goto((BASE/'index.html').as_uri())
        assert page.locator('[data-format]').count() == 0
        checked = 0
        for i, graph in enumerate(graphs):
            page.locator('#nav button').nth(i).click()
            if i < 2:
                assert page.locator('.legend span').all_text_contents() == ['Dataset', 'Process / evaluation', 'Upcoming']
            page.wait_for_function('''(key) => {const img=document.querySelector('#diagram');
                return img.src.includes(`${key}.drawio.svg`) && img.complete && img.naturalWidth>0}''',
                arg=graph['id'])
            assert page.locator('#source').get_attribute('href') == f'drawio/{graph["id"]}.drawio'
            checked += 1
        page.locator('#nav button').nth(1).click()
        page.wait_for_function('() => document.querySelector("#diagram").complete')
        page.screenshot(path=str(BASE/'previews/gallery.png'))
        cards = []
        for graph in graphs:
            for fmt in ('drawio',):
                path = BASE/'previews'/f'{graph["id"]}.{fmt}.png'
                encoded = base64.b64encode(path.read_bytes()).decode()
                cards.append(f'<article><b>{graph["id"][:2]} · {fmt}</b><img src="data:image/png;base64,{encoded}"></article>')
        page.set_content('<html><head><style>body{font-family:Arial;background:#e8eef6;margin:16px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}article{background:white;border-radius:10px;height:355px;padding:12px;text-align:center}b{font-size:14px;display:block;margin-bottom:10px}img{max-width:100%;max-height:305px;object-fit:contain}</style></head><body><h2>GEPA system map · local render QA</h2><div class="grid">'+''.join(cards)+'</div></body></html>')
        page.screenshot(path=str(BASE/'previews/qa_contact_sheet.png'),full_page=True)
        browser.close()
    result={'documentation_date':'2026-10-26','gallery_updated':'2026-11-01',
        'gallery_format':'drawio','views':len(graphs),'gallery_views_checked':checked,
        'markdown_links_checked':links,'source_snapshot_matches':not stale,
        'dataset_counts_match_manifests':True,'actual_training_example_hash_matches':True,
        'analyst_forwarding_filter_verified':True,'native_shapes_and_edges_verified':True,
        'binary_layout':binary_layout,'original_layout':original_layout,'matcher_layout':matcher_layout,
        'optimization_layout':optimization_layout,'interfaces_layout':interfaces_layout,'debug_layout':debug_layout,
        'new_model_calls':0,'new_embedding_calls':0,'runtime_or_dataset_changes':False}
    (BASE/'documentation_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
