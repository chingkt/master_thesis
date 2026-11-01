"""Render diagrams locally with cached Mermaid/Chrome and optional PlantUML/JRE.

No network requests or model calls. Dependencies are cached under
.cache/diagram_tools. Run build_gepa_diagrams.py first.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/diagrams/gepa'
CACHE = ROOT / '.cache/diagram_tools'


def java_binary():
    existing = list((CACHE / 'java').glob('**/bin/java'))
    archive = CACHE / 'jre17-mac-aarch64.tar.gz'
    if not existing and archive.exists():
        with tarfile.open(archive, 'r:gz') as tar:
            tar.extractall(CACHE / 'java', filter='data')
        existing = list((CACHE / 'java').glob('**/bin/java'))
    return existing[0] if existing else None


def render_drawio(graphs, receipt):
    renderer = CACHE / 'mxClient-4.2.2.js'
    if not renderer.exists():
        return
    receipt['drawio']['previews'] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                                    headless=True, args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1600, 'height': 1100})
        page.route('http://**/*', lambda route: route.abort())
        page.route('https://**/*', lambda route: route.abort())
        page.set_content('<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;background:white"><div id="graph" style="position:relative;width:6000px;height:9000px"></div><div id="preview"></div></body></html>')
        page.evaluate('''() => { window.mxLoadResources=false;window.mxLoadStylesheets=false;
            window.mxBasePath='';window.mxImageBasePath=''; }''')
        page.add_script_tag(path=str(renderer))
        for graph in graphs:
            key = graph['id']
            xml = (OUT / 'drawio' / f'{key}.drawio').read_text()
            result = page.evaluate('''xml => {
                const container=document.querySelector('#graph');container.innerHTML='';container.style.display='block';
                const graph=new mxGraph(container);graph.setEnabled(false);graph.setHtmlLabels(true);
                const doc=mxUtils.parseXml(xml);new mxCodec(doc).decode(doc.querySelector('mxGraphModel'),graph.getModel());
                graph.getView().validate();const b=graph.getGraphBounds();
                const svgDoc=mxUtils.createXmlDocument();const svg=svgDoc.createElementNS(mxConstants.NS_SVG,'svg');
                svg.setAttribute('xmlns',mxConstants.NS_SVG);svg.setAttribute('width',Math.ceil(b.width+40));
                svg.setAttribute('height',Math.ceil(b.height+40));svg.setAttribute('viewBox',`0 0 ${Math.ceil(b.width+40)} ${Math.ceil(b.height+40)}`);
                svg.setAttribute('style','background:white');svgDoc.appendChild(svg);
                const canvas=new mxSvgCanvas2D(svg);canvas.translate(20-b.x,20-b.y);
                new mxImageExport().drawState(graph.getView().getState(graph.getModel().getRoot()),canvas);
                const cells=Object.values(graph.getModel().cells);const out=mxUtils.getXml(svg);
                const box=r=>r?{x:r.x,y:r.y,width:r.width,height:r.height}:null;
                const geometry={nodes:[],edges:[]};
                for(const cell of cells){const state=graph.getView().getState(cell);if(!state)continue;
                    if(cell.vertex)geometry.nodes.push({id:cell.id,...box(state)});
                    if(cell.edge)geometry.edges.push({id:cell.id,source:cell.source.id,target:cell.target.id,
                        points:(state.absolutePoints||[]).filter(Boolean).map(p=>({x:p.x,y:p.y})),
                        label_bounds:box(state.text&&state.text.boundingBox)});
                }
                graph.destroy();container.style.display='none';
                document.querySelector('#preview').innerHTML=out;
                return {svg:out,vertices:cells.filter(x=>x.vertex).length,edges:cells.filter(x=>x.edge).length,geometry};
            }''', xml)
            assert result['vertices'] == len(graph['nodes'])+1
            assert result['edges'] == len(graph['edges'])
            (OUT / 'previews' / f'{key}.drawio.svg').write_text(result['svg'])
            layout_names = {'01_original_dataset_lineage': 'original_layout_geometry.json',
                            '02_binary_dataset_lineage': 'binary_layout_geometry.json',
                            '03_matcher_runtime': 'matcher_layout_geometry.json',
                            '04_gepa_optimization_loop': 'optimization_layout_geometry.json',
                            '05_analyst_reflector_interfaces': 'interfaces_layout_geometry.json',
                            '06_debug_artifact_map': 'debug_layout_geometry.json'}
            if key in layout_names:
                result['geometry']['source_xml_sha256'] = hashlib.sha256(xml.encode()).hexdigest()
                (OUT / layout_names[key]).write_text(json.dumps(result['geometry'],indent=2)+'\n')
            page.evaluate('''() => {const s=document.querySelector('#preview svg');s.style.maxWidth='1560px';
                s.style.height='auto';s.style.display='block';s.style.margin='20px';}''')
            page.locator('#preview').screenshot(path=str(OUT/'previews'/f'{key}.drawio.png'))
            receipt['drawio']['previews'][key] = {'rendered_with': 'mxGraph XML decoder and SVG exporter',
                'vertices_including_title': result['vertices'], 'edges': result['edges']}
            print('draw.io XML rendered:',key,flush=True)
        # Render PNGs of the native PlantUML SVGs for quick local review.
        for graph in graphs:
            key = graph['id']; svg = OUT/'previews'/f'{key}.plantuml.svg'
            if svg.exists():
                page.locator('#preview').evaluate('(element,svg) => element.innerHTML=svg',svg.read_text())
                page.evaluate('''() => {const s=document.querySelector('#preview svg');s.style.maxWidth='1560px';
                    s.style.height='auto';s.style.display='block';s.style.margin='20px';}''')
                page.locator('#preview').screenshot(path=str(OUT/'previews'/f'{key}.plantuml.png'))
        browser.close()
    receipt['drawio']['application_rendered'] = 'mxGraph renderer (not diagrams.net editor UI)'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plantuml-only', action='store_true')
    args = parser.parse_args()
    graphs = json.loads((OUT / 'diagram_spec.json').read_text())
    receipt = json.loads((OUT / 'render_receipt.json').read_text()) if (OUT / 'render_receipt.json').exists() else {}
    if not args.plantuml_only:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                                        headless=True, args=['--no-sandbox'])
            page = browser.new_page(viewport={'width': 1600, 'height': 1100}, device_scale_factor=1)
            page.set_content('<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;background:white"><main id="view"></main></body></html>')
            page.route('http://**/*', lambda route: route.abort())
            page.route('https://**/*', lambda route: route.abort())
            page.add_script_tag(path=str(CACHE / 'mermaid-11.12.0.min.js'))
            page.evaluate('''() => mermaid.initialize({startOnLoad:false,securityLevel:'strict',
                theme:'base',themeVariables:{fontFamily:'Arial, sans-serif',fontSize:'15px',
                primaryTextColor:'#0f172a',lineColor:'#64748b',edgeLabelBackground:'#ffffff'},
                flowchart:{htmlLabels:true,curve:'basis',nodeSpacing:35,rankSpacing:55,useMaxWidth:false}})''')
            geometry = {}
            receipt['mermaid'] = {}
            for graph in graphs:
                key = graph['id']
                code = (OUT / 'mermaid' / f'{key}.mmd').read_text()
                result = page.evaluate('''async ({code,key}) => {
                    await mermaid.parse(code);
                    const result = await mermaid.render('render_'+key,code);
                    document.querySelector('#view').innerHTML=result.svg;
                    await document.fonts.ready;
                    const svg=document.querySelector('#view svg');
                    const rect=svg.getBoundingClientRect();
                    const nodes={};
                    for(const g of svg.querySelectorAll('g.node')) {
                        const id=g.id.replace(/^flowchart-/, '').replace(/-\\d+$/, '');
                        const r=g.getBoundingClientRect();
                        nodes[id]={x:r.x-rect.x,y:r.y-rect.y,width:r.width,height:r.height};
                    }
                    return {svg:new XMLSerializer().serializeToString(svg),width:rect.width,height:rect.height,nodes};
                }''', {'code': code, 'key': key})
                assert set(result['nodes']) == {n['id'] for n in graph['nodes']}, key
                svg_path = OUT / 'previews' / f'{key}.mermaid.svg'
                svg_path.write_text(result['svg'])
                # Make a readable overview PNG; full detail remains in the SVG.
                page.evaluate('''() => {const s=document.querySelector('#view svg');
                    s.style.maxWidth='1560px';s.style.height='auto';s.style.display='block';s.style.margin='20px';}''')
                page.locator('#view').screenshot(path=str(OUT / 'previews' / f'{key}.mermaid.png'), timeout=30000)
                geometry[key] = result['nodes']
                receipt['mermaid'][key] = {'parsed': True, 'nodes': len(result['nodes']),
                    'width': result['width'], 'height': result['height'],
                    'svg_sha256': hashlib.sha256(result['svg'].encode()).hexdigest()}
                print('Mermaid:', key, len(result['nodes']), 'nodes', flush=True)
            browser.close()
        (OUT / 'mermaid_geometry.json').write_text(json.dumps(geometry, indent=2)+'\n')
        spec = importlib.util.spec_from_file_location('gepa_diagrams', ROOT/'scripts/build_gepa_diagrams.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.export_drawio(geometry)
        # XML-native files have editable vertices/edges, not one embedded image.
        doc = ET.parse(OUT / 'drawio/gepa_system_map.drawio')
        assert len(doc.findall('diagram')) == len(graphs)
        receipt['drawio'] = {'pages': len(graphs), 'xml_valid': True,
            'native_shapes_and_edges': True, 'geometry': 'Explicit box positions and orthogonal routes for all six draw.io views',
            'application_rendered': False}
    java, jar = java_binary(), CACHE / 'plantuml-1.2025.10.jar'
    if java and jar.exists():
        receipt['plantuml'] = {}
        for graph in graphs:
            key = graph['id']
            source = OUT / 'plantuml' / f'{key}.puml'
            result = subprocess.run([str(java), '-Djava.awt.headless=true', '-jar', str(jar),
                '-charset', 'UTF-8', '-tsvg', '-failfast2', str(source)], capture_output=True, text=True, timeout=90)
            svg = source.with_suffix('.svg')
            if result.returncode or not svg.exists():
                raise RuntimeError(f'PlantUML {key}: {result.stdout}\n{result.stderr}')
            content = svg.read_text()
            if 'Syntax Error' in content or 'An error has occurred' in content:
                raise RuntimeError(f'PlantUML error image: {key}')
            target = OUT / 'previews' / f'{key}.plantuml.svg'
            target.write_text(content)
            svg.unlink()
            receipt['plantuml'][key] = {'rendered': True,
                'svg_sha256': hashlib.sha256(content.encode()).hexdigest()}
            print('PlantUML:', key, flush=True)
    else:
        receipt['plantuml'] = {'rendered': False, 'reason': 'Local runtime or JAR not available; sources exported.'}
    render_drawio(graphs, receipt)
    receipt['dependencies'] = {'mermaid': '11.12.0', 'plantuml': '1.2025.10',
        'renderer_scope': 'Local files only; HTTP(S) blocked in Chrome rendering.'}
    (OUT / 'render_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
