#!/usr/bin/env python3
"""Generate an offline, interactive architecture map for the source tree."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".cpp", ".h", ".hpp", ".td", ".py", ".mlir", ".sh", ".cmake"}
SOURCE_NAMES = {"Makefile", "CMakeLists.txt", "pyproject.toml"}
PIPELINE_PASSES = {
    "ValidateTTIR": "lib/Conversion/TritonToAtlasVirtual/ValidateTTIR/ValidateTTIR.cpp",
    "Normalize": "lib/Conversion/TritonToAtlasVirtual/Normalize/Normalize.cpp",
    "ConvertTritonComputeToLinalg": "lib/Conversion/TritonToAtlasVirtual/ConvertTritonComputeToLinalg/ConvertTritonComputeToLinalg.cpp",
    "LegalizeDtypes": "lib/Conversion/TritonToAtlasVirtual/LegalizeDtypes/LegalizeDtypes.cpp",
    "PackBlocks": "lib/Conversion/TritonToAtlasVirtual/LegalizeShapes/PackBlocks.cpp",
    "FoldPackPairs": "lib/Conversion/TritonToAtlasVirtual/LegalizeShapes/FoldPackPairs.cpp",
    "TileGrid": "lib/Conversion/TritonToAtlasVirtual/LegalizeShapes/TileGrid.cpp",
    "AssignSlots": "lib/Conversion/TritonToAtlasVirtual/AssignSlots/AssignSlots.cpp",
    "ConvertTritonToAtlasVirtual": "lib/Conversion/TritonToAtlasVirtual/ConvertTritonToAtlasVirtual/ConvertTritonToAtlasVirtual.cpp",
    "ValidateGluon": "lib/Conversion/TritonToAtlasVirtual/ValidateGluon/ValidateGluon.cpp",
    "LowerGluonLayoutsToTTIR": "lib/Conversion/TritonToAtlasVirtual/LowerGluonLayoutsToTTIR/LowerGluonLayoutsToTTIR.cpp",
}


def tracked_sources() -> list[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        paths = result.stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError):
        paths = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()]
    return sorted(
        path for path in paths
        if path and (Path(path).suffix in SOURCE_SUFFIXES or Path(path).name in SOURCE_NAMES)
        and not path.startswith(("third_party/", "build/"))
    )


def component(path: str) -> str:
    parts = Path(path).parts
    if path == "plugin.cpp":
        return "Plugin entry"
    if parts[0] == "python":
        if len(parts) > 2:
            if parts[2] in {"compiler.py", "driver.py", "inductor.py"}:
                return "Python backend"
            if parts[2] in {"npu.py", "boundary.py"}:
                return "NPU runtime"
        return "Python backend"
    if parts[0] == "lib" and len(parts) > 1:
        if parts[1] == "Conversion":
            if len(parts) > 3:
                return "Compiler / " + parts[3]
            return "Compiler pipeline"
        if parts[1] == "Dialect":
            return "TTAtlas dialect"
        return "Compiler support"
    if parts[0] == "include":
        if "Numerics" in parts:
            return "Numerics specification"
        if "Dialect" in parts:
            return "TTAtlas dialect"
        return "Compiler interfaces"
    if parts[0] == "test":
        return "Tests / " + (parts[1] if len(parts) > 1 else "root")
    if parts[0] == "tools":
        return "Developer tools / " + (parts[1] if len(parts) > 1 else "root")
    if parts[0] == "scripts":
        return "Build scripts"
    if parts[0] == "examples":
        return "Examples"
    return "Project configuration"


def module_name(path: str) -> str:
    value = Path(path).with_suffix("").as_posix()
    if value.startswith("python/"):
        value = value[len("python/"):]
    if value.endswith(".__init__"):
        value = value[:-len(".__init__")]
    return value.replace("/", ".")


def source_graph(paths: list[str]) -> tuple[list[dict], list[dict]]:
    path_set = set(paths)
    module_paths = {module_name(p): p for p in paths if p.endswith(".py")}
    nodes: list[dict] = []
    edges: dict[tuple[str, str, str], dict] = {}
    for path in paths:
        full = ROOT / path
        try:
            text = full.read_text(errors="replace")
        except OSError:
            continue
        nodes.append({
            "id": path,
            "label": Path(path).name,
            "path": path,
            "component": component(path),
            "lines": text.count("\n") + bool(text),
            "bytes": full.stat().st_size,
            "language": Path(path).suffix.lstrip(".") or "config",
            "content": text,
        })

        if path.endswith((".cpp", ".h", ".hpp")):
            for include in re.findall(r'^\s*#\s*include\s+["<]([^">]+)[">]', text, re.M):
                candidates = [include]
                if include.startswith("triton-atlas/"):
                    candidates.append("include/" + include)
                for target in candidates:
                    if target in path_set and target != path:
                        edges[(path, target, "include")] = {"source": path, "target": target, "type": "include"}
                        break
                if include.startswith("Atlas/"):
                    target = "@atlas-mlir"
                    edges[(path, target, "dependency")] = {"source": path, "target": target, "type": "dependency"}
                elif include.startswith("triton/"):
                    target = "@triton"
                    edges[(path, target, "dependency")] = {"source": path, "target": target, "type": "dependency"}

        if path.endswith(".py"):
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            current = module_name(path)
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ""
                    if node.level:
                        package = current.split(".")[:-1]
                        package = package[: max(0, len(package) - node.level + 1)]
                        base = ".".join(package + ([base] if base else []))
                    if node.module is None:
                        names.extend(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
                    else:
                        names.append(base)
                for name in names:
                    target = module_paths.get(name)
                    if target and target != path:
                        edges[(path, target, "import")] = {"source": path, "target": target, "type": "import"}

        if path.endswith("CMakeLists.txt"):
            parent = Path(path).parent.as_posix()
            for target in paths:
                if target.startswith(parent + "/") and target.endswith((".cpp", ".h", ".td")):
                    edges[(path, target, "build")] = {"source": path, "target": target, "type": "build"}

    entrypoints = {
        "pyproject.toml": [
            "python/triton_atlas_backend/__init__.py",
            "python/triton_atlas_backend/compiler.py",
            "python/triton_atlas_backend/inductor.py",
        ],
        "Makefile": ["tools/code_map.py", "scripts/setup.sh", "scripts/build.sh"],
    }
    for source, targets in entrypoints.items():
        if source in path_set:
            for target in targets:
                if target in path_set:
                    edges[(source, target, "build")] = {"source": source, "target": target, "type": "build"}

    # The pipeline is the authoritative ordering of compiler passes; expose those edges directly.
    pipeline = "lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp"
    if pipeline in path_set:
        for pass_path in PIPELINE_PASSES.values():
            if pass_path in path_set:
                edges[(pipeline, pass_path, "pipeline")] = {
                    "source": pipeline, "target": pass_path, "type": "pipeline"
                }

    # Tests are connected to the implementation entry points they exercise.
    test_targets = {
        "from-jit": ["python/triton_atlas_backend/compiler.py", "lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp"],
        "Conversion": ["lib/Conversion/TritonToAtlasVirtual/Pipeline.cpp", "plugin.cpp"],
        "compiler": ["python/triton_atlas_backend/compiler.py", "python/triton_atlas_backend/boundary.py"],
        "numerical": ["python/triton_atlas_backend/npu.py", "python/triton_atlas_backend/boundary.py"],
        "Target": ["include/triton-atlas/Target/Numerics/Numerics.td"],
    }
    for path in paths:
        parts = Path(path).parts
        if len(parts) > 1 and parts[0] == "test":
            for target in test_targets.get(parts[1], []):
                if target in path_set:
                    edges[(path, target, "test")] = {"source": path, "target": target, "type": "test"}

    nodes.extend([
        {"id": "@atlas-mlir", "label": "atlas-mlir", "path": "third_party/atlas-mlir (submodule)",
         "component": "External dependency", "lines": 0, "bytes": 0, "language": "external"},
        {"id": "@triton", "label": "Triton", "path": "pinned Triton wheel/source", "component": "External dependency",
         "lines": 0, "bytes": 0, "language": "external"},
    ])
    return nodes, list(edges.values())


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Triton Atlas · Code Map</title>
<style>
:root{color-scheme:light dark;--bg:#f2f4f7;--panel:#fff;--panel-soft:#f7f8fa;--canvas:#f4f6f8;--line:#e0e5eb;--text:#1b2532;--muted:#718096;--accent:#167f79;--accent-soft:#e5f4f2;--node:#fff;--node-stroke:#bdc9d6;--include:#087f8c;--import:#3e6ee8;--pipeline:#c57d20;--test:#32834e;--build:#7957bf;--dependency:#c15f7b;--code:#111a26;--code-bg:#f7f9fb;--code-line:#edf1f5;--code-number:#98a4b3;--code-key:#7355c8;--code-string:#16805f;--code-comment:#8994a1;--code-number-token:#bb6c18}
@media(prefers-color-scheme:dark){:root{--bg:#11151b;--panel:#191f27;--panel-soft:#202731;--canvas:#131820;--line:#303946;--text:#edf2f7;--muted:#9eabba;--accent:#79d0c6;--accent-soft:#203c3a;--node:#202a35;--node-stroke:#536370;--include:#70c6bd;--import:#72a9e8;--pipeline:#e5a85b;--test:#91c98d;--build:#b49ae8;--dependency:#e29bb5;--code:#e8eef5;--code-bg:#11161d;--code-line:#1a222d;--code-number:#657386;--code-key:#c8a8ff;--code-string:#82d8b1;--code-comment:#78879a;--code-number-token:#f0ba76}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,sans-serif}button,input,select{font:inherit;color:inherit}header{background:var(--panel);border-bottom:1px solid var(--line);padding:13px 20px 11px;position:relative;z-index:2}.topbar,.toolbar{display:flex;align-items:center;gap:14px}.topbar{min-height:35px}.brand{display:flex;align-items:center;gap:11px;flex:1}.brandmark{width:31px;height:31px;border-radius:10px;background:var(--accent-soft);color:var(--accent);display:grid;place-items:center;font-weight:800;font-size:15px}.brand b{font-size:15px;letter-spacing:-.02em}.brand small{display:block;color:var(--muted);font-size:11px;margin-top:1px}.overview{display:flex;gap:7px}.pill{background:var(--panel-soft);border:1px solid var(--line);padding:5px 9px;border-radius:8px;color:var(--muted);font-size:11px;white-space:nowrap}.pill strong{color:var(--text);font-variant-numeric:tabular-nums}.toolbar{margin-top:12px;flex-wrap:wrap}.controls{display:flex;align-items:center;gap:7px;flex:1;min-width:260px}.controls input,.controls select,.controls button{height:34px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 10px}.controls select{min-width:142px}.controls input{flex:1;min-width:130px}.controls button{cursor:pointer;font-weight:600}.controls button:hover,.controls select:hover{border-color:var(--accent)}.filters{display:flex;align-items:center;gap:5px;flex-wrap:wrap}.filters label{display:inline-flex;align-items:center;gap:4px;padding:5px 7px;border:1px solid var(--line);border-radius:7px;background:var(--panel);color:var(--muted);font-size:10px;text-transform:capitalize;cursor:pointer}.filters input{accent-color:var(--accent);margin:0}.layout{height:calc(100vh - 112px);min-height:520px;display:grid;grid-template-columns:minmax(0,1fr) minmax(360px,34vw);background:var(--bg)}.stage{position:relative;min-width:0;overflow:hidden;background:var(--canvas)}.stage canvas{width:100%;height:100%;display:block;touch-action:none}.hint{position:absolute;bottom:13px;left:15px;color:var(--muted);font-size:11px;pointer-events:none;background:color-mix(in srgb,var(--panel) 88%,transparent);padding:6px 9px;border:1px solid var(--line);border-radius:7px}.status{position:absolute;top:13px;left:15px;color:var(--muted);font-size:11px;pointer-events:none;background:var(--panel);border:1px solid var(--line);padding:5px 8px;border-radius:7px}.side{border-left:1px solid var(--line);background:var(--panel);overflow:auto;padding:19px 18px 24px}.selection-head{display:flex;align-items:flex-start;justify-content:space-between;gap:10px}.side h2{font-size:16px;line-height:1.25;margin:0 0 5px;letter-spacing:-.02em}.side .path{color:var(--muted);font:11px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}.kind{color:var(--accent);background:var(--accent-soft);font-size:10px;padding:4px 7px;border-radius:6px;white-space:nowrap}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin:14px 0}.stat{background:var(--panel-soft);border:1px solid var(--line);border-radius:8px;padding:8px}.stat b{display:block;font-size:15px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:10px}.side h3{display:flex;align-items:center;justify-content:space-between;margin:17px 0 7px;font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.09em}.neighbors{display:flex;flex-direction:column;gap:2px;max-height:180px;overflow:auto}.neighbor{border:0;text-align:left;background:transparent;padding:6px 7px;border-radius:6px;cursor:pointer;color:var(--text);text-decoration:none;font-size:11px;overflow-wrap:anywhere}.neighbor:hover,.neighbor.active{background:var(--accent-soft);color:var(--accent)}.neighbor small{display:block;color:var(--muted);font-size:10px}.empty{color:var(--muted);font-size:12px}.source-panel{margin-top:17px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--code-bg)}.source-head{padding:10px 11px 8px;display:flex;align-items:center;justify-content:space-between;gap:8px;background:var(--panel-soft);border-bottom:1px solid var(--line)}.source-head strong{font-size:11px}.source-head span{display:block;color:var(--muted);font-size:10px}.copy{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:5px 8px;font-size:10px;cursor:pointer}.source-tools{display:flex;gap:5px;padding:7px 9px;border-bottom:1px solid var(--line)}.source-tools input{width:100%;min-width:0;border:1px solid var(--line);border-radius:6px;background:var(--panel);padding:5px 7px;font-size:11px}.match-count{color:var(--muted);font-size:10px;white-space:nowrap;align-self:center}.code-scroll{max-height:48vh;min-height:180px;overflow:auto;color:var(--code)}.code-lines{margin:0;padding:5px 0;list-style:none;font:11px/1.55 ui-monospace,SFMono-Regular,Menlo,Monaco,monospace;tab-size:4}.code-lines li{display:grid;grid-template-columns:42px minmax(max-content,1fr);min-height:17px;padding-right:15px}.code-lines li:hover{background:var(--code-line)}.code-lines li.is-match{background:color-mix(in srgb,var(--pipeline) 13%,transparent)}.code-lines li.current-match{background:color-mix(in srgb,var(--pipeline) 28%,transparent)}.line-no{text-align:right;padding-right:10px;color:var(--code-number);user-select:none;border-right:1px solid var(--line);margin-right:10px}.code-lines code{white-space:pre}.tok-key{color:var(--code-key)}.tok-string{color:var(--code-string)}.tok-comment{color:var(--code-comment);font-style:italic}.tok-number{color:var(--code-number-token)}mark{background:#f2cb73;color:#24201a;border-radius:2px}.tip{position:absolute;display:none;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 9px;pointer-events:none;z-index:3;max-width:290px;font-size:11px;box-shadow:0 6px 24px #0002}.tip small{display:block;color:var(--muted)}@media(max-width:850px){.layout{grid-template-columns:1fr;height:auto;min-height:calc(100vh - 150px)}.stage{height:55vh;min-height:380px}.side{border-left:0;border-top:1px solid var(--line);max-height:none}.overview{display:none}.filters{width:100%}.toolbar{align-items:flex-start}.controls{width:100%;flex:none}}
</style></head><body>
<header><div class="topbar"><div class="brand"><div class="brandmark">A</div><div><b>Triton Atlas</b><small>Source architecture explorer</small></div></div><div class="overview"><span class="pill"><strong id="file-count">—</strong> files</span><span class="pill"><strong id="component-count">—</strong> components</span><span class="pill"><strong id="link-count">—</strong> links</span></div></div>
<div class="toolbar"><div class="controls"><select id="level" aria-label="Map detail"><option value="component">Architecture view</option><option value="directory">Directory view</option><option value="file">File view</option></select><input id="search" type="search" placeholder="Search components and files…" aria-label="Search map"><button id="fit">Reset view</button></div><div class="filters" id="filters" aria-label="Connection filters"></div></div></header>
<main class="layout"><section class="stage"><canvas id="map" aria-label="Interactive source dependency map"></canvas><div id="status" class="status"></div><div class="hint">Drag canvas to pan · scroll to zoom · select a node to inspect</div><div id="tip" class="tip"></div></section><aside class="side" id="details"><div class="empty">Choose a node to explore its source and connections.</div></aside></main>
<script>
const DATA=__DATA__;
const canvas=document.getElementById('map'),ctx=canvas.getContext('2d'),side=document.getElementById('details'),tip=document.getElementById('tip');
const palette={include:css('--include'),import:css('--import'),pipeline:css('--pipeline'),test:css('--test'),build:css('--build'),dependency:css('--dependency')};
function css(name){return getComputedStyle(document.documentElement).getPropertyValue(name).trim()}
const filters=Object.keys(palette);let active=new Set(filters),level='component',query='',codeQuery='',selected=null,selectedFile=null,graph=[],positions=new Map(),scale=1,offset={x:0,y:0},drag=null,hover=null,codeMatches=[],matchIndex=0;
const sourceNodes=DATA.nodes,byId=new Map(sourceNodes.map(n=>[n.id,n]));
document.getElementById('file-count').textContent=sourceNodes.filter(n=>!n.id.startsWith('@')).length;
document.getElementById('component-count').textContent=new Set(sourceNodes.filter(n=>!n.id.startsWith('@')).map(n=>n.component)).size;
document.getElementById('link-count').textContent=DATA.edges.length;
const filterRoot=document.getElementById('filters');for(const f of filters){const label=document.createElement('label');label.innerHTML=`<input type="checkbox" checked data-type="${f}">${f}`;filterRoot.append(label)}
filterRoot.addEventListener('change',e=>{if(e.target.dataset.type){e.target.checked?active.add(e.target.dataset.type):active.delete(e.target.dataset.type);buildGraph()}});
document.getElementById('level').addEventListener('change',e=>{level=e.target.value;selected=null;buildGraph()});
document.getElementById('search').addEventListener('input',e=>{query=e.target.value.trim().toLowerCase();draw()});
document.getElementById('fit').addEventListener('click',fit);
function aggregate(n){if(level==='file')return n.id;if(level==='directory'){if(n.id.startsWith('@'))return n.id;const p=n.path.split('/');return p.length>1?p.slice(0,-1).join('/'):n.path}return n.component}
function buildGraph(){const map=new Map(),edgeMap=new Map();for(const n of sourceNodes){const id=aggregate(n);if(!map.has(id))map.set(id,{id,label:level==='file'?n.label:(id.startsWith('@')?n.label:id.split('/').slice(-2).join('/')),path:level==='file'?n.path:id,component:n.component,files:[],lines:0,bytes:0,external:id.startsWith('@')});const x=map.get(id);x.files.push(n);x.lines+=n.lines;x.bytes+=n.bytes}for(const e of DATA.edges){if(!active.has(e.type))continue;const a=aggregate(byId.get(e.source)||{id:e.source,path:e.source,component:e.source}),b=aggregate(byId.get(e.target)||{id:e.target,path:e.target,component:e.target});if(a===b)continue;const k=[a,b,e.type].join('|');if(!edgeMap.has(k))edgeMap.set(k,{source:a,target:b,type:e.type,count:0});edgeMap.get(k).count++}graph=[...map.values()];graph.forEach(n=>n.degree=0);const gm=new Map(graph.map(n=>[n.id,n]));const edges=[...edgeMap.values()].filter(e=>gm.has(e.source)&&gm.has(e.target));for(const e of edges){gm.get(e.source).degree++;gm.get(e.target).degree++}graph.forEach(n=>{n.radius=Math.max(n.external?13:9,Math.min(29,9+Math.sqrt(n.lines/40)+Math.sqrt(n.degree)*1.8))});DATA.viewEdges=edges;initialize();renderDetails()}
function initialize(){const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;const old=positions;positions=new Map();graph.forEach((n,i)=>{const p=old.get(n.id),angle=i*2.399963229728653,radius=24*Math.sqrt(i+1);positions.set(n.id,p||{x:w*.5+Math.cos(angle)*radius,y:h*.5+Math.sin(angle)*radius,vx:0,vy:0})});for(let iter=0;iter<90;iter++){for(let i=0;i<graph.length;i++){const a=graph[i],pa=positions.get(a.id);for(let j=i+1;j<graph.length;j++){const b=graph[j],pb=positions.get(b.id),dx=pa.x-pb.x,dy=pa.y-pb.y,d2=dx*dx+dy*dy+30,force=850/d2;pa.vx+=dx/Math.sqrt(d2)*force;pa.vy+=dy/Math.sqrt(d2)*force;pb.vx-=dx/Math.sqrt(d2)*force;pb.vy-=dy/Math.sqrt(d2)*force}}for(const e of DATA.viewEdges){const a=positions.get(e.source),b=positions.get(e.target);if(!a||!b)continue;const dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1,force=(d-145)*.004;a.vx+=dx/d*force;a.vy+=dy/d*force;b.vx-=dx/d*force;b.vy-=dy/d*force}for(const n of graph){const p=positions.get(n.id);p.vx+=(w/2-p.x)*.0008;p.vy+=(h/2-p.y)*.0008;p.x=Math.max(40,Math.min(w-40,p.x+p.vx));p.y=Math.max(40,Math.min(h-40,p.y+p.vy));p.vx*=.55;p.vy*=.55}}fit();document.getElementById('status').textContent=`${graph.length} nodes · ${DATA.viewEdges.length} connections`}
function fit(){if(!graph.length)return;const w=canvas.clientWidth,h=canvas.clientHeight,ps=graph.map(n=>positions.get(n.id)).filter(Boolean),xs=ps.map(p=>p.x),ys=ps.map(p=>p.y),minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);scale=Math.min((w-100)/(maxX-minX+50),(h-100)/(maxY-minY+50),1.3);offset.x=w/2-(minX+maxX)/2*scale;offset.y=h/2-(minY+maxY)/2*scale;draw()}
function screen(p){return{x:p.x*scale+offset.x,y:p.y*scale+offset.y}}
function draw(){const dpr=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;if(canvas.width!==w*dpr||canvas.height!==h*dpr){canvas.width=w*dpr;canvas.height=h*dpr}ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);ctx.fillStyle=css('--canvas');ctx.fillRect(0,0,w,h);const visible=new Set(graph.filter(n=>!query||`${n.label} ${n.path} ${n.component} ${n.files.map(f=>f.path).join(' ')}`.toLowerCase().includes(query)).map(n=>n.id));for(const e of DATA.viewEdges){const a=positions.get(e.source),b=positions.get(e.target);if(!a||!b)continue;const p=screen(a),q=screen(b),dim=visible.has(e.source)&&visible.has(e.target);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.strokeStyle=palette[e.type]+(dim?'aa':'18');ctx.lineWidth=(e.type==='pipeline'?2:1)*Math.min(1.4,scale);ctx.stroke()}for(const n of graph){const pos=positions.get(n.id);if(!pos)continue;const p=screen(pos),isSelected=selected===n.id,isHover=hover===n.id,match=visible.has(n.id),r=n.radius*Math.min(1.3,Math.max(.55,scale));ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);ctx.fillStyle=n.external?css('--dependency'):isSelected?css('--accent'):css('--node');ctx.fill();ctx.strokeStyle=n.external?palette.dependency:isSelected?css('--accent'):css('--node-stroke');ctx.lineWidth=isSelected||isHover?2.5:1;ctx.stroke();ctx.font=`${isSelected||isHover?'600 ':''}${Math.max(10,Math.min(13,12*scale))}px ui-sans-serif,system-ui`;ctx.textAlign='center';ctx.textBaseline='top';ctx.fillStyle=match?css('--text'):css('--muted');ctx.fillText(n.label,p.x,p.y+r+4,Math.max(60,220*scale))}}
function hit(x,y){let best=null,dist=Infinity;for(const n of graph){const p=screen(positions.get(n.id)),d=Math.hypot(x-p.x,y-p.y);if(d<n.radius*Math.min(1.3,Math.max(.55,scale))+5&&d<dist){best=n;dist=d}}return best}
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);const n=hit(e.offsetX,e.offsetY);if(n){selected=n.id;const item=graph.find(x=>x.id===n.id);selectedFile=level==='file'?item.files[0]?.id:(item.files.some(f=>f.id===selectedFile)?selectedFile:item.files[0]?.id);renderDetails();draw()}else drag={x:e.clientX,y:e.clientY,ox:offset.x,oy:offset.y}});canvas.addEventListener('pointermove',e=>{const n=hit(e.offsetX,e.offsetY);hover=n?.id||null;if(drag){offset.x=drag.ox+e.clientX-drag.x;offset.y=drag.oy+e.clientY-drag.y}tip.style.display=n?'block':'none';if(n){tip.innerHTML=`${esc(n.label)}<small>${esc(n.path)}</small>`;tip.style.left=Math.min(e.offsetX+12,canvas.clientWidth-300)+'px';tip.style.top=Math.min(e.offsetY+12,canvas.clientHeight-60)+'px'}draw()});canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('wheel',e=>{e.preventDefault();const factor=e.deltaY<0?1.12:.89,wx=(e.offsetX-offset.x)/scale,wy=(e.offsetY-offset.y)/scale;scale=Math.max(.15,Math.min(4,scale*factor));offset.x=e.offsetX-wx*scale;offset.y=e.offsetY-wy*scale;draw()},{passive:false});
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function human(n){if(n>1e6)return(n/1e6).toFixed(1)+' MB';if(n>1e3)return(n/1e3).toFixed(1)+' KB';return n+' B'}
function tokenized(line){let safe=esc(line);return safe.replace(/("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\/\/.*|\b(?:class|struct|def|async|return|if|else|elif|for|while|switch|case|public|private|protected|namespace|using|import|from|include|static|const|constexpr|template|typename|auto|void|int|bool|true|false|None|nullptr|pass|raise|try|except|with|as|yield|lambda|classof)\b|\b\d+(?:\.\d+)?\b)/g,token=>{let kind=/^("|')/.test(token)?'string':token.startsWith('//')?'comment':/^\d/.test(token)?'number':'key';return `<span class="tok-${kind}">${token}</span>`})}
function codeLine(line,index){const rendered=tokenized(line),matched=codeQuery&&line.toLowerCase().includes(codeQuery.toLowerCase());return `<li id="code-line-${index+1}" class="${matched?'is-match':''}"><span class="line-no">${index+1}</span><code>${rendered||' '}</code></li>`}
function renderSource(){const file=sourceNodes.find(f=>f.id===selectedFile);const pane=document.getElementById('source-body');if(!pane)return;if(!file||typeof file.content!=='string'){pane.innerHTML='<div class="empty">External dependency · source is maintained outside this repository.</div>';return}const lines=file.content.split('\n');codeMatches=codeQuery?lines.map((line,i)=>line.toLowerCase().includes(codeQuery.toLowerCase())?i+1:null).filter(Boolean):[];if(matchIndex>=codeMatches.length)matchIndex=0;pane.innerHTML=`<div class="source-head"><div><strong>${esc(file.path)}</strong><span>${file.language.toUpperCase()} · ${lines.length.toLocaleString()} lines · ${human(file.bytes)}</span></div><button class="copy" id="copy-source">Copy</button></div><div class="source-tools"><input id="code-search" value="${esc(codeQuery)}" placeholder="Find in this file…" aria-label="Search source code"><span class="match-count">${codeMatches.length?`${matchIndex+1} / ${codeMatches.length}`:'0 matches'}</span></div><div class="code-scroll" id="code-scroll"><ol class="code-lines">${lines.map(codeLine).join('')}</ol></div>`;const input=document.getElementById('code-search');input.addEventListener('input',()=>{codeQuery=input.value;matchIndex=0;renderSource();document.getElementById('code-search').focus();const el=document.getElementById('code-search');el.setSelectionRange(codeQuery.length,codeQuery.length)});input.addEventListener('keydown',e=>{if(e.key==='Enter'&&codeMatches.length){matchIndex=(matchIndex+(e.shiftKey?-1:1)+codeMatches.length)%codeMatches.length;renderSource();const el=document.getElementById('code-search');el.focus();el.setSelectionRange(codeQuery.length,codeQuery.length)}});document.getElementById('copy-source').addEventListener('click',async e=>{try{await navigator.clipboard.writeText(file.content);e.currentTarget.textContent='Copied'}catch(_){const area=document.createElement('textarea');area.value=file.content;document.body.append(area);area.select();document.execCommand('copy');area.remove();e.currentTarget.textContent='Copied'}});if(codeMatches.length){const line=document.getElementById(`code-line-${codeMatches[matchIndex]}`);line?.classList.add('current-match');line?.scrollIntoView({block:'center'})}}
function renderDetails(){const n=graph.find(x=>x.id===selected);if(!n){side.innerHTML='<div class="empty">Choose a node to explore its source and connections.</div>';return}const inc=DATA.viewEdges.filter(e=>e.target===n.id),out=DATA.viewEdges.filter(e=>e.source===n.id),neighbors=[...new Map([...inc.map(e=>[e.source,{id:e.source,type:e.type,direction:'in'}]),...out.map(e=>[e.target,{id:e.target,type:e.type,direction:'out'}])]).values()];if(!n.files.some(f=>f.id===selectedFile))selectedFile=n.files[0]?.id;side.innerHTML=`<div class="selection-head"><div><h2>${esc(n.label)}</h2><div class="path">${esc(n.path)}</div></div><span class="kind">${n.external?'dependency':level}</span></div><div class="stats"><div class="stat"><b>${n.files.length}</b><span>files</span></div><div class="stat"><b>${n.lines.toLocaleString()}</b><span>lines</span></div><div class="stat"><b>${human(n.bytes)}</b><span>size</span></div><div class="stat"><b>${n.degree}</b><span>links</span></div></div><h3>Connected components</h3><div class="neighbors">${neighbors.length?neighbors.map(x=>`<button class="neighbor" data-id="${esc(x.id)}">${esc(graph.find(y=>y.id===x.id)?.label||x.id)}<small>${x.direction} · ${esc(x.type)}</small></button>`).join(''):'<span class="empty">No connections with the current filters.</span>'}</div><h3><span>Files in component</span><span>${n.files.length}</span></h3><div class="neighbors">${n.files.slice(0,100).map(f=>`<button class="neighbor ${f.id===selectedFile?'active':''}" data-file="${esc(f.id)}">${esc(f.path)}<small>${f.lines.toLocaleString()} lines · ${human(f.bytes)}</small></button>`).join('')}${n.files.length>100?`<span class="empty">and ${n.files.length-100} more files</span>`:''}</div><section class="source-panel" id="source-body"></section>`;side.querySelectorAll('[data-id]').forEach(b=>b.addEventListener('click',()=>{selected=b.dataset.id;const target=graph.find(x=>x.id===selected);selectedFile=target?.files[0]?.id||null;renderDetails();draw()}));side.querySelectorAll('[data-file]').forEach(b=>b.addEventListener('click',()=>{selectedFile=b.dataset.file;renderDetails()}));renderSource()}
new ResizeObserver(()=>initialize()).observe(canvas);buildGraph();
</script></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an offline interactive map of source components and dependencies.")
    parser.add_argument("--output", type=Path, default=Path("build/code-map.html"), help="HTML output path (default: build/code-map.html)")
    args = parser.parse_args()
    paths = tracked_sources()
    nodes, edges = source_graph(paths)
    data = json.dumps({"root": ROOT.as_uri(), "nodes": nodes, "edges": edges}, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__DATA__", data))
    components = Counter(n["component"] for n in nodes if not n["id"].startswith("@"))
    print(f"Wrote {output} · {len(nodes)} nodes · {len(edges)} links · {len(components)} components")


if __name__ == "__main__":
    main()
