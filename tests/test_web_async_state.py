from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from reconframe.server import WEB_ROOT


NODE = shutil.which("node")
SCRIPT = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is required to execute the browser state transitions")


def _function_source(name: str) -> str:
    match = re.search(rf"^(?:async )?function {name}\([^)]*\) \{{\n.*?^\}}", SCRIPT, re.S | re.M)
    assert match, f"{name} not found in app.js"
    return match.group(0)


def _run_node(lines: list[str]) -> dict[str, object]:
    result = subprocess.run(
        [NODE, "-e", "\n".join(lines)], capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@needs_node
def test_photo_intake_requires_two_decoded_images() -> None:
    result = _run_node([
        "const elements={}; const $=id=>elements[id]??={replaceChildren(){},replaceWith(){}};",
        "let auditReady=false; const statusText=String, formatNumber=String, auditStat=()=>{}, definitionList=()=>({}), coverage=()=>{}, distribution=()=>{};",
        _function_source("renderAudit"),
        "const summary={resolutions:[],cameras:[],focal_lengths_mm:[],diagnostics:{}};",
        "const result=[0,1,2].map(decoded_images=>{renderAudit({counts:{decoded_images,decode_failures:0},summary,"
        "camera_groups:[],exact_duplicate_groups:[],warnings:[],images:[],message:'Audit completed'});"
        "return [$('continueSetup').disabled,auditReady,$('auditMessage').textContent];});",
        "process.stdout.write(JSON.stringify({result}));",
    ])
    assert result["result"] == [
        [True, False, "Audit completed Reconstruction requires at least two usable photographs."],
        [True, False, "Audit completed Reconstruction requires at least two usable photographs."],
        [False, True, "Audit completed"],
    ]


@needs_node
def test_late_audit_response_cannot_cross_photo_selection_generation() -> None:
    result = _run_node([
        "(async()=>{",
        "const elements={images:{value:'/photos/A'},auditMessage:{textContent:''}}; const $=id=>elements[id];",
        "let mode='new', auditGeneration=1, automaticAudit={generation:1,source:'/photos/A'}, lastStatus=null;",
        "let auditSignature=null, auditLoading=null, auditReady=false, artifacts=null, rendered=[], problems=[];",
        "const pending=[]; function request(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});pending.push({resolve,reject});return promise;}",
        "function renderAudit(value){rendered.push(value.source_root);auditReady=true;artifacts=value.artifacts;}",
        "function renderAuditProblem(value){problems.push(value);auditReady=false;}",
        _function_source("auditRequestIdentity"),
        _function_source("auditResponseIsCurrent"),
        _function_source("loadAudit"),
        "const counts={discovered_images:36,decoded_images:36};",
        "const statusA={run_directory:null,audit:{available:true,source_root:'/resolved/A',counts}};",
        "const identityA=auditRequestIdentity(statusA,statusA.audit); const loadingA=loadAudit(identityA);",
        "auditGeneration=2; elements.images.value='/photos/B'; automaticAudit={generation:2,source:'/photos/B'}; auditSignature=null; auditReady=false; artifacts=null;",
        "const statusB={run_directory:null,audit:{available:true,source_root:'/resolved/B',counts}};",
        "const identityB=auditRequestIdentity(statusB,statusB.audit); const loadingB=loadAudit(identityB);",
        "pending[0].resolve({source_root:'/resolved/A',counts,artifacts:'A'}); await loadingA;",
        "const afterA={rendered:[...rendered],auditReady,artifacts,auditSignature,auditLoading};",
        "pending[1].resolve({source_root:'/resolved/B',counts,artifacts:'B'}); await loadingB;",
        "const afterB={rendered:[...rendered],auditReady,artifacts,auditSignature,auditLoading};",
        "const reused=await loadAudit(identityB);",
        "process.stdout.write(JSON.stringify({afterA,afterB,reused,requestCount:pending.length,problems:problems.length,identityA:identityA.key,identityB:identityB.key}));",
        "})().catch(error=>{console.error(error);process.exit(1)});",
    ])

    assert result["afterA"] == {
        "rendered": [], "auditReady": False, "artifacts": None,
        "auditSignature": None, "auditLoading": result["identityB"],
    }
    assert result["afterB"] == {
        "rendered": ["/resolved/B"], "auditReady": True, "artifacts": "B",
        "auditSignature": result["identityB"], "auditLoading": None,
    }
    assert result["identityA"] != result["identityB"]
    assert result["reused"] is False
    assert result["requestCount"] == 2
    assert result["problems"] == 0


@needs_node
def test_pending_profile_preview_cannot_seed_the_wrong_custom_baseline() -> None:
    result = _run_node([
        "(async()=>{",
        "let mode='new', selectedPreset='Balanced', currentConfiguration={marker:'initial-quality'}, currentConfigurationPreset='Balanced';",
        "let customWorkingConfiguration=null, customBasePreset=null, customBaseConfiguration=null, configurationValid=true, previewGeneration=0;",
        "let rendered=0; const elements={runPath:{value:'/run'}}; const $=id=>elements[id];",
        "const pending=[]; function request(path,body){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});pending.push({resolve,reject,body});return promise;}",
        "const runtimeConfiguration=()=>({colmap:{executable:null}}); const updateStartAvailability=()=>{};",
        "function customConfiguration(){return structuredClone(currentConfiguration)}",
        "function populateSettings(value){currentConfiguration=structuredClone(value)}",
        "function renderPresets(){rendered+=1}",
        _function_source("preserveCustomConfiguration"),
        _function_source("resolvedConfigurationReady"),
        _function_source("initializeCustomFromPreset"),
        _function_source("applyPreviewConfiguration"),
        "function renderPreview(value){applyPreviewConfiguration(value)}",
        _function_source("preview"),
        _function_source("selectPreset"),
        _function_source("customizeSelectedPreset"),
        _function_source("resetCustomSettings"),
        "const response=(name,marker)=>({preset:{name},requested_configuration:{marker},resolved_configuration:{marker}});",
        "const fastPending=selectPreset('Fast'); const qualityPending=selectPreset('Balanced');",
        "const directBlocked=await selectPreset('Custom'); const customizeBlocked=await customizeSelectedPreset();",
        "pending[0].resolve(response('Fast','fast-late')); await fastPending;",
        "const afterLateFast={selectedPreset,currentConfiguration,currentConfigurationPreset,customBasePreset,customWorkingConfiguration};",
        "pending[1].resolve(response('Balanced','quality-current')); await qualityPending;",
        "const customizeQuality=customizeSelectedPreset(); const qualityBaseline=structuredClone(customBaseConfiguration);",
        "pending[2].resolve(response('Custom','quality-current')); await customizeQuality;",
        "currentConfiguration={marker:'edited-custom'};",
        "const rapidFast=selectPreset('Fast'); const rapidQuality=selectPreset('Balanced'); const restoreCustom=selectPreset('Custom');",
        "pending[3].resolve(response('Fast','fast-obsolete')); pending[4].resolve(response('Balanced','quality-obsolete'));",
        "await rapidFast; await rapidQuality;",
        "pending[5].resolve(response('Custom',pending[5].body.custom_configuration.marker)); await restoreCustom;",
        "const preserved={selectedPreset,currentConfiguration,customWorkingConfiguration,customBasePreset,customBaseConfiguration};",
        "const fastCurrent=selectPreset('Fast'); pending[6].resolve(response('Fast','fast-current')); await fastCurrent;",
        "const customizeFast=customizeSelectedPreset(); const fastBaseline=structuredClone(customBaseConfiguration);",
        "pending[7].resolve(response('Custom','fast-current')); await customizeFast;",
        "currentConfiguration={marker:'invalid-edit'};customWorkingConfiguration={marker:'invalid-edit'};",
        "const reset=resetCustomSettings(); const resetBeforePreview=structuredClone(currentConfiguration);",
        "pending[8].resolve(response('Custom','fast-current')); await reset;",
        "process.stdout.write(JSON.stringify({directBlocked,customizeBlocked,afterLateFast,qualityBaseline,preserved,fastBaseline,resetBeforePreview,afterReset:{selectedPreset,currentConfiguration,currentConfigurationPreset,customBasePreset,customBaseConfiguration},requestCount:pending.length,rendered}));",
        "})().catch(error=>{console.error(error);process.exit(1)});",
    ])

    assert result["directBlocked"] is False
    assert result["customizeBlocked"] is False
    assert result["afterLateFast"] == {
        "selectedPreset": "Balanced",
        "currentConfiguration": {"marker": "initial-quality"},
        "currentConfigurationPreset": "Balanced",
        "customBasePreset": None,
        "customWorkingConfiguration": None,
    }
    assert result["qualityBaseline"] == {"marker": "quality-current"}
    assert result["preserved"] == {
        "selectedPreset": "Custom",
        "currentConfiguration": {"marker": "edited-custom"},
        "customWorkingConfiguration": {"marker": "edited-custom"},
        "customBasePreset": "Balanced",
        "customBaseConfiguration": {"marker": "quality-current"},
    }
    assert result["fastBaseline"] == {"marker": "fast-current"}
    assert result["resetBeforePreview"] == {"marker": "fast-current"}
    assert result["afterReset"] == {
        "selectedPreset": "Custom",
        "currentConfiguration": {"marker": "fast-current"},
        "currentConfigurationPreset": "Custom",
        "customBasePreset": "Fast",
        "customBaseConfiguration": {"marker": "fast-current"},
    }
    assert result["requestCount"] == 9
