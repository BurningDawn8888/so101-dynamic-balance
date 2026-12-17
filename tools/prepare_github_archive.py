"""Prepare a reviewable research snapshot; does not create a commit or upload."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT.parent/'output/github_publish'
REPORT.mkdir(parents=True,exist_ok=True)
workspace=ROOT/'docs/workspace_archive'
workspace.mkdir(parents=True,exist_ok=True)
for p in ROOT.parent.iterdir():
    if p.is_file() and p.suffix.lower() in {'.md','.ps1'}:
        shutil.copy2(p,workspace/p.name)
media=ROOT/'docs/paper_inputs';media.mkdir(parents=True,exist_ok=True)
photos=Path('C:/Users/ted88/.codex/codex-remote-attachments/01a26293-7df2-75e3-92cd-265daefd496f/0BD54A86-AFB5-4ABF-85C3-D0B53FED2427')
for name,dest in [('1-照片-1.jpg','hardware_top.jpg'),('2-照片-2.jpg','hardware_side.jpg')]:
    if (photos/name).exists():shutil.copy2(photos/name,media/dest)
shutil.copy2(ROOT.parent/'play.mp4',media/'play.mp4')
third=[]
for p in sorted((ROOT/'external').iterdir()):
    if (p/'.git').exists():
        def git(*a):return subprocess.check_output(['git','-C',str(p),*a],text=True).strip()
        third.append({'path':str(p.relative_to(ROOT)).replace('\\','/'),'url':git('remote','get-url','origin'),'commit':git('rev-parse','HEAD'),'included':p.name=='SO-ARM100','note':'SO101 simulation subtree, license and README included; generated paddle URDF is a local derivative.' if p.name=='SO-ARM100' else 'Install separately using the upstream instructions.'})
(ROOT/'docs/third_party_snapshot.json').write_text(json.dumps(third,indent=2),encoding='utf-8')
selected=[];excluded=[];findings=[]
secret_patterns=[re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(rb'github_pat_[A-Za-z0-9_]{40,}'),re.compile(rb'AKIA[0-9A-Z]{16}')]
for base,dirs,files in os.walk(ROOT):
    dirs[:]=[d for d in dirs if d not in {'.git','.conda-level1','__pycache__','.pytest_cache','.mypy_cache','node_modules','tmp'} and not d.endswith('.egg-info')]
    for name in files:
        p=Path(base)/name;rel=p.relative_to(ROOT);s=rel.as_posix();reason=None
        if s == 'README_zh.md' or s in {'output/paper_so101_20261216/SO101_dynamic_balance_paper_illustrated_v9.pdf','output/paper_so101_20261216/SO101_dynamic_balance_paper_illustrated_v9.docx','output/paper_so101_20261216/english/SO101_dynamic_balance_paper_English_v9.docx'} or (rel.parent.as_posix() == 'output/paper_so101_20261216' and name.startswith('manuscript') and p.suffix == '.md'):reason='excluded publication language or format'
        elif p.is_symlink():reason='symbolic link'
        elif name.startswith('.env') or p.suffix.lower() in {'.pem','.key','.pfx','.pyc','.tmp','.usd','.usdc'}:reason='local secret/config or regenerable cache'
        elif s.startswith('external/') and not (s.startswith('external/SO-ARM100/Simulation/SO101/') or s in {'external/SO-ARM100/LICENSE','external/SO-ARM100/README.md'}):reason='third-party dependency; pinned separately'
        elif s.startswith('output/paper_so101_20261216/'):
            pp=rel.parts[2:]
            if any(x in {'annotated'} for x in pp) or (name.startswith('frame_') and p.suffix=='.png'):reason='regenerable replay frame'
            elif 'figures' not in pp and p.suffix.lower() in {'.png','.jpg'}:reason='paper layout QA render'
            elif p.suffix.lower() in {'.pdf','.docx'} and not ('v9' in name):reason='superseded paper build'
        if reason:excluded.append({'path':s,'reason':reason});continue
        if p.stat().st_size>=99*1024**2:raise RuntimeError('Oversized file: '+s)
        if p.suffix.lower() in {'.py','.md','.json','.jsonl','.yaml','.yml','.toml','.txt','.ps1','.bat','.ini','.cfg','.xml','.urdf','.log'} or name.startswith('.'):
            data=p.read_bytes()
            if any(pattern.search(data) for pattern in secret_patterns):findings.append(s)
        selected.append({'path':s,'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()})
if findings:
    (REPORT/'credential_findings.json').write_text(json.dumps(findings,indent=2));raise RuntimeError('Credential-like content requires review; filenames only saved to report.')
manifest={'files':len(selected),'bytes':sum(x['bytes'] for x in selected),'excluded_generated_files':len(excluded),'credential_pattern_findings':findings,'entries':selected}
(REPORT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(REPORT/'excluded.json').write_text(json.dumps(excluded,indent=2),encoding='utf-8')
(REPORT/'paths.nul').write_bytes(b'\0'.join(x['path'].encode('utf-8') for x in selected)+b'\0')
print(json.dumps({k:v for k,v in manifest.items() if k!='entries'}))
