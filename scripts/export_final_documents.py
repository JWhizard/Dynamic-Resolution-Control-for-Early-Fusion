"""Export audited drafts with portable links, embedded charts and slide PDFs."""
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote, urlparse

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]


def main():
    proof = ROOT / 'results/processed/final_holdout_20261129/validation.json'
    if not json.loads(proof.read_text())['passed']:
        raise ValueError('Final integrity audit must pass before export')
    out = ROOT / 'docs/deliverables'
    draft = out / 'CONFERENCE_PAPER_DRAFT_20261129'
    html = draft.with_suffix('.html')
    subprocess.run([sys.executable, '-m', 'experiments.render_report',
                    '--input', str(draft.with_suffix('.md')),
                    '--output', str(html)], cwd=ROOT, check=True)
    branch = subprocess.check_output(['git', 'branch', '--show-current'],
                                     cwd=ROOT, text=True).strip()
    if not branch:
        raise ValueError('A named branch is needed for portable artifact links')
    base = ('https://github.com/JWhizard/Dynamic-Resolution-Control-for-Early-Fusion/blob/'
            + quote(branch, safe='') + '/')
    soup = BeautifulSoup(html.read_text(), 'html.parser')
    soup.title.string = soup.h1.get_text()
    for anchor in soup.find_all('a', href=True):
        link = urlparse(anchor['href'])
        if link.scheme or link.netloc or not link.path:
            continue
        relative = (out / link.path).resolve().relative_to(ROOT)
        anchor['href'] = base + quote(relative.as_posix(), safe='/')
        if link.fragment:
            anchor['href'] += '#' + link.fragment
    html.write_text(str(soup))
    with tempfile.TemporaryDirectory(prefix='emch585-final-export-') as profile:
        command = ['libreoffice', '-env:UserInstallation=' + Path(profile).as_uri(), '--headless']
        subprocess.run(command + ['--convert-to', 'pdf', '--outdir', str(out), str(html)], check=True)
        subprocess.run(command + ["--infilter=HTML (StarWriter)", '--convert-to',
                                  'docx:Office Open XML Text', '--outdir', str(out), str(html)], check=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts/embed_word_images.py'),
                        str(draft.with_suffix('.docx'))], check=True)
        for name in ['EMCH585_PROGRESS_REVIEW_20261129', 'EMCH585_FINAL_PRESENTATION_20261129']:
            subprocess.run(command + ['--convert-to', 'pdf', '--outdir', str(out),
                                      str(out / (name + '.pptx'))], check=True)
    # HTML also travels independently of this checkout after the office exports.
    soup = BeautifulSoup(html.read_text(), 'html.parser')
    for img in soup.find_all('img'):
        path = Path(urlparse(img['src']).path)
        img['src'] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    html.write_text(str(soup))
    shutil.copy2(ROOT / 'paper/main.pdf', out / 'EMCH585_IEEE_PAPER.pdf')
    for suffix in ['.html', '.pdf', '.docx']:
        if not draft.with_suffix(suffix).is_file():
            raise ValueError('Missing draft export: ' + suffix)
    print('Final draft, embedded Word charts, portable HTML and slide PDFs exported.')


if __name__ == '__main__':
    main()
