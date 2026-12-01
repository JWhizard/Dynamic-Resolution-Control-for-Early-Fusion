"""Convert local linked Word images into embedded package media."""
import argparse
from pathlib import Path
from urllib.parse import urlparse,unquote
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as ET


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('document',type=Path);a=p.parse_args()
    ns='http://schemas.openxmlformats.org/package/2006/relationships'
    wordns='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    with ZipFile(a.document) as z:files={n:z.read(n) for n in z.namelist()}
    rels=ET.fromstring(files['word/_rels/document.xml.rels'])
    doc=ET.fromstring(files['word/document.xml']);embedded=[]
    content=ET.fromstring(files['[Content_Types].xml'])
    ct='http://schemas.openxmlformats.org/package/2006/content-types'
    for rel in rels:
        if not rel.get('Type','').endswith('/image') or rel.get('TargetMode')!='External':continue
        target=rel.get('Target');url=urlparse(target)
        path=Path(unquote(url.path)) if url.scheme=='file' else (a.document.parent/unquote(target)).resolve()
        if not path.is_file():raise ValueError('Missing image: '+str(path))
        name='embedded_'+path.name;files['word/media/'+name]=path.read_bytes()
        rel.set('Target','media/'+name);rel.attrib.pop('TargetMode',None)
        for node in doc.iter():
            if node.get('{'+wordns+'}link')==rel.get('Id'):
                node.attrib.pop('{'+wordns+'}link');node.set('{'+wordns+'}embed',rel.get('Id'))
        ext=path.suffix.lstrip('.')
        if not any(x.get('Extension')==ext for x in content):ET.SubElement(content,'{'+ct+'}Default',Extension=ext,ContentType='image/'+('jpeg' if ext in ['jpg','jpeg'] else ext))
        embedded.append(name)
    files['word/_rels/document.xml.rels']=ET.tostring(rels,encoding='utf-8',xml_declaration=True)
    files['word/document.xml']=ET.tostring(doc,encoding='utf-8',xml_declaration=True)
    files['[Content_Types].xml']=ET.tostring(content,encoding='utf-8',xml_declaration=True)
    temporary=a.document.with_suffix('.embedded.docx')
    with ZipFile(temporary,'w',ZIP_DEFLATED) as z:
        for name,value in files.items():z.writestr(name,value)
    temporary.replace(a.document)
    with ZipFile(a.document) as z:
        media=[n for n in z.namelist() if n.startswith('word/media/')]
        if not media:raise ValueError('No embedded Word chart')
    print('Word media:',media,'new embeddings:',embedded)


if __name__=='__main__':main()
