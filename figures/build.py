"""Regenerate all ten manuscript figures from the archived designs and per-layout results."""
from pathlib import Path
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
root=Path(__file__).resolve().parents[1]
sys.path.insert(1,str(root/'stage16/code'))
from pypdf import PdfReader
import deployment,interior,plots,links,pulse,contrasts
def main():
    out=root/'generated'
    out.mkdir(exist_ok=True)
    for fn in [deployment.build, interior.interior, plots.theory, links.link_diagram, plots.coherent, pulse.response, contrasts.build]:fn()
    for i,name in enumerate('deployment interior pool_loss phase_links delay_loss memory_risk coherence carry contrasts18 lag_gap'.split(),1):
        p=out/(name+'.pdf')
        doc=PdfReader(p)
        assert len(doc.pages)==1 and len(doc.pages[0].extract_text().strip())>12
        for font in doc.pages[0]['/Resources']['/Font'].values():
            assert '/FontFile2' in font.get_object()['/FontDescriptor']
        print('Fig.',i,p.name)
if __name__=='__main__':main()

