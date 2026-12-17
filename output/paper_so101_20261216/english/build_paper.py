from pathlib import Path
import re,json,subprocess,sys,hashlib
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from PIL import Image as PILImage

OUT=Path(__file__).parent
raw=(OUT/'manuscript.md').read_text(encoding='utf-8')
refs=dict(re.findall(r'^\[(S\d+)\] (.+)$',raw,re.M))
doc=Document();sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
    st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(12);st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Times New Roman')
    st.paragraph_format.line_spacing=1.1;st.paragraph_format.space_after=Pt(6)
for name,size in [('Title',19),('Heading 1',15),('Heading 2',13),('Heading 3',12)]:
    doc.styles[name].font.size=Pt(size);doc.styles[name].paragraph_format.keep_with_next=True
    doc.styles[name].paragraph_format.space_before=Pt(12)
doc.styles['Caption'].font.size=Pt(10)
footer=sec.footer.paragraphs[0];footer.alignment=1
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');footer._p.append(f)
doc.core_properties.title='Sim-to-Real Dynamic Ball Balancing on a Tray Driven by a Low-Cost Robotic Arm'
doc.core_properties.subject='Assembly verification, response identification, and learned waiting'
doc.core_properties.author='';doc.core_properties.keywords='SO-101, dynamic balancing, PPO, sim-to-real'

pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/times.ttf'))
pdfmetrics.registerFont(TTFont('CNBold','C:/Windows/Fonts/timesbd.ttf'))
styles={
 'body':ParagraphStyle('body',fontName='CN',fontSize=12,leading=16.5,spaceAfter=7,splitLongWords=True),
 'h1':ParagraphStyle('h1',fontName='CNBold',fontSize=15,leading=21,spaceBefore=15,spaceAfter=9,keepWithNext=True,splitLongWords=True),
 'h2':ParagraphStyle('h2',fontName='CNBold',fontSize=13,leading=18,spaceBefore=10,spaceAfter=7,keepWithNext=True,splitLongWords=True),
 'title':ParagraphStyle('title',fontName='CNBold',fontSize=19,leading=27,spaceAfter=12,splitLongWords=True),
 'caption':ParagraphStyle('caption',fontName='CN',fontSize=10,leading=14,spaceAfter=9,splitLongWords=True),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=9.5,leading=13,splitLongWords=True),
 'ref':ParagraphStyle('ref',fontName='CN',fontSize=10,leading=14,spaceAfter=6,splitLongWords=True)}
story=[];note_ids=[]
def pdftext(s):
    s=escape(s.replace('−','-'))
    return re.sub(r'\[\[(S\d+)\]\]',lambda m:'<super>['+m[1]+']</super>',s)
def runs(p,s):
    for token in re.split(r'(\[\[S\d+\]\])',s):
        p.add_run(token)
        if re.fullmatch(r'\[\[S\d+\]\]',token):note_ids.append(token[2:-2])
def paragraph(s,style='body'):
    p=doc.add_paragraph(style={'body':'Normal','caption':'Caption','ref':'Normal'}[style]);runs(p,s)
    if style=='ref':
        for r in p.runs:r.font.size=Pt(10)
    story.append(Paragraph(pdftext(s),styles[style]))
lines=raw.splitlines();i=0;in_appendix=False
while i<len(lines):
    line=lines[i].strip();i+=1
    if not line:continue
    if line=='---':continue
    if line.startswith('#'):
        level=len(line)-len(line.lstrip('#'));s=line[level:].strip()
        in_appendix=s.startswith('Appendix A') or (in_appendix and s!='References and Internal Evidence')
        if s=='References and Internal Evidence' or s.startswith(('8.5','8.6','9.1','Appendix A')):
            doc.add_page_break();story.append(PageBreak())
        ds='Title' if level==1 else ('Heading 1' if level==2 else 'Heading 2')
        p=doc.add_paragraph(s,style=ds)
        ps='title' if level==1 else ('h1' if level==2 else 'h2')
        story.append(Paragraph(pdftext(s),styles[ps]));continue
    if line.startswith('!['):
        name,caption=line[2:-1].split('|',1);impath=OUT/'figures'/name
        p=doc.add_paragraph();p.paragraph_format.keep_with_next=True;p.add_run().add_picture(str(impath),width=Inches(6.45))
        paragraph(caption,'caption')
        cap=story.pop();w,h=PILImage.open(impath).size
        story.append(KeepTogether([Image(str(impath),width=464,height=464*h/w),cap]));continue
    if line.startswith('|'):
        rows=[line.strip('|').split('|')]
        while i<len(lines) and lines[i].strip().startswith('|'):
            rows.append(lines[i].strip().strip('|').split('|'));i+=1
        rows=[r for r in rows if not all(re.fullmatch(r'[-: ]+',c) for c in r)]
        n=len(rows[0]);widths=([94,374] if n==2 else [468/n]*n)
        if n==4:widths=[112,108,108,140]
        if n==3:widths=[100,174,194]
        if n==5:widths=[38,116,82,144,88]
        if n==6:widths=[70,89,70,80,80,79]
        if rows[0][0].strip()=='Symbol / source term':widths=[110,305,53]
        t=doc.add_table(rows=0,cols=n);t.autofit=False
        for col,w in zip(t.columns,widths):col.width=Inches(w/72)
        for ri,row in enumerate(rows):
            cells=t.add_row().cells
            for ci,(cell,txt) in enumerate(zip(cells,row)):
                cell.width=Inches(widths[ci]/72);p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(4)
                r=p.add_run(txt);r.font.size=Pt(10);r.bold=ri==0
                if ri==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E6EDF1');cell._tc.get_or_add_tcPr().append(sh)
            pr=t.rows[-1]._tr.get_or_add_trPr();ns=OxmlElement('w:cantSplit');pr.append(ns)
            if ri==0:repeat=OxmlElement('w:tblHeader');pr.append(repeat)
        pt=Table([[Paragraph(pdftext(c),styles['cell']) for c in r] for r in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
        pt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6edf1')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#d9d9d9')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        j=i
        while j<len(lines) and not lines[j].strip():j+=1
        if j<len(lines) and re.match(r'^Table \d+\.',lines[j].strip()):
            paragraph(lines[j].strip(),'caption');cap=story.pop()
            story.append(KeepTogether([pt,Spacer(1,5),cap]));i=j+1
            for row in t.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:para.paragraph_format.keep_with_next=True
        else:story.extend([pt,Spacer(1,7)])
        continue
    paragraph(line,'ref' if in_appendix or re.match(r'^\[S\d+\]',line) else ('caption' if re.match(r'^Table \d',line) else 'body'))

docpath=OUT/'SO101_dynamic_balance_paper_English_v9.docx';doc.save(docpath)
helper=Path('C:/Users/ted88/.codex/plugins/cache/openai-primary-runtime/documents/26.1216.10124/skills/documents/scripts/insert_note.py')
for key in note_ids:
    tmp=OUT/'note_tmp.docx'
    subprocess.run([sys.executable,str(helper),str(docpath),'--kind','footnote','--marker','[['+key+']]','--text',refs[key],'--out',str(tmp)],check=True,capture_output=True)
    docpath.write_bytes(tmp.read_bytes())
def page(canvas,document):
    canvas.setFont('CN',9);canvas.setFillColor(colors.HexColor('#777777'));canvas.drawString(72,36,'SO-101 Dynamic Balancing — English Edition');canvas.drawRightString(540,36,str(document.page))
pdfpath=OUT/'SO101_dynamic_balance_paper_English_v9.pdf'
SimpleDocTemplate(str(pdfpath),pagesize=(612,792),rightMargin=72,leftMargin=72,topMargin=60,bottomMargin=60,title=doc.core_properties.title,author='').build(story,onFirstPage=page,onLaterPages=page)
from pypdf import PdfReader
reader=PdfReader(pdfpath)
manifest={'pages':len(reader.pages),'figures':24,'tables':11,'words':len(raw.split()),'footnotes':len(note_ids),'pdf_rendering':'ReportLab from identical manuscript; not a DOCX conversion','sources':[{'path':str(p.relative_to(OUT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [OUT/'manuscript.md',docpath,pdfpath]],'docx_visual_status':'Native editable DOCX with checked footnote structure; bundled LibreOffice unavailable, Word pagination not visually verified.'}
(OUT/'build_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False))


