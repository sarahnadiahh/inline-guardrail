"""Create matching vector PDF, editable PowerPoint and PNG A0 poster draft."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'.local-share/poster-tools'))
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Mm, Pt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

OUT=ROOT/'presentation'/os.environ.get('POSTER_OUTPUT_NAME','poster_a0_english')
OUT.mkdir(parents=True,exist_ok=True)
WIDTH,HEIGHT=841,1189
SCALE=1400/WIDTH
MM=72/25.4
FONT=Path('C:/Windows/Fonts/arial.ttf')
BOLD=Path('C:/Windows/Fonts/arialbd.ttf')
pdfmetrics.registerFont(TTFont('Poster',str(FONT)))
pdfmetrics.registerFont(TTFont('PosterBold',str(BOLD)))
NAVY='#102F38'; TEAL='#196B60'; INK='#16343C'; MUTED='#526A70'
BG='#F2F5F2'; WHITE='#FFFFFF'; LINE='#D6E1DC'; PALE='#E3EEE6'; RED='#AD493C'
prs=Presentation();prs.slide_width=Mm(WIDTH);prs.slide_height=Mm(HEIGHT)
slide=prs.slides.add_slide(prs.slide_layouts[6])
pdf=canvas.Canvas(str(OUT/'inline_guardrail_A0_portrait.pdf'),pagesize=(WIDTH*MM,HEIGHT*MM))
pdf.setTitle('Inline Guardrail — A0 Portrait Research Poster Draft')
preview=Image.new('RGB',(round(WIDTH*SCALE),round(HEIGHT*SCALE)),BG)
draw=ImageDraw.Draw(preview)
records=[]


def placed_image(path,x,y,w,h):
    """Place an unchanged supplied figure, preserving its aspect ratio."""
    path=Path(path)
    with Image.open(path) as source:
        factor=min(w/source.width,h/source.height)
        ww,hh=source.width*factor,source.height*factor
        xx,yy=x+(w-ww)/2,y+(h-hh)/2
        pdf.drawImage(str(path),xx*MM,(HEIGHT-yy-hh)*MM,ww*MM,hh*MM,mask='auto')
        slide.shapes.add_picture(str(path),Mm(xx),Mm(yy),width=Mm(ww),height=Mm(hh))
        thumb=source.convert('RGB').resize((round(ww*SCALE),round(hh*SCALE)),Image.Resampling.LANCZOS)
        preview.paste(thumb,(round(xx*SCALE),round(yy*SCALE)))


def rgb(color):return RGBColor.from_string(color.lstrip('#'))


def rect(x,y,w,h,fill,line=None,radius=0):
    assert x>=0 and y>=0 and x+w<=WIDTH+.01 and y+h<=HEIGHT+.01
    pdf.setFillColor(HexColor(fill));pdf.setStrokeColor(HexColor(line or fill))
    pdf.roundRect(x*MM,(HEIGHT-y-h)*MM,w*MM,h*MM,radius*MM,fill=1,stroke=bool(line))
    kind=MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape=slide.shapes.add_shape(kind,Mm(x),Mm(y),Mm(w),Mm(h))
    if radius:
        shape.adjustments[0]=.08
    shape.fill.solid();shape.fill.fore_color.rgb=rgb(fill)
    shape.line.color.rgb=rgb(line or fill)
    shape.line.width=Pt(.7 if line else 0)
    draw.rounded_rectangle([round(x*SCALE),round(y*SCALE),round((x+w)*SCALE),round((y+h)*SCALE)],radius=round(radius*SCALE),fill=fill,outline=line)


def text(x,y,w,value,size=26,bold=False,color=INK,max_h=None,align='left'):
    font='PosterBold' if bold else 'Poster'
    lines=[]
    for para in value.split('\n'):
        if not para:lines.append('');continue
        current=''
        for word in para.split():
            attempt=(current+' '+word).strip()
            if current and pdfmetrics.stringWidth(attempt,font,size)>w*MM:
                lines.append(current);current=word
            else:current=attempt
        lines.append(current)
    step=size*1.24/MM
    height=len(lines)*step
    if max_h is not None and height>max_h:
        raise ValueError(f'Text overflows box: {value[:65]} ({height:.1f}>{max_h})')
    if y+height>HEIGHT:raise ValueError('Text outside page')
    for index,line in enumerate(lines):
        yy=y+index*step
        width=pdfmetrics.stringWidth(line,font,size)/MM
        xx=x+(w-width)/2 if align=='center' else x
        pdf.setFillColor(HexColor(color));pdf.setFont(font,size)
        pdf.drawString(xx*MM,(HEIGHT-yy)*MM-size*.92,line)
        box=slide.shapes.add_textbox(Mm(xx),Mm(yy),Mm(w if align=='left' else width+1),Mm(step*1.15))
        frame=box.text_frame;frame.clear();frame.word_wrap=False
        frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0
        paragraph=frame.paragraphs[0];paragraph.space_before=paragraph.space_after=Pt(0)
        run=paragraph.add_run();run.text=line;run.font.name='Arial';run.font.size=Pt(size)
        run.font.bold=bold;run.font.color.rgb=rgb(color)
        pf=ImageFont.truetype(str(BOLD if bold else FONT),max(1,round(size/MM*SCALE)))
        draw.text((round(xx*SCALE),round(yy*SCALE)),line,font=pf,fill=color)
    records.append({'text':value,'x_mm':x,'y_mm':y,'width_mm':w,'height_mm':height,'font_pt':size})
    return y+height


def card(x,y,w,h,number,title):
    rect(x,y,w,h,WHITE,LINE,5)
    text(x+15,y+13,w-30,number.upper(),18,True,TEAL,max_h=12)
    text(x+15,y+27,w-30,title,32,True,max_h=23)


def bullet(x,y,w,value,size=25):
    text(x,y,5,'•',size,True,TEAL)
    return text(x+10,y,w-10,value,size,max_h=50)+5


