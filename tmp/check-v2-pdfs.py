from pathlib import Path
from pypdf import PdfReader
import pypdfium2 as pdfium
from PIL import Image,ImageDraw
out=Path('tmp/pdfs/v2-final');out.mkdir(exist_ok=True,parents=True)
for kind in ['thesis','proposal','spine']:
 p=Path('thesis-template-v2/output/pdf')/(kind+'.pdf');r=PdfReader(p);d=pdfium.PdfDocument(p);tiles=[]
 for i,page in enumerate(r.pages):
  text=page.extract_text() or ''
  assert '?' not in text,(kind,i)
  assert abs(float(page.mediabox.width)-595.276)<1
  assert abs(float(page.mediabox.height)-841.89)<1
  im=d[i].render(scale=1.5).to_pil().convert('RGB');im.save(out/f'{kind}-{i+1:02}.png')
  im.thumbnail((260,370));tile=Image.new('RGB',(280,395),'#eeeeee');tile.paste(im,((280-im.width)//2,5));ImageDraw.Draw(tile).text((10,375),f'{kind} {i+1}',fill='black');tiles.append(tile)
 for s in range(0,len(tiles),12):
  batch=tiles[s:s+12];sheet=Image.new('RGB',(1120,395*((len(batch)+3)//4)),'#ddd')
  for i,im in enumerate(batch):sheet.paste(im,((i%4)*280,(i//4)*395))
  sheet.save(out/f'{kind}-contact-{s//12+1}.png')
 log=p.with_suffix('.log').read_text()
 for err in ['Missing character','Overfull','Underfull','undefined','Warning']:
  if kind == 'spine' and err == 'Warning':
   warnings = [line for line in log.splitlines() if 'Warning' in line]
   assert all(line.startswith('Package caption Warning: Unused ') for line in warnings)
  else:
   assert err not in log,(kind,err)
 print(kind,len(r.pages),'頁；A4／引用／缺字／版面溢出檢查通過')
 if kind!='spine':
  for i,page in enumerate(r.pages):
   t=page.extract_text() or ''
   if t.startswith('目次'):
    print('目次前段:',repr(t[:95]),'實際目次頁碼:',repr(t[-6:]))
  for nm in ['lot','lof']:
   print(nm,p.with_suffix('.'+nm).read_text().count('contentsline'))
check=Path('tmp/thesis-template-v2-check/thesis.pdf');reader=PdfReader(check)
text='\n'.join(p.extract_text() or '' for p in reader.pages[4:])
assert '【寫作提示】' not in text
assert '附錄一' in text and '附錄二' in text
log=check.with_suffix('.log').read_text()
assert 'official/authorization.pdf' in log and 'official/committee.pdf' in log
assert 'Warning' not in log
print('正式 PDF 自動插入、多附錄及隱藏提示檢查通過。')
