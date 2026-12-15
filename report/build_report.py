"""Build the D2 final report from the archived tables. Run from any directory.

Requires Python 3.10+, reportlab==4.4.10 and the Windows fonts listed below.
For a different font installation, set D2_FONT_DIR. No network calls or training.
"""
from pathlib import Path
from statistics import mean, median
from collections import Counter
from math import log
import os, json, csv, re, gzip
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'outputs'
FONT = Path(os.environ.get('D2_FONT_DIR','C:/Windows/Fonts'))
for fam,fn in [('Body','calibri'),('Bold','calibrib'),('It','calibrii'),('Book','georgia'),('BookB','georgiab'),('Mono','consola')]:
    fm.registerFont(TTFont(fam,str(FONT / (fn+'.ttf'))))
fm.registerFontFamily('Body',normal='Body',bold='Bold',italic='It',boldItalic='Bold')
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def data(file): return list(rows(OUT / (file+'.csv')))
def avg(rr,col):return mean(float(r[col]) for r in rr)
def filt(rr,**kw):return [r for r in rr if all(r[k]==str(v) for k,v in kw.items())]
def one(rr,**kw):
    a=filt(rr,**kw)
    assert len(a)==1,kw
    return a[0]
def f4(x):return f'{float(x):.4f}'
def pct(x):return f'{float(x)*100:.1f}%'
def num(x):return f'{int(x):,}'
def budget(b):return f'{num(count[b])} ({b}%)'
tf,lm,lg,hy='tfidf','minilm','tfidf_sublinear','tfidf_minilm_l6'
methods=[tf,lm,lg,hy]
names=['TF-IDF','MiniLM-L6','Log TF-IDF','Hybrid']
scores=data('final_evaluation/conditions')
curve=data('final_evaluation/learning_curve')
targets=data('final_evaluation/target_budgets')
cis=data('final_evaluation/paired_bootstrap')
lengths=data('final_evaluation/length_summary')
caps=data('validation_diagnostics/length_bins_mean')
audit=json.loads((OUT/'final_evaluation/evaluation.json').read_text())
lock=json.loads((OUT/'tfidf_validation/lock.json').read_text())
target=lock['target_macro_f1']
assert target==audit['target_macro_f1'] and len(scores)==66
bs=[5,10,25,50,100]
count={b:int(one(curve,method=tf,budget=b)['n_train']) for b in bs}
assert list(count.values())==[481,962,2404,4808,9616]
def cv(m,b,field='macro_f1_mean'):return float(one(curve,method=m,budget=b)[field])
def val(m,b):return avg(filt(data(m+'_validation/conditions'),budget=b,cap=192),'macro_f1')
def first(m,cut=target,strict=False):
    for b in bs:
        vals=[float(r['macro_f1']) for r in filt(scores,method=m,budget=b,cap=192)]
        assert len(vals)==3 and abs(mean(vals)-cv(m,b))<1e-10
        if (min(vals) if strict else mean(vals))>=cut:return b
    return None
assert abs(val(tf,25)-target)<1e-10
assert [first(m) for m in methods]==[100,25,100,10]
assert [first(m,.65) for m in methods]==[100,100,100,25]
assert [first(m,strict=True) for m in methods]==[100,25,100,25]
splits=list(rows(ROOT/'data/prepared/splits.csv'))
def split(k):return filt(splits,split=k)
tests={r['post_id']:int(r['label']) for r in split('test')}
# A constant classifier chooses its label from the training pool alone.
majority,frequency=Counter(int(r['label']) for r in split('train_pool')).most_common(1)[0]
hits=Counter(tests.values())[majority]
assert (majority,frequency,hits)==(10,510,399)
assert all('/rec.sport.hockey/' in r['post_id'] for r in split('train_pool') if int(r['label'])==majority)
naive_accuracy=hits/len(tests)
naive_macro=(2*hits/(len(tests)+hits))/20
def class_scores(m):
    rec={a['post_id']:int(a['y_pred']) for a in rows(OUT/(m+'_test_predictions')/'predictions.csv')
         if (a['cap'],a['budget'],a['seed'])==('192','100','0')}
    assert rec.keys()==tests.keys()
    actual=Counter(tests.values())
    pred=Counter(rec.values())
    tp=Counter(y for k,y in tests.items() if rec[k]==y)
    fs=[2*tp[j]/(actual[j]+pred[j]) for j in range(20)]
    assert abs(mean(fs)-cv(m,100))<1e-10
    return fs
fa,fb=class_scores(tf),class_scores(lm)
gaps=[100*(y-x) for x,y in zip(fa,fb)]
assert sum(g>0 for g in gaps)==12
# Full-pool word coverage diagnostic. Prefix caches are optional for a fresh checkout.
def terms(key):
    with gzip.open(ROOT/f'data/prepared/prefixes_{key}.jsonl.gz','rt',encoding='utf8') as f:
        for row in f:
            yield re.findall(r'(?u)\b\w\w+\b',json.loads(row)['text_192'].lower())
if all((ROOT/f'data/prepared/prefixes_{s}.jsonl.gz').is_file() for s in ['train_pool','validation','test']):
    vocab=Counter(w for post in terms('train_pool') for w in set(post))
    assert (len(vocab),vocab['iisi'],vocab['memory'])==(41127,23,210)
    assert sum(sum(w in vocab for w in set(p)) for s in ['train_pool','validation','test'] for p in terms(s))==1062375
    for k,expected in [('validation',(3998,132958)),('test',(20282,590004))]:
        words=[w for post in terms(k) for w in post]
        assert (sum(x not in vocab for x in words),len(words))==expected
else:print('No local text prefixes. Using previously verified coverage counts.')
# Decimal MB. CSR float64 + int32 columns and offsets, float32 dense cache,
# L6 checkpoint file, float64 logistic regression coefficients and intercepts.
sparse_bytes=1062375*(8+4)+(len(splits)+1)*4
dense_bytes=90868376+len(splits)*384*4
def storage_mb(lex,dense):
    n_features=lex*41127+dense*384
    return (lex*sparse_bytes+dense*dense_bytes+20*(n_features+1)*8)/1e6
sizes=[round(storage_mb(*blocks),1) for blocks in [(1,0),(0,1),(1,1)]]
assert sizes==[19.4,119.9,139.3]
W,H=A4
L=47
R=W-L
U=R-L
ink='#172D3C'
body='#233B48'
soft='#4B6370'
teal='#006E69'
navy='#294963'
ochre='#A05B26'
fog='#F0F4F5'
grid='#CCD9DC'
white='#FFFFFF'
colors=[navy,teal,ochre,'#615087']
pdf=canvas.Canvas(str(HERE/'Team07_D2.pdf'),pagesize=A4,pageCompression=1,invariant=True)
pdf.setTitle('Label efficiency in text classification | Team 07')
pdf.setAuthor('Zhuoyang Xie, Chenkai Ji and Youchen Jiang')
pdf.setSubject('ECE4450J | D2 | Frozen text features on 20 Newsgroups')
def rect(x,y,w,h,color):
    pdf.setFillColor(HexColor(color));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
def line(x,y,x2,y2,col=grid,lw=.58,dash=None):
    pdf.setStrokeColor(HexColor(col));pdf.setLineWidth(lw);pdf.setDash(dash or [])
    pdf.line(x,H-y,x2,H-y2);pdf.setDash([])
def width(s,size,font='Body'): return fm.stringWidth(s,font,size)
def txt(x,y,s,sz=10,font='Body',col=ink,align='left',maxw=None):
    s=str(s);w=width(s,sz,font)
    if maxw and w>maxw+.1:raise ValueError(('WIDTH',page,s,w,maxw))
    if align=='right':x-=w
    elif align=='center':x-=w/2
    if x<0 or x+w>W:raise ValueError(s)
    pdf.setFillColor(HexColor(col));pdf.setFont(font,sz);pdf.drawString(x,H-y,s)
def para(y,s,x=L,w=U,sz=11.4,ld=15.7,col=body,font='Body'):
    style=ParagraphStyle('body',fontName=font,fontSize=sz,leading=ld,textColor=HexColor(col),
                         allowWidows=0,splitLongWords=False,spaceBefore=0,spaceAfter=0)
    p=Paragraph(s,style);_,h=p.wrap(w,800);p.drawOn(pdf,x,H-y-h)
    return y+h
def head(y,s):
    txt(L,y+13,s,14,'BookB',ink,maxw=U)
    return y+21
def caption(y,s):return para(y,s,sz=9.6,ld=12.4,col=soft)
def label(y,n,s):
    txt(L,y+9,n.upper(),9.6,'Bold',teal)
    txt(L+52,y+9,s,10.5,'Bold',ink,maxw=U-52)
    return y+17
def table(y,heads,rr,ww,left=(0,),rh=22,sz=10.6,highlight=(),compact=False):
    assert abs(sum(ww)-100)<.01
    for j,row in enumerate([heads]+rr):
        assert len(row)==len(ww)
        height=rh if j else 21
        if not j:rect(L,y,U,height,fog)
        elif j in highlight:rect(L,y,U,height,'#E8F4F1')
        x=L
        for a,(c,p) in enumerate(zip(row,ww)):
            cw=U*p/100
            isleft=a in left
            size=sz if j else min(9.7,sz)
            font='Bold' if not j or j in highlight or (a==0 and not compact) else 'Body'
            color=(teal if j in highlight else (ink if not j else body))
            txt(x+6 if isleft else x+cw-6,y+height/2+size*.32,c,size,font,color,'left' if isleft else 'right',cw-11)
            x+=cw
        y+=height
        line(L,y,R,y,grid,.45)
    return y
def begin(n,section,title=None):
    global page
    page=n
    pdf.bookmarkPage('p'+str(n))
    pdf.addOutlineEntry(section,'p'+str(n))
    txt(L,37,'ECE4450J     /     D2                                        TEAM 07',9.1,'Bold',teal)
    txt(R,37,section.upper(),9.1,'Bold',soft,'right')
    line(L,49,R,49,teal,1)
    if title:txt(L,91,title,23.5,'BookB',ink,maxw=U)
    return 109
def end(y):
    assert y < 786, (page,y)
    print('Page',page,'last content',round(y,1))
    line(L,796,R,796)
    txt(L,814,'Shanghai Jiao Tong University     /     Introduction to Machine Learning     /     Fall 2026',9,'Body',soft)
    txt(R,814,f'{page:02d}   /   09',9,'Bold',teal,'right')
    pdf.showPage()
def dot(x,y,r,col,inside=white,sw=1.4):
    pdf.setFillColor(HexColor(inside));pdf.setStrokeColor(HexColor(col));pdf.setLineWidth(sw)
    pdf.circle(x,H-y,r,stroke=1,fill=1)
def callout(y,title,copy):
    line(L,y,R,y,teal,1)
    txt(L,y+20,title,12.4,'Bold',teal,maxw=U)
    return para(y+26,copy)


# 1. The question and the pre-specified decision rule
begin(1,'Final report')
txt(L,99,'How many labeled posts does',29,'BookB',ink,maxw=U)
txt(L,135,'a topic classifier need?',29,'BookB',ink)
txt(L,165,'Zhuoyang Xie      /      Chenkai Ji      /      Youchen Jiang',11.8,'Bold',soft)
y=para(189,'On 20 Newsgroups, frozen MiniLM reached our target with <b>2,404 training labels (25%)</b>. A TF-IDF classifier needed <b>9,616 (100%)</b>. That gap amounts to <b>7,212 fewer training labels</b> for the same target.',sz=14,ld=19.5,col=teal)
y=head(y+28,'What counts as a saving?')
y=para(y,'A team routing new posts by topic has to decide how much text to annotate before training its first classifier. We simulated that decision by restricting access to labels for earlier posts, then testing on later posts. This measures how much supervision a model needs on this task. It does not measure the cost of pretraining or the time a person spends labeling a post.')
y=para(y+9,'We fixed the target before scoring the test set. It was the mean validation Macro-F1 of TF-IDF at 2,404 labels (25%), or <b>0.6308</b> after rounding. We counted the first of five measured budgets whose mean test score reached the unrounded target. All methods used the same 1,698 validation labels for tuning.')
y=label(y+21,'Fig. 1','Labels needed at the first qualifying budget, including validation')
def savings(y):
    x=L+88;scale=(U-155)/11314
    rect(x,y+5,11,8,teal);txt(x+16,y+12,'Training labels',9.5,'Bold',teal)
    rect(x+109,y+5,11,8,'#C2D2D7');txt(x+126,y+12,'Validation labels',9.5,'Bold',soft)
    txt(R,y+12,'Total',9.5,'Bold',soft,'right')
    for j,n in enumerate([9616,2404,962]):
        yy=y+24+j*38
        txt(L,yy+15,['TF-IDF','MiniLM-L6','Hybrid'][j],11,'Bold',ink)
        rect(x,yy,n*scale,21,teal)
        rect(x+n*scale,yy,1698*scale,21,'#C2D2D7')
        txt(x+n*scale/2,yy+14,num(n),9.3,'Bold',white,'center')
        txt(x+(n+849)*scale,yy+14,'1,698',9,'Bold',ink,'center')
        txt(R,yy+15,num(n+1698),11.3,'Bold',ink,'right')
    return y+130
y=savings(y)
y=caption(y,'Each bar uses the same scale. The comparison includes training and validation, excluding test labels. The hybrid combines MiniLM and TF-IDF features and was a follow-up to the two planned experiments.')
y=callout(y+21,'Validation reduces the estimated savings','MiniLM saved 75% of training labels. Including validation reduced the saving to <b>63.7%</b>. The hybrid first crossed at 962 training labels (10%), saving <b>90%</b> on training alone and <b>76.5%</b> with validation. Only two of its three runs passed there. If every run had to pass, both MiniLM and the hybrid first qualified at 2,404 (25%).')
y=para(y+10,'Shortening the input also changed the trade-off. With 962 labels (10%), cutting the input from 192 to 48 tokens cost TF-IDF 14.90 F1 points and MiniLM 6.89. The encoder preserved more performance on short inputs, but first-pass encoding made the full CPU workload slower.')
end(y)

# 2. Data audit, representation and protocol
y=begin(2,'Data and methods','One prediction per post')
y=para(y,'We used the public 20 Newsgroups by-date research corpus [1]. Given the body of a newly received English post, the model predicts one of 20 forum topics. The original newsgroup supplies the label. We never used file paths or label fields as features. We used scikit-learn to strip headers, footers and quoted replies. Its filters can leave traces of earlier messages.')
y=label(y+17,'Table 1','Corpus audit after cleaning, before truncation')
stats=[]
for k,title in [('train_pool','Training pool'),('validation','Validation'),('test','Later test')]:
    a=split(k);fr=Counter(r['label'] for r in a)
    stats.append([title,num(len(a)),f'{min(fr.values())} to {max(fr.values())}',str(int(median([int(r['body_tokens']) for r in a]))),num(len(filt(a,empty_body='True'))),pct(sum(int(r['body_tokens'])>192 for r in a)/len(a))])
y=table(y,['Split','Posts','Posts per topic','Median tokens','Empty','Over 192'],stats,[21,12,20,19,12,16])
y=caption(y+6,'The split unit is a post. Median length counts MiniLM subword tokens before special tokens. Empty bodies stay in the evaluation because a deployed system could receive them too.')
y=head(y+18,'A common pool for every method')
y=para(y,'The official split reserves 7,532 of 18,846 posts for testing. We held out 15% of the 11,314 earlier posts for validation, stratified by topic (seed 42). From the remaining 9,616 posts (100%), all methods drew the same samples with fixed topic quotas. Within each seed (0, 1 or 2), every larger sample contains the smaller ones. All three seeds use the same full pool.')
y=para(y+8,'We took the first 192 or 48 subword tokens, excluding special tokens, and matched the original text spans by post ID and text hash. We checked that tokenizing each prefix again recovered the intended token sequence. Both representations received identical text.')
y=head(y+17,'What the classifier sees')
y=para(y,'<b>TF-IDF [2].</b> We fit a lowercase unigram vocabulary on each training subset, keeping stop words. For a term in <i>df</i> of <i>N</i> training posts, its raw count receives weight 1 + ln((N + 1) / (df + 1)). We L2-normalize nonzero rows. This sparse baseline preserves exact identifiers, but it cannot learn weights for words absent from training.')
y=para(y+8,'<b>Frozen MiniLM [3].</b> The six-layer MiniLM encoder [4] represents tokens in context. To form a sentence embedding [5], we average the final hidden states over non-padding positions and L2-normalize the 384-dimensional vector. We reuse these vectors across budgets. Only the classifier learns from our labels.')
y=para(y+8,'<b>Shared classifier [6].</b> Multinomial logistic regression estimates one score per topic. We use L2 regularization and L-BFGS with a 1,000-iteration limit and tolerance 0.0001. For each condition we choose C from 0.1, 1 and 10 on validation Macro-F1, keeping the smaller C on ties.')
y=para(y+8,'<b>Scoring [7].</b> Macro-F1 weights all 20 topics equally. Accuracy weights all posts equally. We locked predictions before joining them to the test labels.')
y=para(y+8,f'<b>Majority baseline.</b> Always predicting hockey, the most common training topic ({frequency} posts), gets {hits} of {len(tests):,} test posts right. That gives {naive_accuracy:.2%} accuracy and {naive_macro:.4f} Macro-F1, with zero F1 on the other 19 topics.')
end(y)

# 3. Learning curves and threshold robustness
y=begin(3,'Experiment 1   /   Label budget','The largest gains came with few labels')
y=para(y,'Does MiniLM’s advantage persist as we add labels? At 192 tokens we compared TF-IDF with MiniLM-L6 across five budgets. Two extensions came from validation tests. Log TF-IDF downweights repetition, and the hybrid combines words and context.')
y=label(y+16,'Fig. 2','Test Macro-F1 across the five training budgets')
def learning(y):
    x0=L+34;x1=R-19;t=y+30;b=t+160
    def xx(n):return x0+(x1-x0)*log(n/481)/log(9616/481)
    def yy(v):return b-(v-.35)/.37*(b-t)
    for k,x in enumerate([x0,x0+88,x0+194,x0+295]):
        line(x,y+8,x+19,y+8,colors[k],1.6,[5,3] if k>=2 else None)
        dot(x+9.5,y+8,2.2,colors[k],colors[k] if k<2 else white,1)
        txt(x+25,y+11,names[k],9.6,'Bold',ink)
    for f in [.35,.40,.45,.50,.55,.60,.65,.70]:
        line(x0,yy(f),x1,yy(f),grid,.42)
        txt(x0-7,yy(f)+3,f'{f:.2f}',9,'Body',soft,'right')
    line(x0,yy(target),x1,yy(target),soft,.85,[2,2])
    line(x0+373,y+8,x0+392,y+8,soft,.85,[2,2])
    txt(x0+398,y+11,f'Target {target:.4f}',9.4,'Bold',soft)
    for bgt in bs:
        x=xx(count[bgt]);txt(x,b+14,num(count[bgt]),9.7,'Bold',ink,'center');txt(x,b+26,f'({bgt}%)',9,'Body',soft,'center')
    for j,m in enumerate(methods):
        prev=None
        for bgt in bs:
            x=xx(count[bgt]);mu=cv(m,bgt);s=cv(m,bgt,'macro_f1_sd');yp=yy(mu)
            if prev:line(*prev,x,yp,colors[j],1.5,[5,3] if j>=2 else None)
            if s:
                line(x,yy(mu-s),x,yy(mu+s),colors[j],.9)
                for k in [-1,1]:line(x-2.5,yy(mu+s*k),x+2.5,yy(mu+s*k),colors[j],.9)
            dot(x,yp,2.3,colors[j],colors[j] if j<2 else white,1.15)
            prev=(x,yp)
    return b+34
y=learning(y)
y=caption(y,'Training labels appear on a log scale. Bars show one sample standard deviation across three seeds. At full budget the three training sets coincide. The zero spread there reflects identical inputs.')
y=label(y+14,'Table 2','Mean test Macro-F1 by budget and accuracy at 100%')
rr=[[names[i]]+[f4(cv(m,b)) for b in bs]+[pct(cv(m,100,'accuracy_mean'))] for i,m in enumerate(methods)]
y=table(y,['Method','5%','10%','25%','50%','100%','Full accuracy'],rr,[21,12,12,12,12,12,19],rh=20,highlight=(4,))
y=para(y+13,'At 481 labels (5%), MiniLM led TF-IDF by <b>19.86 F1 points</b>. At 9,616 (100%), the lead fell to <b>1.39</b>. The respective paired 95% intervals were [19.04, 20.68] and [0.33, 2.45] points. TF-IDF benefited more from additional labels, yet still trailed on the later test posts.')
y=head(y+14,'Does the hybrid reliably cross at 962 labels (10%)?')
y=para(y,'Its three scores were 0.6386, 0.6257 and 0.6351. The mean beat the target by only 0.23 points. A paired 95% interval of [1.42, 2.16] points describes its lead over MiniLM at this budget. That interval does not establish that a new training sample would clear the target.')
y=para(y+7,'A post hoc check at a target of 0.65 moved the hybrid to 2,404 labels (25%). Both primary methods then needed 9,616 (100%). The savings estimate depends on the chosen threshold and the spacing of the measured budgets.')
end(y)


# 4. Input length
y=begin(4,'Experiment 2   /   Input length','Shorter inputs hurt TF-IDF more')
y=para(y,'Would a classifier still work if it could read only the opening lines? We reduced the cap from 192 to 48 subword tokens during training, validation and testing. Each seed used the same 962 labeled posts (10%) at both lengths. We reused the 192-token runs from Experiment 1 and applied the same validation rule to the shorter inputs.')
y=label(y+19,'Fig. 3','Mean test Macro-F1 with short and long inputs')
def paired(y):
    x0=L+88; x1=R-101
    def x(v):return x0+(v-.30)/.35*(x1-x0)
    for k in range(8):
        v=.30+.05*k
        line(x(v),y+21,x(v),y+114,grid,.48)
        txt(x(v),y+128,f'{v:.2f}',8.8,'Body',soft,'center')
    for i,k in enumerate([48,192]):
        xx=x0+i*72
        dot(xx,y+6,3,navy,white if i==0 else navy)
        txt(xx+8,y+9,str(k)+' tokens',9,'Bold',soft)
    txt(R,y+9,'Loss at 48',9.4,'Bold',soft,'right')
    for j,m in enumerate([tf,lm]):
        r=one(lengths,method=m)
        a,b=[float(r['macro_f1_'+str(c)]) for c in (48,192)]
        yy=y+45+49*j
        txt(L,yy+3,names[j],11,'Bold',ink)
        line(x(a),yy,x(b),yy,colors[j],2.2)
        for v,fill in [(a,white),(b,colors[j])]:
            dot(x(v),yy,4,colors[j],fill)
            txt(x(v),yy-10,f4(v),10,'Bold',colors[j],'center')
        txt(R,yy+4,f'{100*(b-a):.2f} pts',12.2,'Bold',colors[j],'right')
    return y+137
y=paired(y)
y=caption(y,'Each line compares two fitted models on the same 7,532 test posts. The loss equals the score at 192 tokens minus the score at 48. One F1 point denotes 0.01 on the Macro-F1 scale.')
y=para(y+12,'The shorter cap removed text from <b>5,946 of 7,532</b> test posts (78.9%). TF-IDF lost 14.90 points, more than twice MiniLM’s 6.89. The paired 95% intervals were [14.13, 15.66] and [6.22, 7.58] points. With fewer words available, the sparse model loses potential cues entirely. The contextual encoder also suffered, even though its decline was smaller.')
y=label(y+17,'Table 3','Validation accuracy by original body length at the 10% budget')
rr=[]
for key,k in [('empty','Empty'),('1-48','1 to 48'),('49-192','49 to 192'),('>192','Over 192')]:
    group=[one(caps,length_bin=key,method=m) for m in [tf,lm]]
    rr.append([k,num(float(group[0]['n_posts']))]+[pct(a['accuracy_'+c]) for a in group for c in ['48','192']])
y=table(y,['Tokens','Posts','TF-IDF 48','TF-IDF 192','L6 48','L6 192'],rr,[20,12,17,18,16,17],rh=20,highlight=(4,))
y=caption(y+6,'Each column averages accuracy across three seeds. The same validation posts belong to each row under both caps. The length bins describe the untruncated text.')
y=head(y+16,'Why did predictions change even on short posts?')
y=para(y,'For posts of 1 to 48 tokens, TF-IDF accuracy rose from 32.2% to 37.6% despite identical evaluation text. Longer training prefixes changed the features and fitted weights. To measure truncation at inference alone, we would train once and give that fixed model both versions.')
y=para(y+9,'<b>Two test cases, seed 0.</b> On post 38819, both models predicted electronics at 48 tokens and correctly predicted computer graphics at 192. The longer prefix includes “shaders” and “surfaces.” More text could also mislead. On post 103153, MiniLM changed a correct automobile prediction to motorcycles. These paired cases cannot isolate the effect of a single word.')
end(y)

# 5. Diagnostics
y=begin(5,'Validation diagnostics','Which changes improved the models?')
y=para(y,'<b>Extensions to the proposal.</b> We kept both planned experiments, splits and the 0.6308 target. TF-IDF chose the largest C in all 18 conditions (five budgets at 192 tokens plus one at 48, each with three seeds). We tested tuning and feature limits separately. At full budget, 338 validation posts had one correct and one incorrect prediction, suggesting a hybrid. We also tested whether extra layers justified their cost. We locked log TF-IDF and the hybrid for blind scoring on the original grid.')
y=head(y+17,'Would weaker regularization help?')
y=label(y+5,'Table 4','TF-IDF Macro-F1 at 962 labels (10%), averaged over three seeds')
gg=filt(data('regularization_grid_validation/grid_results'),method=tf,budget=10)
cs=[.01,.1,1,10,100,1000]
y=table(y,['Split','0.01','0.1','1','10','100','1,000'],[[title]+[f4(avg([r for r in gg if float(r['C'])==v],k)) for v in cs] for k,title in [('train_macro_f1','Training'),('validation_macro_f1','Validation')]],[22,13,13,13,13,13,13],highlight=(2,))
y=caption(y+6,'The columns give C. Larger values weaken the L2 penalty. At 192 tokens, 2 models × 2 budgets (10% and 100%) × 3 seeds × 6 values of C gave 72 candidate fits.')
cc=data('regularization_grid_validation/conditions')
assert len(cc)==12 and all(float(r['extended_best_C'])==float(r['original_best_C']) for r in cc)
y=para(y+10,'None of the 12 selections changed. At the 10% budget, training F1 stayed near 0.98 while validation F1 fell from 0.5408 to 0.5215 as C rose from 10 to 1,000. The large gap and the failed grid extension gave little reason to expect gains from still weaker regularization.')
y=head(y+17,'Does the representation matter more?')
y=label(y+5,'Table 5','Word-feature ablation at 962 labels (10%), mean validation Macro-F1')
ab=filt(data('tfidf_feature_ablation/conditions'),stage='stage1_10pct')
rr=[]
for key,title in [('baseline','Raw counts'),('sublinear_tf','Log counts'),('bigram','Words + bigrams')]:
    a=filt(ab,variant=key)
    rr.append([title,num(round(avg(a,'vocabulary_size'))),f4(avg(a,'original_val_macro_f1')),f4(avg(a,'extended_val_macro_f1'))])
y=table(y,['Feature choice','Mean vocabulary','Original grid','Wider grid'],rr,[30,25,23,22],highlight=(2,))
y=para(y+10,'Replacing a positive count <i>tf</i> by 1 + ln(<i>tf</i>) limits the influence of repeated words. With the original grid this gained <b>1.52 points</b> without changing the vocabulary. Adding bigrams expanded the vocabulary 5.5-fold and lowered F1. Many word pairs may occur too rarely to learn reliable weights. On the held-out test set, log counts gained 0.74 to 2.29 points over TF-IDF but reached the target at the same budget.')
y=head(y+16,'Depth versus complementary features')
y=para(y,'<b>More layers.</b> Frozen MiniLM-L12 [8] improved validation F1 by 0.09 to 0.45 points across the five budgets. First-pass encoding of the same 11,314 training and validation posts took 529.1 seconds versus 307.9 for L6. We retained L6 and made no test claim for L12.')
y=para(y+8,'<b>Removing features.</b> We selected C by three-fold stratified cross-validation within the training set, leaving validation for evaluation. At full budget, the hybrid scored 0.7611 on validation. Removing word features cost 4.95 points. Removing MiniLM cost 2.89.')
end(y)

# 6. Paired errors and the time split
y=begin(6,'Error analysis','When words and context disagree')
y=para(y,'At 9,616 training labels (100%), TF-IDF and MiniLM were both correct on 1,072 validation posts and both wrong on 288. On the remaining <b>338</b>, TF-IDF alone got 183 right and MiniLM alone got 155 right. Could a single classifier use both kinds of evidence?')
y=para(y+8,'For each post ID we placed a normalized 384-dimensional MiniLM vector beside the 41,127 TF-IDF features. The columns represent different information about the same row, so they need not have equal dimensions. One logistic model learned coefficients for all 41,511 features. Relative to MiniLM, this hybrid fixed 123 validation errors and introduced 46, a net gain of 77 correct posts.')
y=label(y+17,'Table 6','Two validation cases at full budget, seed 0, 192 tokens')
y=table(y,['Post','True topic','TF-IDF','MiniLM-L6','Hybrid'],[
    ['51676','Mac hardware','Mac hardware','PC hardware','Mac hardware'],
    ['83561','Other religion','Christianity','Other religion','Christianity']],[12,23,22,21,22],left=(0,1,2,3,4),rh=23)
y=para(y+12,'<b>A helpful word.</b> Post 51676 asks about a memory upgrade for a Mac IIsi. “IIsi” appears in just 23 training posts, versus 210 for “memory.” In the fitted hybrid, the MiniLM features and intercept gave a Mac minus PC score of <b>−0.064</b>. Adding the word features brought it to <b>+0.013</b>. “IIsi” contributed +0.400, which other words almost canceled.')
y=para(y+8,'<b>A misleading word.</b> For post 83561, adding word features changed the score difference between other religion and Christianity from <b>+0.969</b> to <b>−0.813</b>, reversing the prediction. The word “sin” contributed −0.897. In both examples, a word’s contribution equals its TF-IDF value times the difference between its coefficients for the two classes.')
y=head(y+17,'The ranking changed on later posts')
y=label(y+4,'Fig. 4','Macro-F1 at full budget, validation versus official test')
def shift(y):
    x1=L+55;x2=x1+145
    a=y+29
    txt(x1,y+10,'Validation (1,698)',9.6,'Bold',soft,'center');txt(x2,y+10,'Later test (7,532)',9.6,'Bold',soft,'center')
    def yy(f):return a+(.733-f)*990
    for i,m in enumerate([tf,lm]):
        v=val(m,100);q=cv(m,100)
        line(x1,yy(v),x2,yy(q),colors[i],2)
        for x,e,al,dx in [(x1,v,'right',-7),(x2,q,'left',7)]:
            dot(x,yy(e),2.8,colors[i],colors[i]);txt(x+dx,yy(e)+3,f4(e),9.8,'Bold',colors[i],al)
    for i,m in enumerate(names[:2]):
        x=L+22+i*105;line(x,y+133,x+16,y+133,colors[i],2);txt(x+22,y+136,m,9.6,'Bold',colors[i])
    p=para(y+1,'TF-IDF led by 2.06 points on validation. On the later test set, TF-IDF lost 8.04 points and MiniLM lost 4.59. MiniLM then led by 1.39.',L+267,U-267,11,14.6)
    p=para(p+7,'MiniLM led on 12 test topics, including Middle East politics (+6.86 points). TF-IDF led on eight, including Mac hardware (+5.05). These topic gaps are descriptive.',L+267,U-267,11,14.6)
    return max(y+142,p)
y=shift(y)
y=para(y+11,'Words outside the full training vocabulary rose from 3,998 of 132,958 occurrences (3.01%) on validation to 20,282 of 590,004 (3.44%) on test. This is consistent with weaker word coverage. The splits also differ in time and composition, and validation informed tuning. We cannot attribute the reversal to vocabulary change alone.')
end(y)


# 7. Timing and interpretation
y=begin(7,'Compute and conclusions','What do the saved labels cost?')
y=para(y,'We used four threads on an AMD Ryzen 9 8945HX. At 192 tokens, five budgets and three seeds gave 15 runs per method. Each L6 method encoded all 18,846 posts once in batches of 32 and reused the vectors. Timings exclude downloads and shared preprocessing.')
tm=filt(data('same_machine_timing/condition_timings'),cap=192)
enc=filt(data('same_machine_timing/encoding_timings'),model_tag='minilm_l6',cap=192)
elapsed=[]
for j,m in enumerate(methods):
    rr=filt(tm,method=m)
    assert len(rr)==15
    def total(*keys):return sum(float(a[k]) for a in rr for k in keys)
    enc_s=sum(float(r['first_pass_seconds']) for r in enc) if m in (lm,hy) else 0
    times=[enc_s,total('feature_val_seconds'),total('lr_grid_seconds'),
           total('test_refit_feature_seconds','test_refit_lr_seconds','test_transform_seconds','test_predict_seconds')]
    elapsed.append(times+[sum(times)])
y=label(y+18,'Table 7','CPU time by stage in seconds, summed over the matched workload')
y=table(y,['Method','Encoding','Features','LR grid','Final pass','Total'],[[n]+[f'{t:.1f}' for t in ts] for n,ts in zip(names,elapsed)],[23,15,15,14,17,16],rh=22)
y=caption(y+6,'The Features column includes validation-stage TF-IDF fitting, transformation and any concatenation. The final pass includes refitting on the training subset, test transformation and prediction. Totals sum unrounded stage times. Encoding covers training, validation and test.')
y=para(y+12,'For a cold start, MiniLM took <b>4.7 times as long</b> as TF-IDF. Encoding accounted for 517.7 of its 531.1 seconds. With features in memory, fitting the classifier grid took 9.9 seconds for MiniLM versus 64.7 for TF-IDF. Repeated fits on the same posts can exploit that difference. New posts still require encoding.')
y=para(y+8,'Adding the three 48-token runs at 10% brings each baseline to 18 runs. TF-IDF took 116.2 seconds in total and MiniLM took 606.8. These measurements do not establish production latency or energy use.')
y=para(y+8,f'<b>Storage.</b> At full budget, TF-IDF needs an estimated {sizes[0]} MB, MiniLM {sizes[1]} MB and the hybrid {sizes[2]} MB. We count model weights and 18,846 feature rows, storing sparse and dense features separately. These estimates exclude vocabulary strings and working memory.')
y=head(y+18,'Where the comparison can fail')
y=para(y,'<b>Generalization.</b> One historical English corpus and three training samples cannot establish savings for a new forum. Threads and authors can span posts. Our post-level split does not guarantee unseen authors or rule out overlap with pretraining. The benchmark also treats every label as equally costly.')
y=para(y+8,'<b>Responsible use.</b> A forum topic describes where someone posted. Treating it as evidence of a person’s beliefs would be especially risky for the religion and politics categories. A routing tool should let users correct decisions, send empty or ambiguous messages for review and track errors by topic over time. We used short case fragments and omitted contact details.')
y=callout(y+17,'Conclusion','Frozen MiniLM reduced the measured training requirement by 75%. The hybrid used the fewest labels under the mean-score rule, but its early crossing was fragile. For a single CPU run with ample labels, log-weighted TF-IDF was faster. Before budgeting for deployment, we would repeat sampling between 5% and 10% and evaluate on newer posts.')
end(y)

# 8. Reproduction
y=begin(8,'Appendix A   /   Reproducibility','How to reproduce the results')
y=para(y,'The repository [9] includes sampling manifests, validation locks, predictions and scores. Run these commands at the project root with fresh output directories. Scoring needs no model download. The optional plotting step reads the archived scores.')
def commands(y,entries):
    h=16+len(entries)*14.4
    rect(L,y,U,h,fog)
    for i,t in enumerate(entries):
        txt(L+12,y+17+i*14.4,t,9.1,'Mono',navy,maxw=U-24)
    return y+h
y=commands(y+12,['conda env create -f environment.yml','conda activate ece4450j-d2','python score_test.py --output-dir outputs/replay_evaluation','python -m experiments.plot_final_evaluation','python -m experiments.validation_diagnostics --output-dir outputs/replay_validation_diagnostics'])
y=head(y+16,'From raw data to blind predictions')
y=para(y,'<b>1. Prepare the inputs.</b> Run <b>python prepare_data.py</b> to retrieve the public archive and the pinned tokenizer. The script checks the split and sample manifests and builds prefix files locally. Use Python 3.10.21, scikit-learn 1.6.1, PyTorch 2.6.0 and Transformers 4.49.0 as pinned in environment.yml. The training scripts fetch the model weights on first use.')
y=para(y+7,'<b>2. Train each baseline.</b> Use the commands below after preparation. Run both validation jobs first. Each export reads its validation lock and emits predictions without test labels. For the submitted comparison, score_test.py reads the archived exports. The README lists the separate verification and replay commands for the extensions.')
y=commands(y+10,['python run_tfidf.py --output-dir outputs/replayTF','python run_minilm.py validate --output-dir outputs/replayL6','python export_tfidf.py --validation-dir outputs/replayTF --output-dir outputs/replayTFout','python run_minilm.py export --validation-dir outputs/replayL6 --output-dir outputs/replayL6out'])
y=para(y+11,'<b>3. Verify the comparison.</b> Check the training-only vocabulary and IDF, one prediction per expected key, matching prefix hashes and the chosen C. The scorer checks all four exports before joining labels. Two baselines with 18 conditions each and two extensions with 15 give 66 × 7,532 = 497,112 predictions.')
y=head(y+16,'What the uncertainty estimates cover')
y=para(y,'We report the sample standard deviation over subset seeds 0, 1 and 2. Separately, for each of 2,000 bootstrap replicates (seed 4450), we resampled test post IDs with replacement and used the same draw for all methods and seeds. We recomputed the 20-class Macro-F1 difference within each seed and averaged the differences. The 2.5th and 97.5th percentiles form a pointwise 95% interval conditional on the fitted models.')
y=para(y+8,'The bootstrap assumes independent posts, which shared threads can violate. These intervals exclude retraining uncertainty and do not adjust for multiple comparisons.')
y=caption(y+13,'Find scores in outputs/final_evaluation, paired cases in outputs/validation_diagnostics and CPU times in outputs/same_machine_timing. See README.md for the execution order.')
end(y)

# 9. Contributions, disclosure and primary sources
y=begin(9,'Appendix B   /   Research record','Contributions and sources')
y=label(y,'Table 8','Individual contributions and supporting artifacts')
rect(L,y,U,21,fog)
for dx,t in [(6,'Team member'),(109,'Work completed'),(324,'Evidence in the repository')]:txt(L+dx,y+14,t,9.7,'Bold',ink)
y+=21
for person,task,paths in [
    ('Zhuoyang Xie','Built TF-IDF and the shared classifier, audited IDF, tested wider C grids and word features, timed all methods, exported predictions and designed the slides.',['validation_models.py','experiments/regularization_grid.py','experiments/tfidf_feature_ablation.py','experiments/same_machine_timing.py']),
    ('Chenkai Ji','Built frozen MiniLM and its cache, compared encoder depths, ran the feature ablation and analyzed paired examples.',['minilm_features.py','run_minilm.py','experiments/minilm_l12.py','experiments/minilm_ablation.py']),
    ('Youchen Jiang','Prepared shared samples and splits, scored the blind exports, measured label savings and intervals, and analyzed shift and truncation.',['data/prepared/samples.csv','score_test.py','experiments/validation_diagnostics.py'])]:
    txt(L+6,y+16,person,10.1,'Bold',ink)
    b=para(y+5,task,L+109,205,10.1,12.6)
    for j,path in enumerate(paths):txt(L+324,y+16+12.4*j,path,8.45,'Mono',soft,maxw=U-324)
    y=max(b+6,y+12+12.4*len(paths))
    line(L,y,R,y)
y=head(y+16,'AI use and verification')
y=para(y,'OpenAI Codex assisted with code, debugging, figures, and drafting. OpenAI ImageGen assisted with slide illustrations. Google Antigravity assisted with secondary verification and review. Our models use public libraries and pretrained weights.',sz=10.8,ld=14.4)
y=para(y+7,'We checked IDs, hashes, case excerpts and citations against source records. Replaying blind scoring and validation diagnostics reproduced 17 archived CSV and JSON files byte for byte. We refit the hybrid for Table 6 and matched all 1,698 predictions. We tested our conclusion under a stricter pass rule and a higher target.',sz=10.8,ld=14.4)
y=head(y+16,'References')
sk='https://scikit-learn.org/1.6/modules/generated/sklearn.'
hf='https://huggingface.co/sentence-transformers/'
repo='https://github.com/ArisuKokomi/ece4450j-d2-label-efficiency'
refs=[
 ('Scikit-learn developers. 20 Newsgroups by date, dataset and preprocessing.',
  'fetch_20newsgroups, version 1.6.1. 20 Newsgroups by-date archive distributed by Jason Rennie.',sk+'datasets.fetch_20newsgroups.html'),
 ('Scikit-learn developers. TfidfVectorizer, version 1.6.1.',
  'Word tokenization, smoothed inverse document frequency and sublinear term frequency.',sk+'feature_extraction.text.TfidfVectorizer.html'),
 ('Sentence Transformers. all-MiniLM-L6-v2. Hugging Face model card and weights.',
  'Revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Apache 2.0.',hf+'all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),
 ('Wang, W., Wei, F., Dong, L., Bao, H., Yang, N. and Zhou, M. (2020). NeurIPS 33.',
  'MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.',
  'https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html'),
 ('Reimers, N. and Gurevych, I. (2019). EMNLP-IJCNLP, pp. 3982–3992.',
  'Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. doi:10.18653/v1/D19-1410.',
  'https://aclanthology.org/D19-1410/'),
 ('Scikit-learn developers. LogisticRegression, version 1.6.1.',
  'Multinomial classification, L2 penalty, solver and inverse regularization strength.',sk+'linear_model.LogisticRegression.html'),
 ('Scikit-learn developers. f1_score, version 1.6.1.',
  'Per-class F1 and the unweighted macro average.',sk+'metrics.f1_score.html'),
 ('Sentence Transformers. all-MiniLM-L12-v2. Hugging Face model card and weights.',
  'Revision a50ef00143b4d5391434df20ae11632588ac25be. Apache 2.0.',hf+'all-MiniLM-L12-v2/tree/a50ef00143b4d5391434df20ae11632588ac25be'),
 ('Xie, Z., Ji, C. and Jiang, Y. D2 Label Efficiency. ECE4450J Team 07, 2026.',
  repo.removeprefix('https://')+'    Blind predictions d97cf5e, official scores 11069aa.',repo)]
for j,(title,detail,link) in enumerate(refs,1):
    txt(L,y+10,'['+str(j)+']',10,'Bold',teal)
    txt(L+22,y+10,title,10.1,'Bold',ink,maxw=U-60)
    txt(L+22,y+22,detail,9.3,'Body',soft,maxw=U-26)
    txt(R,y+10,'Open',9.2,'Bold',teal,'right')
    pdf.linkURL(link,(L+20,H-y-24,R,H-y+3),relative=0,thickness=0)
    y+=28
end(y)

pdf.save()
