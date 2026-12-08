"""Publication network plates: topology from the current default policy.

Feature-map planes, token cells and displayed neurons are schematic samples;
all dimensions and operator orders refer to the implemented network.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
import numpy as np

INK='#253344'; LINE='#617083'
BLUE='#d8eafa'; TEAL='#d6eee8'; GOLD='#fae8bd'; PURPLE='#e5dcf1'; RED='#f4dce0'
OUT=Path(__file__).resolve().parent/'photo'


def plate(title, subtitle, h=11, w=18):
    fig,ax=plt.subplots(figsize=(w,h))
    fig.subplots_adjust(left=.018,right=.982,bottom=.02,top=.98)
    ax.set(xlim=(0,w),ylim=(0,h),aspect='equal'); ax.axis('off')
    txt(ax,.25,h-.25,title,18,'left',weight='bold')
    txt(ax,.25,h-.78,subtitle,10,'left',color=LINE)
    return fig,ax


def txt(ax,x,y,s,fs=10,ha='center',**kw):
    ax.text(x,y,s,fontsize=fs,ha=ha,va='center',color=kw.pop('color',INK),zorder=12,**kw)


def op(ax,x,y,w,h,s,fc=BLUE,fs=10):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=INK,lw=1.1,zorder=5))
    txt(ax,x+w/2,y+h/2,s,fs)


def wire(ax,pts,label=None,dashed=False,color=LINE):
    for p,q in zip(pts[:-2],pts[1:-1]):
        ax.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=1.1,ls='--' if dashed else '-',zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=11,
                               color=color,lw=1.1,linestyle='--' if dashed else '-',zorder=2))
    if label:
        p,q=pts[:2];txt(ax,(p[0]+q[0])/2,(p[1]+q[1])/2+.15,label,8,
                        bbox=dict(fc='white',ec='none',pad=1))


def junction(ax,x,y,s='+',r=.15):
    ax.add_patch(Circle((x,y),r,fc='white',ec=INK,lw=1.2,zorder=7));txt(ax,x,y,s,11)


def section(ax,x,y,s):
    txt(ax,x,y,s,12,'left',weight='bold')


def maps(ax,x,y,w,h,label,fc=BLUE,n=4):
    # Perspective slabs expose feature-map depth without implying downsampling.
    dx=.075;dy=.055
    for i in reversed(range(n)):
        xx=x+i*dx;yy=y+i*dy
        ax.add_patch(Polygon([(xx,yy),(xx+w,yy),(xx+w,yy+h),(xx,yy+h)],
                             fc=fc,ec=INK,lw=.85,zorder=4+n-i))
    for k in range(1,5):
        ax.plot([x,x+w],[y+h*k/5]*2,color='white',lw=.65,zorder=10)
    for k in range(1,4):
        ax.plot([x+w*k/4]*2,[y,y+h],color='white',lw=.65,zorder=10)
    txt(ax,x+w/2+.1,y-.28,label,9)


def matrix(ax,x,y,w,h,label,fc=TEAL,rows=7,cols=5):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=INK,lw=1,zorder=5))
    for i in range(1,rows):ax.plot([x,x+w],[y+h*i/rows]*2,c='white',lw=.8,zorder=6)
    for i in range(1,cols):ax.plot([x+w*i/cols]*2,[y,y+h],c='white',lw=.8,zorder=6)
    if label:txt(ax,x+w/2,y-.26,label,9)


def dense(ax,xs,y,widths,height=1.4,fc=PURPLE,labels=True):
    # Representative units; no claim that the width is the drawn neuron count.
    ys=np.linspace(y-height/2,y+height/2,6)
    for a,b in zip(xs[:-1],xs[1:]):
        for ya in ys:
            for yb in ys:
                ax.plot([a,b],[ya,yb],c='#c9ced8',lw=.42,zorder=1)
    for x,n in zip(xs,widths):
        for yy in ys:ax.add_patch(Circle((x,yy),min(.065,height/14),fc=fc,ec=INK,lw=.7,zorder=7))
        txt(ax,x,y,'⋮',11,bbox=dict(fc='white',ec='none',pad=0))
        if labels:txt(ax,x,y-height/2-.28,str(n),9)


def save(fig,name):
    for ext in ('svg','png'):
        p=OUT/f'{name}.{ext}';fig.savefig(p,dpi=220)
        if ext=='svg':p.write_text('\n'.join(s.rstrip() for s in p.read_text().splitlines())+'\n')
    plt.close(fig)


def overview():
    fig,ax=plate('02a  Role-aware spatial and recurrent policy',
        'Feature maps, token banks and hidden units show the network branches; detailed operators are expanded in 02b–02f.',h=12)
    section(ax,.3,10.55,'INPUT TENSORS')
    section(ax,4.0,10.55,'SHARED MULTIMODAL ENCODER')
    section(ax,12.7,10.55,'PERSISTENT DECISION MEMORY')
    # Each branch exposes the representation, rather than only naming a module.
    maps(ax,.5,8.7,.62,1.15,'20 × 32 × 18',n=4)
    wire(ax,[(1.45,9.35),(2.0,9.35)])
    for x,s in ((2.0,'3×3\n20→64'),(3.0,'Res\n64'),(4.0,'Res\n64'),(5.,'1×1\n64→64')):
        op(ax,x,8.85,.78,.96,s,BLUE,9)
        if x<5:wire(ax,[(x+.78,9.33),(x+1,9.33)])
    maps(ax,6.15,8.78,.65,1.05,'64 × 32 × 18',n=4)
    wire(ax,[(5.78,9.33),(6.1,9.33)])
    wire(ax,[(7.1,9.33),(7.5,9.33)])
    matrix(ax,7.5,8.75,.9,1.2,'S: 576 × 64',BLUE)
    txt(ax,7.96,8.15,'+ coordinates / LN',8)
    txt(ax,10.7,10.33,'Full spatial tokens: 576 × 64',9,color='#3175a9')
    wire(ax,[(8.4,9.35),(9.25,9.35)],'mean')
    op(ax,9.25,9.05,1.6,.6,'Spatial 64',BLUE)
    matrix(ax,.5,6.9,.65,1.,'128 × 24',BLUE)
    wire(ax,[(1.2,7.4),(2,7.4)])
    op(ax,2,7,.8,.8,'24→64\nLN / SiLU',BLUE,8)
    for x in (3.05,4.4):
        op(ax,x,6.95,1.1,.9,'4-head MHA\n+ FFN\n+ residuals',BLUE,8)
    wire(ax,[(2.8,7.4),(3.05,7.4)]);wire(ax,[(4.15,7.4),(4.4,7.4)])
    wire(ax,[(5.5,7.4),(6.15,7.4)])
    matrix(ax,6.15,6.9,.85,1,'E: 128 × 64',BLUE)
    wire(ax,[(7,7.4),(9.25,7.4)],'learned-query pool')
    op(ax,9.25,7.1,1.6,.6,'Entity 64',BLUE)
    # History, belief, hand: contextual query structure is expanded in plate c.
    branches=[(5.5,'Events\n32 × 8','8→64','Q ← E','event LSTM\n64','History 64'),
              (3.95,'Belief\n20','20→64','Q ← [E; history]','1 token\n64','Belief 64'),
              (2.35,'4 cards\n+ next','ID + role\nembeddings','Q ← [E; history; belief]','5 × 64\ntokens','Hand 64 + 64')]
    for y,inp,proj,att,end,out in branches:
        txt(ax,.84,y,inp,10)
        wire(ax,[(1.35,y),(2,y)]);op(ax,2,y-.35,1.15,.7,proj,TEAL,9)
        wire(ax,[(3.15,y),(3.5,y)]);op(ax,3.5,y-.35,2.25,.7,att,TEAL,9)
        wire(ax,[(5.75,y),(6.15,y)]);op(ax,6.15,y-.35,1.8,.7,end,TEAL,9)
        wire(ax,[(7.95,y),(9.25,y)]);op(ax,9.25,y-.3,1.6,.6,out,TEAL,9)
    for yy,label,dim in ((1.2,'Scalar',12),(.5,'Temporal',20)):
        txt(ax,.5,yy,f'{label} {dim}',9,'left')
        dense(ax,[2.2,3.35],yy,[dim,32],height=.4,fc=BLUE,labels=False)
        txt(ax,4.35,yy,f'{dim}→32 / LN / SiLU',8)
    wire(ax,[(5.6,1.2),(6.,1.2),(6.,1.05),(9.25,1.05)])
    wire(ax,[(5.6,.5),(6.,.5),(6.,1.05)])
    op(ax,9.25,.75,1.6,.6,'32 + 32',BLUE)
    # Summary concatenation and explicit fusion hidden layers.
    ax.add_patch(Rectangle((11.2,.75),.25,8.9,fc=GOLD,ec=INK,lw=1))
    for y in (9.35,7.4,5.5,3.95,2.35,1.05):wire(ax,[(10.85,y),(11.2,y)])
    txt(ax,11.32,10.05,'Concat\n448',9)
    wire(ax,[(11.45,5.9),(12.0,5.9)])
    dense(ax,[12.05,12.65,13.25],5.9,[448,256,256],height=1.2)
    txt(ax,12.65,4.55,'Fusion: LN + SiLU\nafter each Linear',9)
    wire(ax,[(13.35,5.9),(13.7,5.9),(13.7,8.4),(14.05,8.4)])
    wire(ax,[(13.35,5.9),(13.7,5.9),(13.7,3.6),(14.05,3.6)])
    for y,lab in ((8.4,'Actor'),(3.6,'Critic')):
        op(ax,14.05,y-.45,1.45,.9,f'{lab} LSTM\n256 → 256',PURPLE,10)
        wire(ax,[(15.5,y),(15.75,y),(15.75,y+.95),(13.9,y+.95),(13.9,y),(14.05,y)])
        txt(ax,15.4,y+1.16,'(h, c) across decisions',8)
        wire(ax,[(15.5,y),(16.15,y)])
        op(ax,16.15,y-.4,1.35,.8,'Linear 256\n+ Tanh',PURPLE,9)
    op(ax,16.1,1.95,1.4,.7,'Linear → V',PURPLE,10)
    wire(ax,[(16.8,3.2),(16.8,2.65)])
    op(ax,14.4,6.15,3.1,.85,'Card-conditioned spatial head\n5 slots + 4 × 576 positions',TEAL,10)
    wire(ax,[(16.8,8),(16.8,7)])
    # Two full-token bypasses: distinguish these from summary fusion.
    wire(ax,[(8.1,9.95),(8.1,10.2),(17.75,10.2),(17.75,6.55),(17.5,6.55)],color='#3175a9')
    wire(ax,[(7.6,2.7),(8.6,2.7),(8.6,.25),(14.,.25),(14.,5.8),(15.,5.8),(15.,6.15)],color='#188270')
    txt(ax,12.6,.56,'Full first-four card tokens',8,color='#188270')
    txt(ax,16.0,5.65,'P(slot) × P(tile | card)',10)
    txt(ax,.3,.2,'Planes, cells and units are schematic samples; labels give actual tensor widths. Batch dimension omitted.',8,'left',color=LINE)
    save(fig,'fig02_model_architecture')


def encoders():
    fig,ax=plate('02b  Spatial CNN and entity Transformer: inside the encoders',
        'Spatial height and width stay 32 × 18 throughout. Entity attention uses pre-norm residual blocks, four heads and dropout = 0.',h=12)
    section(ax,.3,10.55,'A   FULL-RESOLUTION CONVOLUTIONAL BACKBONE')
    maps(ax,.45,8.75,.65,1.12,'20 × 32 × 18')
    chain=[(1.8,.85,'Conv 3×3\n20→64'),(2.95,.65,'GN8\nSiLU'),(4.0,1.3,'Residual\nblock'),(5.7,1.3,'Residual\nblock'),(7.4,.95,'Conv 1×1\n64→64')]
    end=1.4
    for x,w,s in chain:
        wire(ax,[(end,9.32),(x,9.32)]);op(ax,x,8.9,w,.85,s,BLUE,9);end=x+w
    wire(ax,[(end,9.32),(8.85,9.32)])
    maps(ax,8.85,8.75,.65,1.12,'64 × 32 × 18')
    wire(ax,[(9.85,9.32),(10.3,9.32)])
    op(ax,10.3,8.95,1.1,.75,'Flatten\n576 × 64',BLUE,9)
    junction(ax,12.1,9.32)
    wire(ax,[(11.4,9.32),(11.95,9.32)])
    op(ax,10.3,7.65,2.0,.68,'Coordinate Linear 6→64',GOLD,9)
    wire(ax,[(11.3,8.33),(12.1,8.6),(12.1,9.17)])
    wire(ax,[(12.25,9.32),(12.7,9.32)])
    op(ax,12.7,8.95,1.1,.75,'LayerNorm\n64',GOLD,9)
    wire(ax,[(13.8,9.32),(14.45,9.32)])
    matrix(ax,14.45,8.75,1.1,1.12,'S: 576 × 64',BLUE)
    wire(ax,[(15.55,9.32),(16.25,9.32)])
    txt(ax,16.9,9.32,'full tokens\n+ mean 64',10)
    # Expanded residual block, explicit two convolutions and post-add activation.
    section(ax,.3,7.65,'B   ONE RESIDUAL BLOCK   (used twice above)')
    y=6.55
    txt(ax,.6,y,'x',12)
    ops=[(1.2,1.2,'Conv 3×3\n64→64',BLUE),(2.85,.8,'GN8',GOLD),(4.1,.8,'SiLU',TEAL),
         (5.35,1.2,'Conv 3×3\n64→64',BLUE),(7.0,.8,'GN8',GOLD)]
    end=.85
    for x,w,s,col in ops:
        wire(ax,[(end,y),(x,y)]);op(ax,x,y-.35,w,.7,s,col,9);end=x+w
    junction(ax,8.5,y);wire(ax,[(7.8,y),(8.35,y)])
    wire(ax,[(.95,y),(.95,7.15),(8.5,7.15),(8.5,6.7)])
    txt(ax,5.2,7.36,'identity skip: 64 × 32 × 18',9)
    wire(ax,[(8.65,y),(9.15,y)]);op(ax,9.15,y-.35,.85,.7,'SiLU',TEAL)
    wire(ax,[(10,y),(10.65,y)]);maps(ax,10.7,6.1,.6,.85,'64 × 32 × 18')
    txt(ax,13.0,6.55,'Stride 1 throughout\n32 × 18 resolution preserved\nDirect full-resolution output',11,'left')
    ax.plot([.3,17.65],[5.55]*2,c='#d9dfe7',lw=1)
    section(ax,.3,5.17,'C   ENTITY ENCODER: TWO PRE-NORM TRANSFORMER LAYERS')
    # Topology left to right with explicit two identity bypasses.
    matrix(ax,.4,2.85,.7,1.1,'128 × 24',BLUE)
    wire(ax,[(1.1,3.4),(1.5,3.4)]);op(ax,1.5,3.0,1.2,.8,'24→64\nLN / SiLU',BLUE,9)
    # Repeated block boundary (dashed, no semantic operation).
    ax.add_patch(Rectangle((3.15,2.4),9.0,2.2,fill=False,ec=LINE,lw=1,ls='--'))
    txt(ax,7.6,4.85,'× 2 independent layers',10)
    wire(ax,[(2.7,3.4),(3.5,3.4)]);op(ax,3.5,3.05,.7,.7,'LN',GOLD)
    wire(ax,[(4.2,3.4),(4.55,3.4)]);op(ax,4.55,2.95,1.3,.9,'Multi-head\nself-attention\n4 × 16',BLUE,9)
    junction(ax,6.4,3.4);wire(ax,[(5.85,3.4),(6.25,3.4)])
    wire(ax,[(3.25,3.4),(3.25,4.15),(6.4,4.15),(6.4,3.55)])
    wire(ax,[(6.55,3.4),(6.95,3.4)]);op(ax,6.95,3.05,.7,.7,'LN',GOLD)
    wire(ax,[(7.65,3.4),(8,3.4)]);op(ax,8,2.95,2.65,.9,'Linear 64→256\nGELU\nLinear 256→64',TEAL,9)
    junction(ax,11.25,3.4);wire(ax,[(10.65,3.4),(11.1,3.4)])
    wire(ax,[(6.7,3.4),(6.7,4.15),(11.25,4.15),(11.25,3.55)])
    wire(ax,[(11.4,3.4),(12.55,3.4)]);op(ax,12.55,3.05,.8,.7,'LN',GOLD)
    wire(ax,[(13.35,3.4),(13.8,3.4)]);matrix(ax,13.8,2.85,1.0,1.1,'E: 128 × 64',BLUE)
    wire(ax,[(14.8,3.4),(15.4,3.4)]);op(ax,15.4,2.9,2.05,1.0,'Learned query\nmasked pooling\n→ 64',TEAL,10)
    txt(ax,.4,1.95,'ATTENTION ZOOM',10,'left',weight='bold')
    op(ax,.4,.65,2.2,.72,'Q = XWq, K = XWk\nV = XWv',BLUE,9)
    wire(ax,[(2.6,1),(3.1,1)]);op(ax,3.1,.65,1.9,.72,'Split 4 heads\ndk = dv = 16',PURPLE,9)
    wire(ax,[(5,1),(5.5,1)]);op(ax,5.5,.65,2.15,.72,'QKᵀ / √16\n+ padding mask',GOLD,9)
    wire(ax,[(7.65,1),(8.15,1)]);op(ax,8.15,.65,1.55,.72,'Softmax\nacross keys',TEAL,9)
    wire(ax,[(9.7,1),(10.2,1)]);op(ax,10.2,.65,1.5,.72,'× V\nper head',PURPLE,9)
    wire(ax,[(11.7,1),(12.2,1)]);op(ax,12.2,.65,2.25,.72,'Concat 4 × 16\noutput Linear 64→64',BLUE,9)
    txt(ax,15.8,1.05,'X = LN(input)\nNo causal mask',10)
    txt(ax,.3,.15,'Displayed feature-map planes and token cells are schematic; dimensions are exact. GN8 = GroupNorm with 8 groups.',8,'left',color=LINE)
    save(fig,'fig02b_encoder_details')


def cross_attention():
    fig,ax=plate('02c  Directed cross-attention and event-window memory',
        'Queries are updated in three successive branches. The entity bank is reused as context, preserving individual entity tokens.',h=11)
    section(ax,.35,9.55,'A   EVENTS QUERY ENTITIES')
    matrix(ax,.5,7.8,.85,1.,'32 × 8 events',TEAL)
    wire(ax,[(1.35,8.3),(1.85,8.3)]);op(ax,1.85,7.95,1.65,.7,'Linear 8→64\nLN / SiLU',BLUE,9)
    op(ax,4.0,7.85,2.1,.9,'Q: events 32 × 64\nK,V: E 128 × 64\nMHA, 4 heads',TEAL,9)
    wire(ax,[(3.5,8.3),(4.,8.3)]);junction(ax,6.7,8.3)
    wire(ax,[(6.1,8.3),(6.55,8.3)])
    wire(ax,[(3.7,8.3),(3.7,9.03),(6.7,9.03),(6.7,8.45)])
    wire(ax,[(6.85,8.3),(7.3,8.3)]);op(ax,7.3,7.95,1.75,.7,'LN + zero\ninvalid rows',GOLD,9)
    # Explicit time-unrolled event LSTM with shared weights.
    for x,s in ((9.65,'event 1'),(11.65,'event 2'),(14.0,'last valid')):
        op(ax,x,7.85,1.45,.9,'LSTM\n64 → 64',PURPLE,10);txt(ax,x+.72,7.5,s,9)
        if x<14:wire(ax,[(x+1.45,8.3),(x+1.95,8.3)])
    txt(ax,13.45,8.3,'···',14)
    wire(ax,[(9.05,8.3),(9.65,8.3)])
    wire(ax,[(15.45,8.3),(16.1,8.3)]);txt(ax,16.8,8.3,'History\nsummary 64',10)
    txt(ax,12.5,9.15,'one shared cell across event order; initial (h,c) = 0 each decision',9)
    section(ax,.35,6.8,'B   PUBLIC BELIEF QUERIES ENTITIES + HISTORY')
    txt(ax,.8,5.8,'Belief\n20',11)
    wire(ax,[(1.35,5.8),(1.85,5.8)]);op(ax,1.85,5.45,1.65,.7,'Linear 20→64\nLN / SiLU',BLUE,9)
    op(ax,4.0,5.35,3.0,.9,'Q: 1 × 64 belief\nK,V: [E; history] 129 × 64\nMHA, 4 heads',TEAL,9)
    wire(ax,[(3.5,5.8),(4,5.8)]);junction(ax,7.6,5.8)
    wire(ax,[(7,5.8),(7.45,5.8)])
    wire(ax,[(3.7,5.8),(3.7,6.5),(7.6,6.5),(7.6,5.95)])
    wire(ax,[(7.75,5.8),(8.25,5.8)]);op(ax,8.25,5.45,1.1,.7,'LN',GOLD)
    wire(ax,[(9.35,5.8),(10,5.8)]);matrix(ax,10,5.45,1.65,.7,'Belief token 1 × 64',TEAL,rows=1,cols=8)
    txt(ax,14.8,5.8,'Context tokens keep entity padding masks;\nsummary context tokens are appended as valid keys.',10)
    section(ax,.35,4.6,'C   ROLE-AWARE CARD QUERIES')
    matrix(ax,.5,2.65,.8,1.1,'4 playable + next',TEAL,rows=5,cols=1)
    wire(ax,[(1.3,3.2),(1.85,3.2)]);op(ax,1.85,2.85,1.8,.7,'Card identity\nEmbedding 9 × 64',BLUE,9)
    op(ax,1.85,1.55,1.8,.7,'Role Embedding\n2 × 64',GOLD,9)
    txt(ax,2.75,1.15,'roles [0,0,0,0,1]',9)
    junction(ax,4.25,3.2);wire(ax,[(3.65,3.2),(4.1,3.2)])
    wire(ax,[(3.65,1.9),(4.25,1.9),(4.25,3.05)])
    op(ax,4.9,2.7,3.,1.,'Q: 5 × 64 cards\nK,V: [E; history; belief]\n130 × 64; MHA, 4 heads',TEAL,9)
    wire(ax,[(4.4,3.2),(4.9,3.2)]);junction(ax,8.5,3.2)
    wire(ax,[(7.9,3.2),(8.35,3.2)])
    wire(ax,[(4.55,3.2),(4.55,4.05),(8.5,4.05),(8.5,3.35)])
    wire(ax,[(8.65,3.2),(9.1,3.2)]);op(ax,9.1,2.8,1.6,.8,'LN + zero\ninvalid cards',GOLD,9)
    wire(ax,[(10.7,3.2),(11.25,3.2)]);matrix(ax,11.25,2.65,1.0,1.1,'C: 5 × 64',TEAL,rows=5)
    for yy,label in ((4.15,'First 4: valid-card mean → 64'),(2.85,'Next card: separate token → 64'),(1.55,'First 4 full tokens → action head')):
        wire(ax,[(12.25,3.2),(12.7,3.2),(12.7,yy),(13.2,yy)])
        txt(ax,13.3,yy,label,10,'left')
    txt(ax,.35,.4,'Every MHA includes its Q/K/V projections, four 16-d heads, head concatenation and output projection (see 02b).',9,'left',color=LINE)
    txt(ax,.35,.05,'The event LSTM encodes the observed event window; Actor/Critic LSTMs instead carry state between successive decisions (see 02d).',9,'left',color=LINE)
    save(fig,'fig02c_cross_attention_details')


def recurrent():
    fig,ax=plate('02d  Fusion layers and recurrent state: depth versus time',
        'Neuron columns expose hidden layers. Repeated LSTM cells along time share weights; Actor and Critic have separate weights and states.',h=12)
    section(ax,.35,10.5,'A   FUSION MLP')
    dense(ax,[1.1,3.45,5.8],8.75,[448,256,256],height=1.65)
    txt(ax,2.25,10.0,'Linear\n448→256',10)
    txt(ax,4.6,10.0,'Linear\n256→256',10)
    txt(ax,3.45,7.35,'LN + SiLU',9);txt(ax,5.8,7.35,'LN + SiLU',9)
    txt(ax,.4,6.75,'448 = 6 × 64 + 2 × 32 summaries',10,'left')
    wire(ax,[(5.95,8.75),(6.65,8.75)])
    txt(ax,6.9,8.75,'zₜ\n256',10)
    section(ax,7.6,10.5,'B   TWO INDEPENDENT SINGLE-LAYER RECURRENT PATHS')
    for y,name in ((9.3,'Actor'),(7.55,'Critic')):
        # The current fusion vector feeds the middle cell at t, not t-1.
        top=y+.9
        wire(ax,[(7.2,8.75),(7.4,8.75),(7.4,top),(10.8,top),(10.8,y+.36)])
        for x,tt in ((7.8,'t−1'),(10.05,'t'),(12.3,'t+1')):
            op(ax,x,y-.36,1.5,.72,f'LSTM 256\n{name}: {tt}',PURPLE,9)
            if x<12.3:wire(ax,[(x+1.5,y),(x+2.25,y)],'(h,c)')
            if tt!='t':
                wire(ax,[(x+.75,y+.5),(x+.75,y+.36)])
                txt(ax,x+.75,y+.65,'zₜ₋₁' if tt=='t−1' else 'zₜ₊₁',9)
        out=y-.64
        wire(ax,[(10.8,y-.36),(10.8,out),(14.35,out)])
        op(ax,14.35,out-.30,1.7,.6,'Linear 256→256\nTanh',PURPLE,9)
        wire(ax,[(16.05,out),(16.6,out)])
        txt(ax,17.1,out,'uₜ → policy' if name=='Actor' else 'vₜ → Linear → V',9)
    txt(ax,11.8,6.28,'New episode: reset (h,c). TBPTT spans up to 32 decisions; runtime memory continues.',9)
    ax.plot([.3,17.7],[6.05]*2,c='#d9dfe7',lw=1)
    section(ax,.35,5.65,'C   INSIDE ONE LSTM CELL   (256 units for Actor/Critic; 64 for the event encoder)')
    # Standard LSTM cell-state highway and three multiplicative gates.
    txt(ax,.7,4.45,'cₜ₋₁',12);wire(ax,[(1.1,4.45),(4.35,4.45)])
    junction(ax,4.5,4.45,'×',.18)
    junction(ax,8.4,4.45,'+',.18);wire(ax,[(4.68,4.45),(8.22,4.45)])
    wire(ax,[(8.58,4.45),(15.85,4.45)]);txt(ax,16.5,4.45,'cₜ',12)
    op(ax,11.35,3.1,1.15,.6,'tanh',TEAL)
    wire(ax,[(10.9,4.45),(10.9,3.4),(11.35,3.4)])
    junction(ax,13.5,3.4,'×',.18);wire(ax,[(12.5,3.4),(13.32,3.4)])
    wire(ax,[(13.68,3.4),(15.85,3.4)]);txt(ax,16.5,3.4,'hₜ',12)
    # Input and previous hidden concatenate, broadcast to four gate affines.
    txt(ax,.7,1.65,'xₜ',12);txt(ax,.7,2.4,'hₜ₋₁',12)
    op(ax,1.55,1.65,1.45,.95,'Concat\n[xₜ; hₜ₋₁]',GOLD,9)
    wire(ax,[(1.05,1.65),(1.3,1.65),(1.3,1.9),(1.55,1.9)])
    wire(ax,[(1.1,2.4),(1.55,2.4)])
    gates=[(4.05,'fₜ','σ',GOLD),(6.0,'iₜ','σ',GOLD),(7.95,'gₜ','tanh',TEAL),(13.05,'oₜ','σ',GOLD)]
    for x,lab,act,col in gates:
        op(ax,x,1.75,.9,1.,f'Linear\n{act}',col,10)
        wire(ax,[(3,2.12),(3.5,2.12),(3.5,1.15),(x+.45,1.15),(x+.45,1.75)])
        txt(ax,x+.45,2.98,lab,11)
    wire(ax,[(4.5,2.75),(4.5,4.27)])
    junction(ax,8.4,3.5,'×',.18)
    wire(ax,[(6.45,2.75),(6.45,3.5),(8.22,3.5)])
    wire(ax,[(8.4,2.75),(8.4,3.32)])
    wire(ax,[(8.4,3.68),(8.4,4.27)])
    wire(ax,[(13.5,2.75),(13.5,3.22)])
    txt(ax,11.25,.65,'cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ       hₜ = oₜ ⊙ tanh(cₜ)',11)
    txt(ax,.35,.17,'Circles in panel A represent sampled units with omitted units between them; the written widths are actual layer sizes.',8,'left',color=LINE)
    save(fig,'fig02d_recurrent_details')


def action_head():
    fig,ax=plate('02e  Card-conditioned spatial action head',
        'The recurrent Actor supplies temporal context; full card and full-resolution spatial tokens bypass pooled summary fusion.',h=11)
    section(ax,.35,9.55,'A   CARD QUERY AND SPATIAL KEY PROJECTIONS')
    matrix(ax,.5,7.65,.9,1.1,'C: 4 × 64',TEAL,rows=4)
    wire(ax,[(1.4,8.2),(1.95,8.2)]);op(ax,1.95,7.85,1.55,.7,'Linear 64→64',TEAL,10)
    txt(ax,.95,6.6,'Actor uₜ: 256',10)
    wire(ax,[(1.7,6.6),(1.95,6.6)]);op(ax,1.95,6.25,1.55,.7,'Linear 256→64',PURPLE,9)
    junction(ax,4.25,8.2);wire(ax,[(3.5,8.2),(4.1,8.2)])
    wire(ax,[(3.5,6.6),(4.25,6.6),(4.25,8.05)],'broadcast')
    wire(ax,[(4.4,8.2),(4.85,8.2)]);op(ax,4.85,7.85,1.0,.7,'Tanh',TEAL)
    wire(ax,[(5.85,8.2),(6.35,8.2)]);matrix(ax,6.35,7.65,1.0,1.1,'Q: 4 × 64',TEAL,rows=4)
    matrix(ax,9.15,7.65,1.,1.1,'S: 576 × 64',BLUE)
    wire(ax,[(10.15,8.2),(10.7,8.2)]);op(ax,10.7,7.85,1.6,.7,'Linear 64→64',BLUE,10)
    wire(ax,[(12.3,8.2),(12.85,8.2)]);matrix(ax,12.85,7.65,1.1,1.1,'K: 576 × 64',BLUE)
    op(ax,10.7,6.25,1.6,.7,'Linear 64→1',GOLD,10)
    wire(ax,[(9.65,7.65),(9.65,6.6),(10.7,6.6)])
    txt(ax,13.65,6.98,'Spatial bias b: 1 × 576',10)
    section(ax,.35,5.55,'B   DOT-PRODUCT HEATMAPS')
    op(ax,3.3,4.1,2.8,.9,'QKᵀ / √64\n4 × 576',PURPLE,11)
    wire(ax,[(6.85,7.65),(6.85,5.95),(4.2,5.95),(4.2,5)])
    wire(ax,[(13.4,7.65),(13.4,5.65),(5.2,5.65),(5.2,5)])
    junction(ax,6.95,4.55);wire(ax,[(6.1,4.55),(6.8,4.55)])
    wire(ax,[(12.3,6.6),(14.7,6.6),(14.7,5.2),(6.95,5.2),(6.95,4.7)])
    wire(ax,[(7.1,4.55),(7.8,4.55)])
    # Four individual 32x18 planes show per-card spatial output without fake activations.
    for i in range(4):
        matrix(ax,7.85+i*1.2,4.03,.83,1.12,f'Card {i+1}',TEAL,rows=8,cols=5)
    txt(ax,10,3.48,'4 separate 32 × 18 logit maps (schematic cells)',9)
    op(ax,13.15,4.05,3.7,1.,'Per-card legal-tile mask\nSoftmax over 576 positions\nP(tile | card)',TEAL,10)
    wire(ax,[(12.55,4.55),(13.15,4.55)])
    section(ax,.35,2.92,'C   SLOT DISTRIBUTION AND HIERARCHICAL ACTION')
    op(ax,.5,1.4,2.3,.8,'Actor uₜ → Linear 256→1\nwait logit',PURPLE,9)
    op(ax,.5,.35,2.3,.8,'Q → shared Linear 64→1\n4 card logits',TEAL,9)
    wire(ax,[(2.8,1.8),(3.25,1.8),(3.25,1.28),(3.7,1.28)])
    wire(ax,[(2.8,.75),(3.25,.75),(3.25,1.28)])
    matrix(ax,3.7,.73,.7,1.1,'5 logits',GOLD,rows=5,cols=1)
    wire(ax,[(4.4,1.28),(5.0,1.28)]);op(ax,5.,.83,2.6,.9,'Slot legality mask\nSoftmax over 5 slots\nP(slot)',GOLD,10)
    wire(ax,[(7.6,1.28),(8.3,1.28)]);op(ax,8.3,.83,2.6,.9,'Select slot\nthen its conditional tile',TEAL,10)
    wire(ax,[(15.,4.05),(15.,2.6),(9.6,2.6),(9.6,1.73)])
    wire(ax,[(10.9,1.28),(11.6,1.28)])
    txt(ax,14.0,1.3,'wait: (0,0,0)\nplay: (card slot, y, x)\nπ(a) = P(slot) P(tile | slot)',11)
    txt(ax,.35,.05,'2,309 logits encode 2,305 unmasked semantic actions. Schematic heatmap cells show the per-card output layout.',8,'left',color=LINE)
    save(fig,'fig02e_action_head_details')


def auxiliary():
    fig,ax=plate('03  Auxiliary predictor: multi-task MLP with action conditioning',
        'Eight linear output heads share projected Actor features, action-conditioned dynamics and contextualized entity features.',h=12)
    section(ax,.35,10.55,'INPUTS AND HIDDEN LAYERS')
    section(ax,11.65,10.55,'LINEAR OUTPUT HEADS')
    # Two actual fully-connected encoders, representative neuron columns.
    dense(ax,[.85,2.7],8.8,[256,128],height=1.2)
    txt(ax,.85,9.9,'Actor uₜ',11);txt(ax,2.7,9.9,'gₜ',11)
    txt(ax,1.8,7.85,'Linear / LN / SiLU',9)
    dense(ax,[.85,2.7],5.8,[11,128],height=1.2,fc=GOLD)
    txt(ax,.85,6.9,'Executed action',10);txt(ax,2.7,6.9,'aₜ',11)
    txt(ax,1.8,4.85,'Linear / LN / SiLU',9)
    txt(ax,.4,4.2,'11 = wait + 8 card IDs\n+ submitted x/y',9,'left')
    # State-only heads visibly branch before action concatenation.
    stateheads=[(9.6,'Opponent elixir','128→5 logits'),(8.65,'Opponent hand','128→8 logits'),(7.7,'Opponent next card','128→8 logits')]
    for yy,name,size in stateheads:
        wire(ax,[(2.8,8.8),(4.0,8.8),(4.0,yy),(11.65,yy)])
        op(ax,11.65,yy-.32,2.25,.64,size,PURPLE,10)
        wire(ax,[(13.9,yy),(14.5,yy)]);txt(ax,14.7,yy,name,10,'left')
    txt(ax,7.7,9.9,'State-only prediction path',10)
    op(ax,4.15,5.35,1.4,.9,'Concat\n128 + 128',GOLD,10)
    wire(ax,[(2.8,5.8),(4.15,5.8)])
    wire(ax,[(3.2,8.8),(3.5,8.8),(3.5,6.5),(4.85,6.5),(4.85,6.25)])
    dense(ax,[6.35,8.35],5.8,[256,128],height=1.2)
    wire(ax,[(5.55,5.8),(6.2,5.8)])
    txt(ax,7.4,4.85,'Linear / LN / SiLU',9);txt(ax,8.35,6.9,'Dynamics dₜ',11)
    dynheads=[(6.4,'Tower HP change','128→2'),(5.45,'Damage class','128→5 logits'),(4.5,'Short-horizon value','128→1')]
    for yy,name,size in dynheads:
        wire(ax,[(8.45,5.8),(9.5,5.8),(9.5,yy),(11.65,yy)])
        op(ax,11.65,yy-.32,2.25,.64,size,PURPLE,10)
        wire(ax,[(13.9,yy),(14.5,yy)]);txt(ax,14.7,yy,name,10,'left')
    # Entity branch: both projection and conditioned addition visible.
    matrix(ax,.55,1.9,.85,1.1,'E: 128 × 64',BLUE)
    wire(ax,[(1.4,2.45),(1.95,2.45)]);op(ax,1.95,2.05,2.1,.8,'Linear 64→128\nLN / SiLU',BLUE,10)
    junction(ax,5.0,2.45);wire(ax,[(4.05,2.45),(4.85,2.45)])
    op(ax,6.25,3.25,2.15,.65,'Linear 128→128',GOLD,10)
    wire(ax,[(8.35,5.1),(8.35,4.25),(7.3,4.25),(7.3,3.9)])
    wire(ax,[(6.25,3.575),(5.,3.575),(5.,2.6)],'broadcast')
    wire(ax,[(5.15,2.45),(5.8,2.45)]);op(ax,5.8,2.05,2.25,.8,'LN / SiLU\n128 × 128 features',TEAL,10)
    for yy,name,size in ((2.95,'Entity disappearance','128→1 per entity'),(1.85,'Entity displacement','128→2 + Tanh')):
        wire(ax,[(8.05,2.45),(9.5,2.45),(9.5,yy),(11.65,yy)])
        op(ax,11.65,yy-.32,2.25,.64,size,TEAL,9)
        wire(ax,[(13.9,yy),(14.5,yy)]);txt(ax,14.7,yy,name,10,'left')
    # Single training boundary strip; no arrows back to policy observations.
    ax.plot([.35,17.6],[1.12]*2,c=LINE,lw=1,ls='--')
    txt(ax,.45,.75,'TRAINING ONLY',10,'left',weight='bold')
    txt(ax,4.0,.75,'Predictions + separate public / transition / future targets → auxiliary loss',10,'left')
    txt(ax,.45,.26,'97,568 parameters. Auxiliary loss compares predictions with separate targets and backpropagates into shared features.',9,'left',color=LINE)
    save(fig,'fig03_supervision_boundary')


def draw_network_plates():
    overview();encoders();cross_attention();recurrent();action_head();attention_zoom();auxiliary()


def attention_zoom():
    fig,ax=plate('02f  Multi-head attention and feed-forward hidden layers',
        'Operator expansion shared by entity self-attention and directed cross-attention; 64 embedding channels split into four 16-d heads.',h=13)
    section(ax,.35,11.55,'A   FOUR PARALLEL ATTENTION HEADS')
    section(ax,9.55,11.55,'B   INSIDE ONE SCALED DOT-PRODUCT HEAD')
    # A bottom-to-top Transformer-style expansion, with separate Q/K/V affines.
    for x,label,col in ((1.1,'Query input',TEAL),(3.5,'Key input',BLUE),(5.9,'Value input',BLUE)):
        txt(ax,x+.65,5.95,label,10)
        op(ax,x,6.35,1.3,.6,'Linear 64→64',col,9)
        wire(ax,[(x+.65,6.15),(x+.65,6.35)])
        wire(ax,[(x+.65,6.95),(x+.65,7.25)])
        # Four visually separated channel slices, one per head.
        for j in range(4):matrix(ax,x+j*.32,7.25,.27,.6,'',col,rows=3,cols=1)
        txt(ax,x+.65,8.04,('Q' if x==1.1 else 'K' if x==3.5 else 'V')+'₁ … ₄: 16 channels each',8)
        wire(ax,[(x+.65,7.85),(x+.65,8.35)])
    for j in reversed(range(4)):
        op(ax,1.0+j*.12,8.35+j*.18,6.3,.6,'',PURPLE,10)
    txt(ax,4.15,8.65,'Scaled dot-product attention · 16-d channels per head',10)
    txt(ax,7.9,8.85,'4 heads',9)
    wire(ax,[(4.15,9.49),(4.15,9.8)])
    op(ax,2.65,9.8,3.,.55,'Concat [head₁; head₂; head₃; head₄]',GOLD,9)
    wire(ax,[(4.15,10.35),(4.15,10.65)])
    op(ax,2.65,10.65,3.,.55,'Output Linear 64→64',BLUE,10)
    txt(ax,6.8,10.08,'4 × 16 = 64',10)
    # One-head zoom: key length and query length remain distinct in cross-attention.
    txt(ax,10.2,6.15,'Qᵢ\nTq × 16',10);txt(ax,12.1,6.15,'Kᵢ\nTk × 16',10);txt(ax,15.8,6.15,'Vᵢ\nTk × 16',10)
    op(ax,10.35,6.9,2.0,.55,'MatMul QᵢKᵢᵀ',PURPLE,10)
    wire(ax,[(10.2,6.5),(10.2,6.7),(10.8,6.7),(10.8,6.9)])
    wire(ax,[(12.1,6.5),(12.1,6.9)])
    stages=[(7.85,'Scale by 1/√16',GOLD),(8.8,'Padding mask',RED),(9.75,'Softmax across Tk',TEAL)]
    end=7.45
    for yy,label,col in stages:
        wire(ax,[(11.35,end),(11.35,yy)]);op(ax,10.35,yy,2.,.55,label,col,9);end=yy+.55
    wire(ax,[(11.35,end),(11.35,10.65)]);op(ax,10.35,10.65,2.,.55,'MatMul AᵢVᵢ',PURPLE,10)
    wire(ax,[(15.8,6.5),(15.8,10.925),(12.35,10.925)])
    matrix(ax,13.3,8.3,1.5,1.3,'Aᵢ: Tq × Tk',TEAL,rows=6,cols=7)
    wire(ax,[(10.35,10.925),(9.3,10.925),(9.3,10.5)])
    txt(ax,9.3,10.15,'Output:\nTq × 16',10)
    wire(ax,[(12.35,10.025),(13.0,10.025),(13.0,8.95),(13.3,8.95)])
    txt(ax,14.75,7.3,'All cells are schematic.\nTk = 128 / 129 / 130\nfor the implemented contexts.',9)
    ax.plot([.35,17.65],[5.35]*2,c='#d9dfe7',lw=1)
    section(ax,.35,4.92,'C   ENTITY FEED-FORWARD SUBLAYER: EXPANSION AND CONTRACTION AT EACH TOKEN')
    txt(ax,.5,2.75,'y',12)
    op(ax,1.2,2.42,.65,.65,'LN',GOLD)
    wire(ax,[(.75,2.75),(1.2,2.75)]);wire(ax,[(1.85,2.75),(2.5,2.75)])
    # Representative units explicitly make the intermediate 256-wide layer visible.
    cols=[(2.65,64,6),(6.1,256,12),(9.55,64,6)]
    points=[]
    for x,width,count in cols:
        ys=np.linspace(1.65,3.85,count);points.append((x,ys))
        for yy in ys:ax.add_patch(Circle((x,yy),.065,fc=TEAL,ec=INK,lw=.7,zorder=5))
        txt(ax,x,1.25,f'{width} units',10)
    for (xa,ya),(xb,yb) in zip(points[:-1],points[1:]):
        for yy in ya:
            for zz in yb:ax.plot([xa,xb],[yy,zz],c='#c9ced8',lw=.4,zorder=1)
    txt(ax,4.35,3.95,'Linear 64→256',10);txt(ax,7.85,3.95,'Linear 256→64',10)
    txt(ax,6.1,.83,'GELU on the 256-d hidden layer',10)
    junction(ax,11.,2.75);wire(ax,[(9.7,2.75),(10.85,2.75)])
    wire(ax,[(.95,2.75),(.95,4.4),(11.,4.4),(11.,2.9)])
    wire(ax,[(11.15,2.75),(12.,2.75)])
    matrix(ax,12.,2.2,1.5,1.1,'128 × 64',BLUE)
    txt(ax,15.35,2.8,'The same MLP is applied\nindependently to each entity token.\nEach encoder layer has its own weights.',10)
    txt(ax,.35,.25,'Panel A shows the shared MHA mechanism. Entity self-attention uses Q/K/V from the same normalized input; cross-attention uses the sources in 02c.',8,'left',color=LINE)
    save(fig,'fig02f_attention_details')
