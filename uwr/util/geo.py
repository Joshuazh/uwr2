
#import numpy as np 
import math 
from autoray import numpy as anp 
#import numexpr as ne 

import logging 
logger=logging.getLogger(__name__)


    
def histogram2d(ras,decs,bins,weights=1,extend=0):
    '''
    extent, unit: rad
    get smallest range of edge_ra,edge_dec to cover all the data
    '''

    nbin_ra,nbin_dec=bins
    
    #ras=self.ras[iergest]
    #decs=self.decs[iergest]
    #bk=self.bks[iergest]
    
    ywidth=math.pi/nbin_dec
    ymin=float(anp.min(decs)-ywidth/2)
    ymax=float(anp.max(decs)+ywidth/2)
    ratio=1/min(anp.cos(ymin),anp.cos(ymax))
    yextend=int(anp.round(extend/ywidth))*ywidth
    ymin-=yextend
    ymax+=yextend 

    nbiny=int(anp.round((ymax-ymin)/ywidth))

    xwidth=2*math.pi/nbin_ra
    xmin=float(anp.min(ras))
    xmax=float(anp.max(ras))

    if xmax-xmin>math.pi:
        ras[ras>math.pi]=ras[ras>math.pi]-2*math.pi
        xmin=float(anp.min(ras))
        xmax=float(anp.max(ras))

    xmin-=xwidth/2
    xmax+=xwidth/2
    # xmin=float(np.min(ras)-xwidth/2)
    # xmax=float(np.max(ras)+xwidth/2)

    xextend=int(anp.round(extend/xwidth))*xwidth
    xmin-=xextend*ratio
    xmax+=xextend*ratio
    nbinx=int(anp.round((xmax-xmin)/xwidth))
    
    if isinstance(weights,int) and weights==1:
    #if weights==1:
        h2d,edge_ra,edge_dec=anp.histogram2d(ras,decs,bins=[nbinx,nbiny],range=[[xmin,xmax],[ymin,ymax]])
    else:
        h2d,edge_ra,edge_dec=anp.histogram2d(ras,decs,weights=weights,bins=[nbinx,nbiny],range=[[xmin,xmax],[ymin,ymax]])
    return h2d,edge_ra,edge_dec

def angle_wrap_at(angles,anglemax):
    sel=angles>=anglemax
    angles[sel]=angles[sel]-2*math.pi
    sel=angles<anglemax-2*math.pi 
    angles[sel]=angles[sel]+2*math.pi
    return angles

