
#import numpy as np 

from autoray import numpy as anp 
import numpy as np
import math 

from astropy import units as u
from astropy.time import Time 
from astropy.coordinates import SkyCoord, EarthLocation, AltAz
from astropy.coordinates.erfa_astrom import erfa_astrom, ErfaAstromInterpolator


#from . import xptool 

def distance(ras1_rad,decs1_rad,ras2_rad,decs2_rad):
    '''
    make sure, ras1_rad array-like
    '''

    xp=anp 
    return 2*xp.arcsin(xp.sqrt(xp.sin((decs1_rad-decs2_rad)/2)**2+xp.cos(decs1_rad)*xp.cos(decs2_rad)*xp.sin((ras1_rad-ras2_rad)/2)**2))




class theta_mjd(object):
    '''
    rough calculation
    for response use, so not 
    '''

    mjd_ratio=0.9972695

    mjd0_default=60000
    
    lat_lhaaso=np.deg2rad(29.357656306).item()
    lon_lhaaso=np.deg2rad(100.138794639).item()

    lhaaso_site = EarthLocation(
        lat=lat_lhaaso*u.rad,
        lon=lon_lhaaso*u.rad,
        height=4400*u.m)

    #_raoffset_total=(np.deg2rad(254.74066240188756))
    
    def __init__(self,mjd0=None) -> None:
        '''
        result will in range: mjd0, mjd+mjd_ratio
        '''
        self.mjd0=mjd0 
        if self.mjd0 is None:
            self.mjd0=self.mjd0_default

        self._raoffset_total=Time(self.mjd0,format="mjd",location=self.lhaaso_site).sidereal_time("apparent").rad

    def get_mjdlow(self,ras):
        raslhaaso=ras
        return self.ralhaaso2mjd(raslhaaso)
        #return self.mjd0+self.mjd_ratio/(2*math.pi)*(-self._raoffset_total)
        
    
    def get_obstime(self,decs,thetas):
        '''
        calculate period from minimum zenith angle to thetas    
        '''
        #xp=xptool.get_array_module(decs)
        xp=anp 
        dra=2*xp.arcsin(xp.sqrt((xp.sin(thetas/2)**2-xp.sin((decs-self.lat_lhaaso)/2)**2)/(xp.cos(decs)*xp.cos(self.lat_lhaaso))))
        return dra/(2*math.pi)*self.mjd_ratio


    def wrap_mjd(self,mjds,mjdend=None):
        '''
        return rangein (mjdend-self.mjd_raio, mjdend)
        '''
        if mjdend is None:
            mjdend=self.mjd0 

        #xp=xptool.get_array_module(mjds)
        xp=anp 
        #in some case, avoiding precision problem
        # wrong !!!
        '''
        mjd_max=np.max(mjds)
        mjd_min=np.min(mjds)
        mjd_len=mjd_max-mjd_min
        if mjd_len<self.mjd_ratio:
            offset=(self.mjd_ratio-mjd_len)/2
            mjdend=mjdend-offset
        '''
       
        mjds=mjds-xp.ceil((mjds-mjdend)/self.mjd_ratio)*self.mjd_ratio
        #sel=mjds<mjdbegin
        #mjds[sel]=mjds[sel]+self.mjd_ratio
        #sel=mjds>=mjdbegin+self.mjd_ratio
        #mjds[sel]=mjds[sel]-self.mjd_ratio
        return mjds
    
    def mjd2ralhaaso(self,mjds):
        '''
        output: 0, 2*math.pi
        '''
        #xp=xptool.get_array_module(mjds)
        ras_lhaaso=2*math.pi/self.mjd_ratio*(mjds-self.mjd0)+self._raoffset_total
        ras_lhaaso=ras_lhaaso-np.floor(ras_lhaaso/(2*math.pi))*2*math.pi
        return ras_lhaaso
    
    def is_theta_possible(self,thetas,decs):
        #xp=xptool.get_array_module(thetas)
        thetas_min=anp.abs(decs-self.lat_lhaaso)
        return thetas>thetas_min 

    def ralhaaso2mjd(self,ras_lhaaso):
        return self.mjd0+self.mjd_ratio/(2*math.pi)*(ras_lhaaso-self._raoffset_total)
    
    def dralhaaso_dmjd(self):
        return 2*math.pi/self.mjd_ratio

    def dmjd_dralhaaso(self):
        return 1/self.dralhaaso_dmjd()

    def mjd2theta(self,mjds,ras,decs):
        ras_lhaaso=self.mjd2ralhaaso(mjds)
        thetas=distance(ras_lhaaso,self.lat_lhaaso,ras,decs)
        return thetas 

    def dtheta_dmjd(self,mjds,ras,decs):
        #xp=xptool.get_array_module(mjds)
        xp=anp 

        ras_lhaaso=self.mjd2ralhaaso(mjds)
        dtemp_dralhaaso=xp.cos(decs)*xp.cos(self.lat_lhaaso)*xp.cos((ras_lhaaso-ras)/2)*xp.sin((ras_lhaaso-ras)/2)

        temp=xp.sin((decs-self.lat_lhaaso)/2)**2+xp.cos(decs)*xp.cos(self.lat_lhaaso)*xp.sin((ras-ras_lhaaso)/2)**2
        dtheta_dtemp=xp.sqrt(1/((1-temp)*temp))

        dtheta_mjd=dtheta_dtemp*dtemp_dralhaaso*self.dralhaaso_dmjd()

        return dtheta_mjd
        

    def theta2mjd(self,thetas,ras,decs):
        #xp=xptool.get_array_module(thetas)
        xp=anp
        with anp.errstate(invalid="ignore"):
            ras_lhaaso=ras+2*xp.arcsin(xp.sqrt((xp.sin(thetas/2)**2-xp.sin((decs-self.lat_lhaaso)/2)**2)/(xp.cos(decs)*xp.cos(self.lat_lhaaso))))

        mjds=self.ralhaaso2mjd(ras_lhaaso)
        return mjds 

    
    def dmjd_dtheta(self,thetas,decs):            
        '''
        dmjd/dtheta
        '''
        #xp=xptool.get_array_module(thetas)
        xp=anp
        temp=(xp.cos(decs-self.lat_lhaaso)-xp.cos(thetas))*(xp.cos(decs+self.lat_lhaaso)+xp.cos(thetas))

        with xp.errstate(invalid="ignore"):    
            temp=xp.sqrt(temp)
        with xp.errstate(divide="ignore"):
            dralhaaso_dtheta=xp.sin(thetas)/temp

        dmjd_dtheta=self.dmjd_dralhaaso()*dralhaaso_dtheta
        return dmjd_dtheta




class theta_mjd_grb(theta_mjd):
    '''
    precious
    '''

    _mjd_pivot=60000
    mjd_ratio=0.9972695
    def __init__(self,ra0,dec0,mjdbegin,mjdend) -> None:
        '''
        mjdlow  ->  mjdhigh
        '''

        assert mjdend>mjdbegin,f"mjdend should be larger than mjdbegin, {mjdend} {mjdbegin} "
        assert mjdend-mjdbegin<self.mjd_ratio*1.1,f"mjdbegin mjdend should be less than self.mjd_ratio, {mjdend} {mjdbegin} "

        super().__init__(mjdbegin)

        self.ra0=ra0
        self.dec0=dec0
        self._mjdbegin=mjdbegin
        self._mjdend=mjdend

        self._thetabegin=None 
        self._thetaend=None 

        self._thetalow=None 
        self._thetahigh=None 
        
        self._thetamin_period=None 
        self._thetamax_period=None 

        #self._mjd_pivot=60000
        self._mjdlow=None  #almost most close to (mjdbegin,mjdend)
        self._mjdhigh=None  

        

        self._init()

    
    def _init(self):
        mjdlow_rough=super().get_mjdlow(self.ra0)
        mjdlow_rough=super().wrap_mjd(mjdlow_rough,mjdend=self._mjdbegin+0.5*self.mjd_ratio)
        #mjdlow_rough=super().wrap_mjd(mjdlow_rough,mjdend=mjdlow_rough+0.5*self.mjd_ratio)

        lat_lhaaso=np.deg2rad(29.357656306)
        if np.abs(lat_lhaaso-self.dec0)<np.deg2rad(15):
            mjd0=mjdlow_rough-100/86400
            mjd1=mjdlow_rough+100/86400
        elif np.abs(lat_lhaaso-self.dec0)<np.deg2rad(30):
            mjd0=mjdlow_rough-500/86400
            mjd1=mjdlow_rough+500/86400
        else:
            mjd0=mjdlow_rough-1000/86400
            mjd1=mjdlow_rough+1000/86400

        def shorter_range(mjd0,mjd1):
            np=anp 

            mjds=np.linspace(mjd0,mjd1,100)
            with erfa_astrom.set(ErfaAstromInterpolator(100*u.s)):
                ps=SkyCoord(ra=self.ra0*u.rad,dec=self.dec0*u.rad).transform_to(AltAz(location=self.lhaaso_site,obstime=Time(mjds,format="mjd")))
            alts=ps.alt.rad 
            dalts=np.diff(alts)
            indexes=np.argwhere(dalts[:-1]*dalts[1:]<0)
            
            if len(indexes)==0:
                thetas=math.pi/2-alts
                if thetas[0]>thetas[1]:
                    mjd0=mjd1-1/86400
                    mjd1=mjd0+500/86400
                else:
                    mjd1=mjd0+1/86400
                    mjd0=mjd1-500/86400

                return shorter_range(mjd0,mjd1)
        
            assert len(indexes)==1,f"len(indexes)!=1  {len(indexes)}"

            index=indexes[0,0]+1
            mjd0=mjds[index-1]
            mjd1=mjds[index+1]
            if mjd1-mjd0<1/86400*0.1:
                return mjd0,mjd1
            else:
                return shorter_range(mjd0,mjd1)
            
            
        mjd0,mjd1=shorter_range(mjd0,mjd1)
        mjdlow=(mjd0+mjd1)/2
        self._mjdlow=mjdlow

        mjdrough=mjdlow+0.5*self.mjd_ratio
        mjd0,mjd1=shorter_range(mjdrough-100/86400,mjdrough+100/86400)
        self._mjdhigh=(mjd0+mjd1)/2

        with erfa_astrom.set(ErfaAstromInterpolator(100*u.s)):
            ps=SkyCoord(ra=self.ra0*u.rad,dec=self.dec0*u.rad).transform_to(AltAz(location=self.lhaaso_site,obstime=Time([self._mjdbegin,self._mjdend,self._mjdlow,self._mjdhigh],format="mjd")))

        self._thetabegin,self._thetaend,self._thetalow,self._thetahigh=math.pi/2-ps.alt.rad 

        assert self._mjdhigh>self._mjdend,f"Error, not implemented, cannot deal with such a period {self._mjdbegin} {self._mjdend} {self._mjdlow}  {self._mjdhigh}"

        if self._mjdlow>self._mjdend or self._mjdlow<self._mjdbegin:
            self._thetamin_period=min(self._thetabegin,self._thetaend)
            self._thetamax_period=max(self._thetabegin,self._thetaend)
            
        else:
            self._thetamin_period=self._thetalow 
            self._thetamax_period=max(self._thetabegin,self._thetaend)



    def get_mjdlow(self):
        '''theta at mjdlow is the smallest'''
        return self._mjdlow

    def get_mjdhigh(self):
        return self._mjdhigh
    
    def get_thetalow(self):
        return self._thetalow
    
    def get_thetahigh(self):
        return self._thetahigh
    

    def get_thetamax_period(self):
        return self._thetamax_period

    def get_thetamin_period(self):
        return self._thetamin_period
    

    def get_mjdbegin(self):
        return self._mjdbegin
    def get_mjdend(self):
        return self._mjdend

    def get_thetabegin(self):
        return self._thetabegin
    
    def get_thetaend(self):
        return self._thetaend 

    def theta_trans(self,thetas,precision=1/86400):
        '''
        result is in    (self._mjdlow,self.mjdhigh)
        return   mjds, dmjd_dtheta
        '''

        np=anp 
        #xp=xptool.get_array_module(thetas)
        #thetas=xptool.asnumpy(thetas)
        #if xp is not np:
        #    thetas=thetas.get()


        mjds_rough=super().theta2mjd(thetas,self.ra0,self.dec0)
        theta_medien=(self._thetahigh+self._thetalow)
        sel=np.isnan(mjds_rough) & (thetas>theta_medien)
        mjds_rough[sel]=self._mjdhigh 
        sel=np.isnan(mjds_rough) & (thetas<theta_medien)
        mjds_rough[sel]=self._mjdlow

        mjds_rough=super().wrap_mjd(mjds_rough,mjdend=self._mjdhigh)


        indexes_theta=np.argsort(mjds_rough)
        thetas_inter=thetas[indexes_theta]
        mjds_rough_inter=mjds_rough[indexes_theta]


        nsplit=int((mjds_rough_inter[-1]-mjds_rough_inter[0])/(5000*precision))+1
        if nsplit==1:
            list_thetas_inter=[thetas_inter]
        else:
            temp_edge_mjd=np.linspace(mjds_rough_inter[0],mjds_rough_inter[-1],nsplit+1)[1:-1]
            index_temp=np.searchsorted(mjds_rough_inter,temp_edge_mjd,side="right")-1
            list_thetas_inter=np.array_split(thetas_inter,index_temp)


        list_mjds=[]
        list_dmjd_dtheta=[]


        for thetas_item in list_thetas_inter:
            if len(thetas_item)==0:
                continue;
            
            temp=super().theta2mjd(np.array([thetas_item[0],thetas_item[-1]]),self.ra0,self.dec0)
            mjd0,mjd1=super().wrap_mjd(temp,mjdend=self._mjdhigh)

            mjd0=max(self._mjdlow,mjd0-1300/86400)
            mjd1=min(self._mjdhigh,mjd1+1300/86400)
            mjds_sub=np.linspace(mjd0,mjd1,int((mjd1-mjd0)/precision)+1)
            thetas_sub=self.mjd2theta(mjds_sub)

            width_mjd_sub=np.diff(mjds_sub)
            width_theta_sub=np.diff(thetas_sub)
            indexes_sub=np.searchsorted(thetas_sub,thetas_item,side="right")-1
            dmjd_dtheta=width_mjd_sub[indexes_sub]/width_theta_sub[indexes_sub]
            
            mjds_sub_out=mjds_sub[indexes_sub]+dmjd_dtheta*(thetas_item-thetas_sub[indexes_sub])
            list_mjds.append(mjds_sub_out)
            list_dmjd_dtheta.append(dmjd_dtheta)
        
        mjds_out=np.concatenate(list_mjds)
        dmjd_dtheta_out=np.concatenate(list_dmjd_dtheta)


        mjds_extern=np.empty_like(mjds_out)
        mjds_extern[indexes_theta]=mjds_out 
        
        dmjd_dtheta_extern=np.empty_like(dmjd_dtheta_out)
        dmjd_dtheta_extern[indexes_theta]=dmjd_dtheta_out

        return mjds_extern ,dmjd_dtheta_extern


    def dtheta_dmjd(self,mjds,ras,decs):
        ''' not test'''
        xp=anp 

        ras_lhaaso=self.mjd2ralhaaso(mjds)
        dtemp_dralhaaso=xp.cos(decs)*xp.cos(self.lat_lhaaso)*xp.cos((ras_lhaaso-ras)/2)*xp.sin((ras_lhaaso-ras)/2)

        temp=xp.sin((decs-self.lat_lhaaso)/2)**2+xp.cos(decs)*xp.cos(self.lat_lhaaso)*xp.sin((ras-ras_lhaaso)/2)**2
        dtheta_dtemp=xp.sqrt(1/((1-temp)*temp))

        dtheta_mjd=dtheta_dtemp*dtemp_dralhaaso*self.dralhaaso_dmjd()

        return dtheta_mjd
    
    # def dtheta_dmjd_with_problem(self,mjds,precision=1/86400):
    #     indexes_inter=np.argsort(mjds)
    #     mjds_inter=mjds[indexes_inter]

    #     nsplit=int((mjds_inter[-1]-mjds_inter[0])/(5000*precision))+1
    #     if nsplit==1:
    #         list_mjds_inter=[mjds_inter]
    #     else:
    #         temp_edge_mjd=np.linspace(mjds_inter[0],mjds_inter[1],nsplit+1)[1:-1]
    #         index_temp=np.searchsorted(mjds_inter,temp_edge_mjd,side="right")-1
    #         list_mjds_inter=np.array_split(mjds_inter,index_temp)
        
    #     list_dtheta_dmjd=[]

    #     for mjds_inter_item in list_mjds_inter:
    #         mjd0=mjds_inter_item[0]-precision/3
    #         mjd1=mjds_inter_item[-1]+precision/3
    #         mjdlen=mjd1-mjd0 
    #         mjds_sub=np.linspace(mjd0,mjd1,int(mjdlen/precision)+1+1)
    #         #mjds_use=np.concatenate([np.array([mjd0]),mjds_inter_item,np.array([mjd1])])
    #         thetas_sub=self.mjd2theta(self,mjds_sub,precision=precision)
            
    #         width_mjds_sub=np.diff(mjds_sub)
    #         width_thetas_sub=np.diff(thetas_sub)
    #         indexes_sub=np.searchsorted(mjds_sub,mjds_inter_item,side="right")-1

    #         dtheta_dmjd_item=thetas_sub[indexes_sub]+(mjds_inter_item-mjds_sub[indexes_sub])*width_thetas_sub/width_mjds_sub
    #         list_dtheta_dmjd.append(dtheta_dmjd_item)
        
    #     dtheta_dmjd_inter=np.concatenate(list_dtheta_dmjd)

    #     dtheta_dmjd_extern=np.empty_like(dtheta_dmjd_inter)
    #     dtheta_dmjd_extern[indexes_inter]=dtheta_dmjd_inter

    #     return dtheta_dmjd_extern




    def mjd2theta(self,mjds):    
        with erfa_astrom.set(ErfaAstromInterpolator(100*u.s)):
            ps=SkyCoord(ra=self.ra0*u.rad,dec=self.dec0*u.rad).transform_to(AltAz(location=self.lhaaso_site,obstime=Time(mjds,format="mjd"))) 
        thetas=math.pi/2-ps.alt.rad 
        return thetas 
    

class dist_theta(theta_mjd):
    def __init__(self,mjd0=None,alive=None):
        assert  alive is not None,f"alive must not None"
        super().__init__(mjd0=mjd0)

        self.alive=alive

    def dist(self,thetas,ra0,dec0):
        '''
        return dsec/dtheta
        '''
        
        #return self.dmjd_dtheta(thetas,ra=ra0,dec=dec0)*86400
        pass


