from abc import ABC,abstractmethod



import numpy as np

import os 
import json 

#import cartopy.crs as ccrs
import scipy 
import scipy.ndimage
import uproot 


from . import _core
from ..util import umath 

import logging
logger=logging.getLogger(__name__)


        
class selector(_core.base_selector_binned):
    def __init__(self,ibins_ergest=None,ibins_sec=None):
        super().__init__(ibins_ergest,ibins_sec)
    def set_fun_sel(self,fun_sel):

        r'''
        def fun(ibins_ergest,ibins_sec):
            pass
        
        '''

    
        self._fun_sel=fun_sel


class bk_grb(object):
    @staticmethod
    def get_h2d_from_data(data_evt_bk,edge_ergest,edge_sec,ra0,dec0,dr,secmin_off=None,secmax_off=None,dr_off=None):
        r'''
        ergest ra dec sec
        '''
        data_evt_bk=data_evt_bk.copy()
        if secmin_off is None:
            secmin_off=edge_sec[0]
        if secmax_off is None:
            secmax_off=edge_sec[-1]
        if dr_off is None:
            dr_off=dr
            #dr_off=dr+np.deg2rad(2)

        drs=umath.distance(data_evt_bk["ra"],data_evt_bk["dec"],ra0,dec0)

        angle_solid_off=2*np.pi*(1-np.cos(dr_off))
        angle_solid=2*np.pi*(1-np.cos(dr))
        sel=drs<dr_off

        ergests=data_evt_bk["ergest"][sel]
        secs=data_evt_bk["sec"][sel]
        ws=data_evt_bk["weight"][sel]
        del data_evt_bk

        if (np.min(np.diff(edge_sec))>200).all():
            h2d_bk,_,_=np.histogram2d(ergests,secs,bins=[edge_ergest,edge_sec],weights=ws,density=False)
            h2d_bk_err2,_,_=np.histogram2d(ergests,secs,bins=[edge_ergest,edge_sec],weights=ws**2,density=False)
            h2d_bk_err=np.sqrt(h2d_bk_err2)
        else:
            sec_last_off=secmax_off-secmin_off
            n=int(sec_last_off/20)+1
            edge_sec_off=np.linspace(secmin_off,secmax_off,n+1,endpoint=True)
            width_sec_off=sec_last_off/n
            #width_sec_off=np.diff(edge_sec_off)

            h2d,_,_=np.histogram2d(ergests,secs,bins=[edge_ergest,edge_sec_off],weights=ws,density=False)
            h2d_density=h2d/(width_sec_off)

            h2d_w2,_,_=np.histogram2d(ergests,secs,bins=[edge_ergest,edge_sec_off],weights=ws**2,density=False)
            
            n_window_smooth=21
            window_smooth=np.ones(n_window_smooth)/n_window_smooth
            h2d_density_smooth=scipy.ndimage.convolve1d(h2d_density,window_smooth,axis=1,mode="nearest")

            window_smooth_for_w2=np.ones(n_window_smooth)
            h2d_w2_smooth=scipy.ndimage.convolve1d(h2d_w2,window_smooth_for_w2,axis=1,mode="nearest")
            h2d_w_density_smooth=np.sqrt(h2d_w2_smooth)/(width_sec_off*n_window_smooth)

            h2d_bk=np.empty(shape=(len(edge_ergest)-1,len(edge_sec)-1))
            h2d_bk_err=np.empty_like(h2d_bk)
            
            width=np.diff(edge_sec)
            centers=edge_sec[:-1]+np.diff(edge_sec)/2
            for i in range(len(edge_ergest)-1):
                indexes=np.searchsorted(edge_sec_off,centers)-1
                h2d_bk[i]=h2d_density_smooth[i,indexes]*width
                h2d_bk_err[i]=h2d_w_density_smooth[i,indexes]*width
                #h2d_bk_err2[i]=h2d_w2_density_smooth[i,indexes]*(width**2)
            
            #h2d_bk_err=np.sqrt(h2d_bk_err2)
            #data_evt_bk=data_evt_bk[sel]
            
        h2d_bk=h2d_bk*(angle_solid/angle_solid_off)
        h2d_bk_err=h2d_bk_err*(angle_solid/angle_solid_off)
        return h2d_bk,h2d_bk_err



class data_grb(_core.base_data_binned):

    def __init__(self,path):
        super().__init__()

        self._name="data_grb"
        self._path=path 

        self._config_nergest=None 

        self._selectors={
            "circle_sel":[],
            "circle_del":[],
            "edge_ergest":None,
            "edge_sec":None,

            "func_sel":None
        }
        self._is_selected=False 
        self._is_include_change=True 

        self._detector="wcda"# only 'wcda'

        self._load_config()


    @classmethod
    def from_dataset(cls,path):
        obj=cls(path)
        return obj 
    
    def _load_config(self):
        infile=self._path+"/config.json"
        with open(infile) as fin:
            config=json.load(fin)
        self._config=config

        infile=self._path+"/data.root"
        with uproot.open(infile) as fin:
            config_mjdbegin=fin["header"]["mjdbegin"].array(library="np")[0]
            config_mjdend=fin["header"]["mjdend"].array(library="np")[0]
            config_mjd0=fin["header"]["mjd0"].array(library="np")[0]

            config_ra0=fin["header"]["ra0"].array(library="np")[0]
            config_dec0=fin["header"]["dec0"].array(library="np")[0]
            config_dr=fin["header"]["dr"].array(library="np")[0]

            config_ergestmin=fin["header"]["ergestmin"].array(library="np")[0]
            config_ergestmax=fin["header"]["ergestmax"].array(library="np")[0]
            
        self._config["mjdbegin"]=config_mjdbegin
        self._config["mjdend"]=config_mjdend
        self._config["mjd0"]=config_mjd0
        self._config["ra0"]=config_ra0
        self._config["dec0"]=config_dec0
        self._config["dr"]=config_dr
        self._config["ergestmin"]=config_ergestmin
        self._config["ergestmax"]=config_ergestmax
        

    def _load_data(self):
        if self._is_selected:
            return 
        
        need_laod_from_disk=(self._ibins is None) or (self._is_include_change)
        if need_laod_from_disk:
            return NotImplemented
        
        ---------------------





    def __init__(self,name_dataset,edge_ergest=5,edge_sec=10,mjd0=None,ra0=None,dec0=None,dr=None,dr_off=None):
        super().__init__(name_dataset)
        
        #self.name=name_dataset
        #self.alpha_bk=self.config["config"]["alpha_bk"]
        
        with open(os.path.join(self.config["path"],"grbinfo.json")) as fin:
            grbinfo=json.load(fin)

        self.config["grbinfo"]=grbinfo

        self.mjd0=mjd0 
        self.ra0=ra0 
        self.dec0=dec0 
        self.dr=dr
        self.dr_off=dr_off

        self.config_edge=[edge_ergest,edge_sec]


    # @property
    # def config_edge(self):
    #     return self._config_edge
    
    # @config_edge.setter
    # def config_edge(self,value):
    #     if value is None:
    #         self._config_edge=None 
    #     elif self.device=="cpu":
    #         self._config_edge=[np.asanyarray(item) for item in value]
    #     elif self.device=="gpu":
    #         self._config_edge=[xptool.xp.asanyarray(item) for item in value]
    #     else:
    #         raise NotImplementedError

    @property 
    def edge_ergest(self):
        return self.config_edge[0]
    
    @property
    def edge_sec(self):
        return self.config_edge[1]
        #------------
    
    @property
    def ergestmin(self):
        edge_ergest=self.edge_ergest
        if isinstance(edge_ergest,int):
            return -np.inf 
        else:
            if self.ibins is not None:
                return float(edge_ergest[self.ibins[0][0]])
            else:
                return float(edge_ergest[0])
        
        
    @property
    def ergestmax(self):
        edge_ergest=self.edge_ergest
        if isinstance(edge_ergest,int):
            return np.inf
        else:
            if self.ibins is not None:
                return float(edge_ergest[self.ibins[0][-1]+1])
            else:
                return float(edge_ergest[-1])
        
    
    @property
    def secmin(self):
        edge_sec=self.edge_sec 
        if isinstance(edge_sec,int):
            return -np.inf 
        else:
            if self.ibins is not None:
                return float(edge_sec[self.ibins[1][0]])
            else:
                return float(edge_sec[0])
        
    @property
    def secmax(self):
        edge_sec=self.edge_sec
        if isinstance(edge_sec,int):
            return np.inf 
        else:
            if self.ibins is not None:
                return float(edge_sec[self.ibins[1][-1]+1])
            else:
                return float(edge_sec[-1])
    

    def _load(self):
        
        if self.mjd0 is None:
            self.mjd0=self.config["grbinfo"]["mjd0"]
            from astropy.time import Time 
            logger.info(f"mjd0 is unset, use mjd0 from grbinfo.json: {self.mjd0}, {Time(self.mjd0,format='mjd').isot}")
        if self.ra0 is None:
            self.ra0=self.config["grbinfo"]["ra0"]
            logger.info(f"ra0 is unset, use ra0 from grbinfo.json: {np.rad2deg(self.ra0):.4f} deg")
        if self.dec0 is  None:
            self.dec0=self.config["grbinfo"]["dec0"]
            logger.info(f"dec0 is unset, use dec0 from grbinfo.json: {np.rad2deg(self.dec0):.4f} deg")
        if self.dr is None:
            self.dr=np.deg2rad(3)
            logger.info(f"dr is unset, use 3 degree as default: {np.rad2deg(self.dr):.4f} deg")


        infile=os.path.join(self.config["path"],"data.root")

        aliases={"sec":f"(mjd-{self.mjd0})*86400"}
        

        secbegin=self.secmin
        secend=self.secmax

        #++++++++++++++
        with uproot.open(infile) as fin:
            config_mjdbegin=fin["header"]["mjdbegin"].array(library="np")[0]
            config_mjdend=fin["header"]["mjdend"].array(library="np")[0]
            config_secbegin=(config_mjdbegin-self.mjd0)*86400
            config_secend=(config_mjdend-self.mjd0)*86400

        secmin_off=max(secbegin-200,config_secbegin)
        secmax_off=min(secend+200,config_secend)

        # secmin_off=secbegin-200
        # secmax_off=secend+200

        
        cut=""
        if (secbegin != -np.inf):
            cut+=f"&(sec>={secmin_off})"
        if secend != np.inf:
            cut+=f"&(sec<{secmax_off})"
        if not isinstance(self.edge_ergest,int):
            if self.edge_ergest[0] != -np.inf:
                cut+=f"&(ergest>={self.edge_ergest[0]})"
            if self.edge_ergest[-1] != np.inf:
                cut+=f"&(ergest<{self.edge_ergest[-1]})"

        if cut=="":
            cut=None
        else:
            cut=cut[1:]# delete '&'

        # if (secbegin != -np.inf) and (secend != np.inf):
        #     cut=f"(sec>={secbegin}) & (sec<{secend})"
        # elif (secbegin != -np.inf) and (secend == np.inf):
        #     cut=f"(sec>={secbegin}) "
        # elif (secbegin == -np.inf) and (secend != np.inf):
        #     cut=f" (sec<{secend})"
        # else:
        #     cut=None

        temp=uproot.open(infile)["wcdaevent_on"].arrays(["ergest","sec","ra","dec"],aliases=aliases,cut=cut,library="np")
        drs=umath.distance(temp["ra"],temp["dec"],self.ra0,self.dec0)
        sel=drs<self.dr 
        data_on={
            "ergest":temp["ergest"][sel],
            "sec":temp["sec"][sel]
        }
        del temp
    

        data_bk=uproot.open(infile)["wcdaevent_bk"].arrays(["ergest","sec","ra","dec","weight"],aliases=aliases,cut=cut,library="np")
        #drs=umath.distance(temp["ra"],temp["dec"],self.ra0,self.dec0)
        #sel=drs<self.dr 
        # data_bk={
        #     "ergest":temp["ergest"][sel],
        #     "sec":temp["sec"][sel],
        #     "weight":temp["weight"][sel]
        # }
        

        if isinstance(self.config_edge[1],int):
            assert data_bk["sec"].size>0,f"cannot determine edge_sec, no bk events"

            nbin_sec=self.config_edge[1]
            hist=np.histogram(data_bk["sec"],weights=data_bk["weight"],bins=1000)
            dist=scipy.stats.rv_histogram(hist,density=False)
            edge_sec=dist.ppf(np.linspace(0,1,nbin_sec+1,endpoint=True))
            #edge_sec[0]=
            #edge_sec[-1]=self.secend
            
            edge_sec[0]=min(np.min(data_bk["sec"]),np.min(data_on["sec"]))*(1-2*np.finfo(np.float64).eps)
            edge_sec[-1]=max(np.max(data_bk["sec"]),np.max(data_on["sec"]))*(1+2*np.finfo(np.float64).eps)
            self.config_edge[1]=edge_sec
            logger.info(f"edge_sec is integer, use {edge_sec} bins to set edge_sec")

        
        if isinstance(self.config_edge[0],int):
            assert data_bk["sec"].size>0,f"cannot determine edge_ergest, no bk events"

            nbin_ergest=self.config_edge[0]
            hist=np.histogram(data_bk["ergest"],weights=data_bk["weight"],bins=1000)
            dist=scipy.stats.rv_histogram(hist,density=False)
            edge_ergest=dist.ppf(np.linspace(0,1,nbin_ergest+1,endpoint=True))
            edge_ergest[0]=min(np.min(data_bk["ergest"]),np.min(data_on["ergest"]))-0.5
            edge_ergest[-1]=max(np.max(data_bk["ergest"]),np.max(data_on["ergest"]))+0.5
            
            self.config_edge[0]=edge_ergest
            logger.info(f"edge_ergest is integer, use {edge_ergest} bins to set edge_ergest")
        
        if self.dr_off is None:
            ratemp=self.config["grbinfo"]["ra0"]
            dectemp=self.config["grbinfo"]["dec0"]
            drtemp=umath.distance(self.ra0,self.dec0,ratemp,dectemp)
            self.dr_off=self.dr+max(np.deg2rad(2)-drtemp,0)
            logger.info(f"dr_off is unset, use dr_off={np.rad2deg(self.dr_off):.4f} deg")

        hnd_bk,hnd_bk_err=bk_grb.get_h2d_from_data(data_bk,self.edge_ergest,self.edge_sec,self.ra0,self.dec0,self.dr,secmin_off=secmin_off,secmax_off=secmax_off,dr_off=self.dr_off)
        hnd_bk_err2=hnd_bk_err**2

        self.hnd_bk=hnd_bk
        self.hnd_bk_err2=hnd_bk_err2

        # self.hnd_bk,_,_=np.histogram2d(data_bk["ergest"],data_bk["sec"],bins=self.config_edge,weights=data_bk["weight"])

        # self.hnd_bk_err2,_,_=np.histogram2d(data_bk["ergest"],data_bk["sec"],bins=self.config_edge,weights=data_bk["weight"]**2)
            
        # del data_bk 
        

        self.hnd_on,_,_=np.histogram2d(data_on["ergest"],data_on["sec"],bins=self.config_edge)
        del data_on

        return True 



if __name__=="__main__":
    import uwr
    import os 
    from uwr.datasets import dataset_grb
    import matplotlib.pyplot as plt 
    from uwr.util import umath 

    name_dataset="GRB221009A_hand"
    path=os.path.join(uwr.__path__[0],"test","responses",name_dataset)
    dataset=dataset_grb(name_dataset,edge_ergest=5,edge_sec=10)
    dataset.load()

    
