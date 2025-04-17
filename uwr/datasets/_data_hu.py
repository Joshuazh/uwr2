from abc import ABC,abstractmethod
import copy
import os 
import uproot 
import autoray
from autoray import numpy as anp
import numpy as np 

# import sys 
# import os 
# import json 
# import gc 

# import cartopy.crs as ccrs
# import scipy 


# import matplotlib.pyplot as plt
# import matplotlib


from .. import util 
from . import _core


import logging
logger=logging.getLogger(__name__)


def nonzero_space(ras,decs,circles_sel,circles_del):
    import autoray
    backend=autoray.infer_backend(ras)
    if backend=="torch":
        return _nonzero_space_torch(ras,decs,circles_sel,circles_del)
    
    shape=np.broadcast_shapes(np.shape(ras),np.shape(decs))

    if len(circles_sel)==0:
        sel=np.ones(shape,dtype=bool)
    else:
        sel=np.zeros(shape,dtype=bool)
        #circle=self.circles_sel[0]
        #sel=(util.math.distance(ras,decs,circle[0],circle[1])<circle[2])
        for circle in circles_sel:
            sel=sel | (util.umath.distance(ras,decs,circle[0],circle[1])<=circle[2])

    if len(shape)==2:
        ira,idec=np.nonzero(sel)
        ras_sel=ras[ira,0]
        decs_sel=decs[0,idec]
        isel=np.ravel_multi_index((ira,idec),shape)
    else:#len()==1
        isel,=np.nonzero(sel)
        ras_sel=ras[sel]
        decs_sel=decs[sel]

    sel_sel=np.ones_like(ras_sel,dtype=bool)
    for circle in circles_del:
        sel_sel=sel_sel | (util.umath.distance(ras_sel,decs_sel,circle[0],circle[1])>circle[2])

    
    indexes=isel[sel_sel]
    shape=np.broadcast_shapes(ras.shape,decs.shape)
    index_ra,index_dec= np.unravel_index(indexes,shape)
    return index_ra,index_dec


def _nonzero_space_torch(ras,decs,circles_sel,circles_del):
    shape=np.broadcast_shapes(np.shape(ras),np.shape(decs))

    if len(circles_sel)==0:
        sel=np.ones(shape,dtype=bool)
    else:
        sel=np.zeros(shape,dtype=bool)
        #circle=self.circles_sel[0]
        #sel=(util.math.distance(ras,decs,circle[0],circle[1])<circle[2])
        for circle in circles_sel:
            sel=sel | (util.umath.distance(ras,decs,circle[0],circle[1])<=circle[2])

    if len(shape)==2:
        ira,idec=np.nonzero(sel,as_tuple=True)
        ras_sel=ras[ira,0]
        decs_sel=decs[0,idec]
        isel=np.ravel_multi_index((ira,idec),shape)
    else:#len()==1
        isel,=np.nonzero(sel,as_tuple=True)
        ras_sel=ras[sel]
        decs_sel=decs[sel]

    sel_sel=np.ones_like(ras_sel,dtype=bool)
    for circle in circles_del:
        sel_sel=sel_sel | (util.umath.distance(ras_sel,decs_sel,circle[0],circle[1])>circle[2])

    
    indexes=isel[sel_sel]
    shape=np.broadcast_shapes(ras.shape,decs.shape)
    index_ra,index_dec= np.unravel_index(indexes,shape)
    return index_ra,index_dec

class data_hu(_core.base_data_binned):
    r'''
    auto load data from disk
    '''

    def __init__(self,path):
        super().__init__()
        self._name=os.path.basename(path)

        
        # config in ./config.json
        self._path=path
        #self._config=None
        

        # managed by _load_config        

        self._detector=None # "wcda" or "km2a"
        # for wcda
        self._detector_h1d_ra_lhaaso=None
        self._detector_edge_ra_lhaaso=None 

        # for km2a
        self._detector_transit=None


        # bin width in space_obs
        # initialized in self._load_config
        self._config_nergest=None # integer
        self._config_nbin_ra=None # 2 pi
        self._config_nbin_dec=None # pi
        # self._ibins: [iergest,ra,dec], defined in _core.base

        # managed by _load_data
        #         
        # selectors going to applied to  dataset in disk
        # circle_sel: [ra0,dec0,dr]
        # circle_del: [ra0,dec0,dr]
        # iergest: [1,2,3]
        # func: lambda iergest,ras,decs: (ras>0) & (decs>0)
        self._selectors={
            "circle_sel":[],
            "circle_del":[],
            "iergest_sel":None,#list of integer
            "func_sel":None
        }

        # indicate whether the data is loaded and selected
        self._is_selected=False 
        # indicate whether the data need to be reloaded from disk
        self._is_include_changed=True


        self._load_config()

    @classmethod
    def from_dataset(cls,path):
        obj=cls(path)
        return obj
    
    @property 
    def config_nergest(self):
        return self._config_nergest
    @property
    def config_nbin_ra(self):
        return self._config_nbin_ra
    @property
    def config_nbin_dec(self):
        return self._config_nbin_dec
    
    @property
    def hnd_on(self):
        self._load_data()
        return self._hnd_on
    
    @property
    def hnd_bk(self):
        self._load_data()
        return self._hnd_bk
    @property
    def hnd_valid(self):
        self._load_data()
        return self._hnd_valid
    @property
    def hnd_bk_err2(self):
        self._load_data()
        return self._hnd_bk_err2
    
    @property
    def edge_ra(self):
        self._load_data()

        index_temp=self._ibins[1]# must be continuous
        if self._backend=="torch":
            try:
                return copy.deepcopy(anp.linspace(0,2*np.pi,self._config_nbin_ra+1,like=self._backend,device=self._device)[index_temp[0]:index_temp[-1]+2])
            except Exception as e:
                print("hah")
        else:
            return copy.deepcopy(anp.linspace(0,2*np.pi,self._config_nbin_ra+1,like=self._backend)[index_temp[0]:index_temp[-1]+2])

        # index_temp=anp.append(index_temp,index_temp[-1]+1)
        # return anp.linspace(0,2*np.pi,self._config_nbin_ra+1,like=self._backend)[index_temp]
    @property
    def edge_dec(self):
        self._load_data()

        index_temp=self._ibins[2]# must be continuous
        if self._backend=="torch":
            return copy.deepcopy(anp.linspace(-np.pi/2,np.pi/2,self._config_nbin_dec+1,like=self._backend,device=self._device)[index_temp[0]:index_temp[-1]+2])
        else:
            return copy.deepcopy(anp.linspace(-np.pi/2,np.pi/2,self._config_nbin_dec+1,like=self._backend)[index_temp[0]:index_temp[-1]+2])
    
        # index_temp=anp.append(index_temp,index_temp[-1]+1)
        # return anp.linspace(-np.pi/2,np.pi/2,self._config_nbin_dec+1,like=self._backend)[index_temp]
        
    # return copy
    @property
    def center_ra(self):
        self._load_data()
        temp=self.edge_ra
        return (temp[:-1]+temp[1:])/2
    @property
    def center_dec(self):
        self._load_data()
        temp=self.edge_dec
        return (temp[:-1]+temp[1:])/2
    @property
    def iergests(self):
        self._load_data()
        return copy.deepcopy(self._ibins[0])
        #return self._ibins[0].copy()
    

    def _compress(self):
        return super()._compress()
    
    def __getitem__(self, indexes):
        self._compress()
        
        indexes=tuple(slice(item,item+1,1)  if isinstance(item,int) else item for item in indexes)

        # a optimized version campared to __getitem__ in _core.base
        obj=self.__class__(self._path)
        obj._name=self._name
        
        obj._selectors=copy.deepcopy(self._selectors)
        obj._is_include_changed=self._is_include_changed
        obj._is_selected=self._is_selected

        obj._hnd_on=copy.deepcopy(self._hnd_on[indexes])
        obj._hnd_bk=copy.deepcopy(self._hnd_bk[indexes])
        if self._hnd_bk_err2 is not None:
            obj._hnd_bk_err2=copy.deepcopy(self._hnd_bk_err2[indexes])
        if self._hnd_valid is not ...:
            obj._hnd_valid=copy.deepcopy(self._hnd_valid[indexes])
        
        def select_ibins(ibins_input,indexes_input):
            ibins=copy.deepcopy(ibins_input)
            indexes=list(indexes_input)
            if len(indexes)==3:
                self._ibins=[item[index] for item,index in zip(self._ibins,indexes)]
            elif len(indexes)<3:
                bins=copy.deepcopy(self._ibins)
                bins_foward=[]
                bins_backward=[]
                indexes=list(indexes)
                while len(indexes)>0:
                    index=indexes.pop(0)
                    if index is ...:
                        break 
                    else:
                        bin=bins.pop(0)
                        bins_foward.append(bin[index])
                while len(indexes)>0:
                    index=indexes.pop(-1)
                    if index is ...:
                        break 
                    else:
                        bin=bins.pop(-1)
                        bins_backward.append(bin[index])

                assert len(indexes)==0,f"something wrong {ibins_input} {indexes_input}"

                ibins=bins_foward+bins+bins_backward

                return copy.deepcopy(ibins)
                
        obj._ibins=select_ibins(self._ibins,indexes)
        obj._backend=self._backend
        return obj

    def get_json(self):
        out={}
        
        out["path"]=self._path
        out["name"]=self._name
        out["selectors"]=copy.deepcopy(self._selectors)
        return out 
        

    @classmethod
    def create_from_json(cls,config):
        obj=cls(config.pop("path"))
        obj._name=config.pop("name")
        obj._selectors=config.pop("selectors")
        obj._is_selected=False
        obj._is_include_changed=True

        return obj 
    
    '''below is new created function'''
    
    @property
    def path(self):
        return self._path 


    def _load_config(self):
        infile=self._path +"/config.json"
        import json
        with open(infile) as fin:
            config=json.load(fin)
            
        self._config=config 
        if "alpha_bk" not in self._config:
            self._config["alpha_bk"]=0
            logger.debug("alpha_bk is not set, set to 0")
        
        infile=self._path+"/data.root"
        with uproot.open(infile) as fin:
            i=0
            while f"hon_{i}" in fin:
                i+=1
            self._config_nergest=i

            self._config_nbin_ra=len(fin["hon_0"].axis(0).centers())
            self._config_nbin_dec=len(fin["hon_0"].axis(1).centers())

            if "hSide" in fin:#wcda
                self._detector="wcda"
                self._detector_h1d_ra_lhaaso=fin["hSide"].values()/10  # dt/dtheta *dtheta, unit  sec
                self._detector_edge_ra_lhaaso=np.deg2rad(fin["hSide"].axis(0).edges())
            else:
                self._detector="km2a"
                self._detector_transit=float(fin["header"].values()[0])*86400/(86400-236)
            


    def _load_data(self):
        if self._is_selected:
            return 
        
        edge_ra=np.linspace(0,2*np.pi,self._config_nbin_ra+1)
        edge_dec=np.linspace(-np.pi/2,np.pi/2,self._config_nbin_dec+1)
        ras=(edge_ra[:-1]+edge_ra[1:])/2
        decs=(edge_dec[:-1]+edge_dec[1:])/2
        

        need_load_from_disk=(self._ibins is None) or (self._is_include_changed)
        if need_load_from_disk:
            if self._selectors["iergest_sel"] is not None:
                ibins_ergest=self._selectors["iergest_sel"]
            else:
                ibins_ergest=np.arange(self._config_nergest)

            ibins_ra=np.arange(self._config_nbin_ra)
            ibins_dec=np.arange(self._config_nbin_dec)
            self._ibins=[ibins_ergest,ibins_ra,ibins_dec]
        

        ibins_ergest,ibins_ra,ibins_dec=self._ibins
        

        # apply selector
        ras=ras[ibins_ra]
        decs=decs[ibins_dec]

        sel=np.ones((len(ras),len(decs)),dtype=bool)
        for circle in self._selectors["circle_sel"]:
            sel=sel & (util.umath.distance(ras[:,None],decs[None,:],circle[0],circle[1])<=circle[2])

        for circle in self._selectors["circle_del"]:
            sel=sel & (util.umath.distance(ras[:,None],decs[None,:],circle[0],circle[1])>circle[2])
        
        slice_ra,slice_dec=util.umath.nonzero_slice(sel)
        
        ibins=ibins_ergest,ibins_ra[slice_ra],ibins_dec[slice_dec]
        # self._ibins[0]=ibins_ergest
        # self._ibins[1]=(ibins_ra[slice_ra])
        # self._ibins[2]=(ibins_dec[slice_dec])

        # index_ra,index_dec=nonzero_space(ras[:,None],decs[None,:],self._selectors["circle_sel"],self._selectors["circle_del"])
        # index_ergest=self._selectors["iergest_sel"]
        
        # apply selector for fun_sel
        # ras=ras[index_ra]
        # decs=decs[index_dec]
        # iergest=index_ergest
        
        # if self._selectors["func_sel"] is None:
        #     index_ra_final=ibins_ra[index_ra]
        #     index_dec_final=ibins_dec[index_dec]
        #     index_ergest_final=index_ergest
        # else:    
        #     sel=self._selectors["func_sel"](ras,decs,iergest)
        #     index_ra_sub,index_dec_sub,index_ergest_sub=np.nonzero(sel)

        #     index_ra_final=ibins_ra[index_ra[index_ra_sub]]
        #     index_dec_final=ibins_dec[index_dec[index_dec_sub]]
        #     index_ergest_final=index_ergest[index_ergest_sub]


        shape=(len(ibins_ergest),slice_ra.stop-slice_ra.start,slice_dec.stop-slice_dec.start)
        logger.debug(f"load data, shape: {shape}")
        hnd_on=np.empty(shape,dtype=float)
        hnd_bk=np.empty_like(hnd_on)
        hnd_valid=np.ones_like(hnd_on,dtype=bool)

        if need_load_from_disk:            
            infile=self._path+"/data.root"
            with uproot.open(infile) as fin:
                for i,iergest in enumerate(ibins_ergest):
                    hnd_on[i]=fin[f"hon_{iergest}"].values()[slice_ra,slice_dec]
                    hnd_bk[i]=fin[f"hbkg_{iergest}"].values()[slice_ra,slice_dec]

        else:
            for i,iergest in enumerate(ibins_ergest):
                hnd_on[i]=self._hnd_on[i,slice_ra,slice_dec]
                hnd_bk[i]=self._hnd_bk[i,slice_ra,slice_dec]
                if self._hnd_valid is not ...:
                    hnd_valid[i]=self._hnd_valid[i,slice_ra,slice_dec]


        # for compress again
        ras=ras[ibins[1]]
        decs=decs[ibins[2]]
        
        if self._selectors["func_sel"] is not None:
            sel=self._selectors["func_sel"](ibins_ergest[:,None,None],ras[None,:,None],decs[None,None,:])
            hnd_valid=hnd_valid & sel
        
        for circle in self._selectors["circle_sel"]:
            sel=(util.umath.distance(ras[:,None],decs[None,:],circle[0],circle[1])<=circle[2])
            hnd_valid=hnd_valid & sel

        for circle in self._selectors["circle_del"]:
            sel=(util.umath.distance(ras[:,None],decs[None,:],circle[0],circle[1])>circle[2])
            hnd_valid=hnd_valid & sel

        
        if self._backend == "torch":
            import torch 
            self._hnd_valid=torch.as_tensor(hnd_valid,device=self._device)

            self._hnd_on=torch.as_tensor(hnd_on,device=self._device)
            self._hnd_bk=torch.as_tensor(hnd_bk,device=self._device)
            self._hnd_bk_err2=self._hnd_bk*self._config["alpha_bk"]
            self._ibins=[torch.as_tensor(item,device=self._device) for item in ibins]
        else:    
            self._hnd_valid=anp.asanyarray(hnd_valid,like=self._backend)
            self._hnd_on=anp.asanyarray(hnd_on,like=self._backend)
            self._hnd_bk=anp.asanyarray(hnd_bk,like=self._backend)
            self._hnd_bk_err2=self._hnd_bk*self._config["alpha_bk"]
            self._ibins=[anp.asanyarray(item,like=self._backend) for item in ibins]

        self._compress()

        self._is_selected=True
        self._is_include_changed=False

    def add_circle_sel(self,ra0,dec0,dr):
        '''in radian'''
        self._is_selected=False
        self._is_include_changed=True
        self._selectors["circle_sel"].append([ra0,dec0,dr])

    def set_ergest(self, ergest):
        ergest=autoray.to_numpy(ergest)
        ergest=np.sort(ergest)

        if self._detector=="km2a":
            
            edge_ergest=np.power(10,np.linspace(0.6,3.4,14+1))
            iergest=np.searchsorted(edge_ergest,ergest)-1

            assert iergest[-1]<=self._config_nergest-1 and iergest[0]>=0, f"iergest must be in range (0,{self._config_nergest}), {iergest}"

            return self.set_iergest(iergest)
        elif self._detector=="wcda":
            # edge_ergest=self._detector_edge_ra_lhaaso
            # iergest=np.searchsorted(edge_ergest,ergest)-1
            # assert iergest[-1]<=self._config_nergest-1 and iergest[0]>=0, f"iergest must be in range (0,{self._config_nergest}), {iergest}"
            # return self.set_iergest(iergest)
            
            raise NotImplementedError("wcda not implemented yet")
        else:
            raise NotImplementedError("detector not implemented yet")


    def set_iergest(self,iergest):
        #iergest: list of integer
        self._is_selected=False
        self._is_include_changed=True
        iergest=anp.asarray(iergest,like=self._backend)
        if self._backend=="torch":
            iergest=iergest.to(self._device)
            
        iergest=anp.unique(iergest)
        iergest=anp.sort(iergest)
        if (iergest<self._config_nergest).all():
            self._selectors["iergest_sel"]=iergest
        else:
            raise ValueError(f"iergest must be in range (0,{self._config_nergest}), {iergest}")
            # logger.error(f"iergest must be in range (0,{self._config_nergest}), {iergest}")
            # return None

    def add_circle_del(self,ra0,dec0,dr):
        self._is_selected=False
        self._selectors["circle_del"].append([ra0,dec0,dr])
            

    def set_func_sel(self,func):
        self._is_selected=False
        self._selectors["func_sel"]=func
    

    def get_center(self):
        return self.center_ra.mean().item(),self.center_dec.mean().item()
    
