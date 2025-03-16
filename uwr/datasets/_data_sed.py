from autoray import numpy as anp
import copy 


from .. import util 
from . import _core
from . import _data_hu

class data_sed(_core.base_data_binned):
    @classmethod
    def _from_data_hu(cls, data):
        obj=cls()
        obj._hnd_on=anp.sum(data.hnd_on*data.hnd_valid,axis=(1,2))
        obj._hnd_bk=anp.sum(data.hnd_bk*data.hnd_valid,axis=(1,2))
        obj._hnd_valid=anp.sum(data.hnd_valid,axis=(1,2)).astype(bool)
        obj._hnd_bk_err2=anp.sum(data.hnd_bk_err2*data.hnd_valid,axis=(1,2))
        obj._ibins=data._ibins[:1] 
        obj._backend=data._backend
        obj._device=data._device
        obj._name="data_sed_from"+data.name

        # special for data_hu
        obj._config_nergest=data._config_nergest
        obj._detector=data._detector
        obj._detector_h1d_ra_lhaaso=data._detector_h1d_ra_lhaaso
        obj._detector_edge_ra_lhaaso=data._detector_edge_ra_lhaaso
        obj._detector_transit=data._detector_transit
        
        obj._compress()

        return obj
    
    @classmethod
    def create(cls,data):
        if isinstance(data,_data_hu.data_hu):
            return cls._from_data_hu(data)
        else:
            raise ValueError("data type not recognized")
        
    @property 
    def config_nergest(self):
        return self._config_nergest
    
    @property
    def hnd_on(self):
        return self._hnd_on
    
    @property
    def hnd_bk(self):
        return self._hnd_bk
    @property
    def hnd_valid(self):
        return self._hnd_valid
    @property
    def hnd_bk_err2(self):
        return self._hnd_bk_err2
    
    @property
    def iergests(self):
        return copy.deepcopy(self._ibins[0])
    

    