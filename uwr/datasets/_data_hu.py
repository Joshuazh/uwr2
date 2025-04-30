from abc import ABC,abstractmethod
import pickle
import copy
import os 
import uproot 
import autoray
from autoray import numpy as anp
import numpy as np 
from typing import Type, TypeVar, Dict, Any, List, Optional, Callable, Tuple, Union, TYPE_CHECKING

from .. import util 
from . import _core

NDArray=util.constants.NDArray

T = TypeVar('T', bound='data_hu')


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
    r"""
    Represents binned data loaded from a specific directory structure ('Hu' format).

    Handles lazy loading of data from disk based on configuration and selections.
    Inherits from base_data_binned for core binned data functionality.

    Attributes:
        _path (str): Path to the dataset directory.
        _name (str): Name of the dataset, derived from the directory name.
        _detector (Optional[str]): Type of detector ("wcda" or "km2a").
        _detector_h1d_ra_lhaaso: Detector-specific config (type depends on detector).
        _detector_edge_ra_lhaaso: Detector-specific config (type depends on detector).
        _detector_transit: Detector-specific config (type depends on detector).
        _config_nergest (Optional[int]): Number of energy bins.
        _config_nbin_ra (Optional[int]): Number of Right Ascension bins (full 2*pi).
        _config_nbin_dec (Optional[int]): Number of Declination bins (full pi).
        _selectors (Dict[str, Any]): Dictionary to store selection criteria.
        _is_selected (bool): Flag indicating if data matching selectors has been loaded.
        _is_include_changed (bool): Flag indicating if selectors changed, requiring reload.
    """

    def __init__(self, path: str) -> None:
        """
        Initializes the data_hu object.

        Args:
            path: The path to the dataset directory containing 'config.json' and data files.
        """
        super().__init__()
        self._path: str = os.path.abspath(path) # Store absolute path
        self._name: str = os.path.basename(self._path)

        # Configuration managed by _load_config
        self._detector: Optional[str] = None
        self._detector_h1d_ra_lhaaso: Any = None
        self._detector_edge_ra_lhaaso: Any = None
        self._detector_transit: Any = None

        self._config_nergest: Optional[int] = None
        self._config_nbin_ra: Optional[int] = None
        self._config_nbin_dec: Optional[int] = None
        # self._ibins: List[NDArray] inherited from base
        # Initialize data arrays to None, they will be loaded on demand
        self._hnd_on: Optional[NDArray] = None
        self._hnd_bk: Optional[NDArray] = None
        self._hnd_valid: Union[NDArray, Ellipsis] = ... # Use Ellipsis directly
        self._hnd_bk_err2: Optional[NDArray] = None


        # Selectors applied during _load_data

        # Selectors applied during _load_data
        self._selectors: Dict[str, Any] = {
            "circle_sel": [], # List[Tuple[float, float, float]] -> [ra0, dec0, dr]
            "circle_del": [], # List[Tuple[float, float, float]] -> [ra0, dec0, dr]
            "iergest_sel": None, # Optional[List[int]]
            "func_sel": None # Optional[Callable[[NDArray, NDArray, NDArray], NDArray]] -> func(iergest, ras, decs)
        }

        self._is_selected: bool = False # Data matching selectors is loaded?
        self._is_include_changed: bool = True # Selectors changed since last load?

        self._load_config() # Load configuration immediately

    def _load_config(self) -> None:
        """Loads configuration from 'config.json' in the dataset directory."""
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
            

    def _load_data(self) -> None:
        """
        Loads or reloads data from disk based on current selectors.

        This method is called internally by properties accessing the data arrays
        (hnd_on, hnd_bk, etc.) if the data isn't loaded or selectors changed.
        """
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

    @classmethod
    def from_dataset(cls: Type[T], path: str) -> T:
        """
        Class method to create a data_hu instance from a dataset path.

        Args:
            path: The path to the dataset directory.

        Returns:
            A new instance of data_hu.
        """
        # Currently just calls the constructor, could add more logic if needed
        return cls(path)

    # --- Properties for Configuration ---
    @property
    def config_nergest(self) -> Optional[int]:
        """Gets the number of energy bins configured."""
        return self._config_nergest

    @property
    def config_nbin_ra(self) -> Optional[int]:
        """Gets the number of RA bins configured."""
        return self._config_nbin_ra

    @property
    def config_nbin_dec(self) -> Optional[int]:
        """Gets the number of Dec bins configured."""
        return self._config_nbin_dec

    # --- Properties for Data Access (trigger _load_data) ---
    @property
    def hnd_on(self) -> NDArray:
        """Gets the 'on' counts histogram, loading data if necessary."""
        self._load_data()
        if self._hnd_on is None:
            raise RuntimeError("Data loading failed or did not produce 'on' counts.")
        return self._hnd_on

    @property
    def hnd_bk(self) -> NDArray:
        """Gets the background counts histogram, loading data if necessary."""
        self._load_data()
        if self._hnd_bk is None:
            raise RuntimeError("Data loading failed or did not produce background counts.")
        return self._hnd_bk

    @property
    def hnd_valid(self) -> Union[NDArray, Ellipsis]:
        """Gets the validity mask, loading data if necessary."""
        self._load_data()
        if self._hnd_valid is None: # Check for None, Ellipsis is valid
             raise RuntimeError("Data loading failed or did not produce validity mask.")
        return self._hnd_valid

    @property
    def hnd_bk_err2(self) -> NDArray:
        """Gets the squared error of the background counts, loading data if necessary."""
        self._load_data()
        if self._hnd_bk_err2 is None:
            raise RuntimeError("Data loading failed or did not produce background errors.")
        return self._hnd_bk_err2

    # --- Properties for Bin Edges/Centers (derived from loaded data/config) ---
    @property
    def edge_ra(self) -> NDArray:
        """
        Calculates and returns the Right Ascension bin edges for the currently loaded data.
        Assumes RA bins cover [0, 2*pi].
        """
        self._load_data() # Ensure _ibins and config are loaded
        if self._ibins is None or len(self._ibins) < 3 or self._config_nbin_ra is None:
             raise RuntimeError("Data or configuration not loaded properly to calculate RA edges.")

        index_ra = self._ibins[1] # RA bin indices currently in the data
        if len(index_ra) == 0:
            return anp.array([], like=self._backend, device=self._device) # No RA bins selected

        # Generate full edges and select the relevant range
        full_edges = anp.linspace(0, 2 * np.pi, self._config_nbin_ra + 1, like=self._backend, device=self._device)
        start_idx = index_ra[0].item() # Get integer index
        end_idx = index_ra[-1].item() + 2 # Get integer index + 2 for slicing edge array
        return copy.deepcopy(full_edges[start_idx:end_idx])


    @property
    def edge_dec(self) -> NDArray:
        """
        Calculates and returns the Declination bin edges for the currently loaded data.
        Assumes Dec bins cover [-pi/2, pi/2].
        """
        self._load_data() # Ensure _ibins and config are loaded
        if self._ibins is None or len(self._ibins) < 3 or self._config_nbin_dec is None:
             raise RuntimeError("Data or configuration not loaded properly to calculate Dec edges.")

        index_dec = self._ibins[2] # Dec bin indices currently in the data
        if len(index_dec) == 0:
            return anp.array([], like=self._backend, device=self._device) # No Dec bins selected

        # Generate full edges and select the relevant range
        full_edges = anp.linspace(-np.pi / 2, np.pi / 2, self._config_nbin_dec + 1, like=self._backend, device=self._device)
        start_idx = index_dec[0].item() # Get integer index
        end_idx = index_dec[-1].item() + 2 # Get integer index + 2 for slicing edge array
        return copy.deepcopy(full_edges[start_idx:end_idx])


    @property
    def center_ra(self) -> NDArray:
        """Calculates and returns the Right Ascension bin centers."""
        edges = self.edge_ra
        return (edges[:-1] + edges[1:]) / 2

    @property
    def center_dec(self) -> NDArray:
        """Calculates and returns the Declination bin centers."""
        edges = self.edge_dec
        return (edges[:-1] + edges[1:]) / 2

    @property # Corrected indentation
    def iergests(self) -> NDArray: # Added property name
        """Gets the energy bin indices currently loaded."""
        self._load_data() # Ensure _ibins is loaded
        if self._ibins is None or not self._ibins:
             raise RuntimeError("Energy bin indices (_ibins) are not initialized.") # Use RuntimeError for consistency
        return copy.deepcopy(self._ibins[0])


    def _compress(self) -> 'data_hu':
        """
        Compresses the data inplace based on the validity mask.
        Overrides the base class method if needed, otherwise calls super().
        """
        # If data isn't loaded yet, compression doesn't make sense
        if not self._is_selected:
             # logger.debug("Skipping compression: Data not loaded yet.") # Use logging instead of print
             return self
        # Call the base class implementation for compression
        return super()._compress()

    def __getitem__(self, indexes: Union[int, slice, Tuple[Union[int, slice], ...]]) -> 'data_hu':
        """
        Allows slicing the data_hu object like a multi-dimensional array.

        Creates a *new* data_hu object representing the slice.
        Note: This creates a copy of the *currently loaded* data slice.
              It does not re-trigger loading from disk with modified selectors based on the slice.
              The new object inherits the selectors and path, but holds the sliced data arrays.

        Args:
            indexes: Index or slice tuple, similar to numpy array indexing.

        Returns:
            A new data_hu instance containing the sliced data.
        """
        self._load_data() # Ensure data is loaded before slicing
        self._compress() # Ensure data is compressed before slicing

        # --- Input Validation and Normalization ---
        if not isinstance(indexes, tuple):
            indexes = (indexes,) # Make it a tuple for consistent processing

        # Ensure the number of indices matches the data dimensions
        current_ndim = len(self._ibins) if self._ibins else 0
        if len(indexes) > current_ndim:
            raise IndexError(f"Too many indices ({len(indexes)}) for array with dimension {current_ndim}")

        # Pad with slice(None) for trailing dimensions
        indexes = indexes + (slice(None),) * (current_ndim - len(indexes))

        # Replace integers with slices for uniform processing below
        indexes = tuple(slice(item, item + 1, 1) if isinstance(item, int) else item for item in indexes)

        # --- Create New Object and Copy Metadata ---
        # Create a new instance pointing to the same original dataset path
        obj = self.__class__(self._path)
        obj._name = self._name + "_slice" # Indicate it's a slice

        # Copy selectors and state flags (important!)
        # The sliced object still refers to the original dataset's potential
        obj._selectors = copy.deepcopy(self._selectors)
        obj._is_include_changed = self._is_include_changed # State depends on original
        obj._is_selected = self._is_selected # State depends on original

        # Copy configuration (doesn't change with slicing)
        obj._detector = self._detector
        obj._detector_h1d_ra_lhaaso = self._detector_h1d_ra_lhaaso
        obj._detector_edge_ra_lhaaso = self._detector_edge_ra_lhaaso
        obj._detector_transit = self._detector_transit
        obj._config_nergest = self._config_nergest
        obj._config_nbin_ra = self._config_nbin_ra
        obj._config_nbin_dec = self._config_nbin_dec
        obj._backend = self._backend
        obj._device = self._device


        # --- Slice Data Arrays ---
        # Apply the slice to the *currently loaded* data arrays
        try:
            if self._hnd_on is not None:
                obj._hnd_on = copy.deepcopy(self._hnd_on[indexes])
            if self._hnd_bk is not None:
                obj._hnd_bk = copy.deepcopy(self._hnd_bk[indexes])
            if self._hnd_bk_err2 is not None:
                obj._hnd_bk_err2 = copy.deepcopy(self._hnd_bk_err2[indexes])
            if self._hnd_valid is not ... and self._hnd_valid is not None:
                 # Check if hnd_valid is actually an array before slicing
                 if hasattr(self._hnd_valid, '__getitem__'):
                     obj._hnd_valid = copy.deepcopy(self._hnd_valid[indexes])
                 else: # Should not happen if _compress worked, but safety check
                     obj._hnd_valid = self._hnd_valid # Keep Ellipsis if it was Ellipsis
            elif self._hnd_valid is ...:
                 obj._hnd_valid = ... # Preserve Ellipsis

        except IndexError as e:
             raise IndexError(f"Error applying slice {indexes} to loaded data arrays: {e}")


        # --- Slice Bin Indices (_ibins) ---
        if self._ibins is None:
            obj._ibins = None # Or raise error if expected
        else:
            new_ibins = []
            try:
                for i, index_slice in enumerate(indexes):
                    if i < len(self._ibins): # Ensure we don't index past available ibins
                        # Apply the slice to the corresponding ibin array
                        original_ibin = self._ibins[i]
                        sliced_ibin = original_ibin[index_slice]
                        new_ibins.append(copy.deepcopy(sliced_ibin))
                    else:
                        # This case should ideally be prevented by dimension checks earlier
                        # If it happens, maybe append None or raise error
                        pass
                obj._ibins = new_ibins
            except IndexError as e:
                raise IndexError(f"Error applying slice {indexes} to _ibins: {e}")


        # The new object `obj` now holds the sliced data arrays and corresponding sliced ibins.
        # It still points to the original dataset path and retains the original selectors.
        # Further operations on `obj` that require reloading (e.g., changing selectors)
        # would still operate on the full dataset defined by `_path`.

        # Optional: Compress the newly sliced object if needed, though slicing
        # after compression should maintain validity.
        # obj._compress()

        return obj

    # Add __repr__ if missing from base class or needs customization
    # def __repr__(self) -> str:
    #     return f"<{self.__class__.__name__} name='{self.name}' path='{self._path}'>"

    # --- Methods to Modify Selectors (Example) ---
    # These methods should set _is_include_changed = True

    # def select_energy_bins(self, iergest_indices: List[int]) -> None:
    #     """Sets the energy bin indices selector."""
    #     self._selectors["iergest_sel"] = iergest_indices
    #     self._is_include_changed = True
    #     self._is_selected = False # Mark data as needing reload

    # def select_sky_region(self, ra0: float, dec0: float, dr: float) -> None:
    #     """Adds a circular region selection."""
    #     self._selectors["circle_sel"].append((ra0, dec0, dr))
    #     self._is_include_changed = True
    #     self._is_selected = False

    # # Add methods for other selectors...

    # def clear_selectors(self) -> None:
    #     """Resets all selection criteria."""
    #     self._selectors = {
    #         "circle_sel": [],
    #         "circle_del": [],
    #         "iergest_sel": None,
    #         "func_sel": None
    #     }
    #     self._is_include_changed = True
    #     self._is_selected = False

    # '''below is new created function'''
    
    @property
    def path(self):
        return self._path 


    def add_circle_sel(self,ra0,dec0,dr):
        '''in radian'''
        self._is_selected=False
        self._is_include_changed=True
        self._selectors["circle_sel"].append([ra0,dec0,dr])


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

    def add_circle_del(self,ra0,dec0,dr):
        self._is_selected=False
        self._is_include_changed=True # Mark inclusion changed
        self._selectors["circle_del"].append([ra0,dec0,dr])


    def set_func_sel(self,func):
        self._is_selected=False
        self._is_include_changed=True # Mark inclusion changed
        self._selectors["func_sel"]=func
    

    def get_center(self):
        return self.center_ra.mean().item(),self.center_dec.mean().item()

