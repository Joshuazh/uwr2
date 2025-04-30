import copy 
import numpy as np 
import logging
import autoray
from autoray import numpy as anp
import scipy

logger=logging.getLogger(__name__)


from .. import datasets,models,fitters,responses,util


class point_calculator(object):
    def __init__(self,model,data,name_f0,model_other=None):
        
        # assert isinstance(model,models.base_model.sed_space), f"model must be sed_space {model}"

        assert isinstance(data,datasets._core.base_data_binned), f"data must be instance of base_data_binned {data}"

        self.model=copy.deepcopy(model)
        self.data=data 
        self.model_other=copy.deepcopy(model_other)
        self.name_f0=name_f0
        

    def get_minuits(self,**kw):
        data=self.data
        model=self.model
        model_other=self.model_other
        model_total=model+model_other
        ms=[]
        if isinstance(self.data,datasets.data_hu):
            iergests=data.iergests 
            for ibin in range(len(iergests)):
                data_iter=data[ibin,...]
                
                c_iter=fitters.cost_likelihood(model_total,data_iter)
                
                m=fitters.fitter.get_minuit(c_iter)
                m.fixed=True
                m.fixed[self.name_f0]=False
                ms.append(m)
        else:
            raise NotImplementedError
        return ms 


    def _fit_f0_sed_space(self,outpre=None,**kw):
        verbose=kw.pop('verbose',"info")

        # for migrad
        if verbose=="debug":
            print_level=1
        else:
            print_level=0
        
        data=self.data 
        model=self.model
        model_other=self.model_other
        name_f0=self.name_f0

        tevs=[]
        vs=[]
        verrs=[]

        # vs=np.empty_like(tevs)
        # verrs=np.empty_like(tevs)
        iergests=data.iergests 
        model_total=model+model_other
        for ibin in range(len(iergests)):
            data_iter=data[ibin,...]
            #breakpoint()
            c_temp=fitters.cost_likelihood(model,data_iter,model_bk=model_other)
            tev=c_temp.r.tev_percent(0.5)[0]
            
            logger.info(f"fit {model.name} with {data.name}, bin {iergests[ibin].item()} @ {tev:.3f} TeV")

            c_iter=fitters.cost_likelihood(model_total,data_iter)

            m=fitters.fitter.get_minuit(c_iter)
            m.print_level=print_level
            m.fixed=True 
            m.fixed[name_f0]=False

            try:
                m.migrad(**kw)
            except RuntimeError as e:
                logger.error(f"fit failed {model} {data_iter}, bin {iergests[ibin].item()} @ {tev:.3f} TeV")
                logger.error(e)
                tevs.append(float(tev))
                vs.append(float("nan"))
                verrs.append(float("nan"))
                continue


            if outpre is not None:
                with open(f"{outpre}_{name_f0}_{ibin}.html","w") as f:
                    f.write(m._repr_html_())

            if m.valid:
                
                v,verr=m.values[name_f0],m.errors[name_f0]
                
                ratio=(model.m_sed.flux(tevs=autoray.to_numpy(tev).reshape(-1))/model.m_sed.flux(tevs=autoray.to_numpy([model.epiv])))[0]
                v=float(v*ratio*model.unit)
                verr=float(verr*ratio*model.unit)

            else:
                logger.error(f"fit not valid, bin {iergests[ibin].item()} @ {tev:.3f} TeV")
                v=float("nan")
                verr=float("nan")

            tevs.append(float(tev))
            vs.append(v)
            verrs.append(verr)
        
        return tevs,vs,verrs

    def __call__(self,outpre=None,**kw):
        #if isinstance(self.data,datasets.base_data_binned):
            #if isinstance(self.data,datasets.data_hu):
        if isinstance(self.data,datasets.data_hu):
            #if isinstance(self.model,models.sed_space):
            return self._fit_f0_sed_space(outpre=outpre,**kw)
            # elif isinstance(self.model,models.model_sum):
            #     pass 
        
        return NotImplemented 

        # elif isinstance(self.model,models._core_model.base_sed) and isinstance(self.data,datasets.dataset_sed):
        #     logger.info("not tested")
        #     return self._fit_f0_binned_data(name_f0,**kw)
        # elif isinstance(self.model,models._core_model.base_sed) and isinstance(self.data,datasets.dataset_grb):
            
        #     return self._fit_f0_binned_data(name_f0,**kw)
        # # elif isinstance(self.model,models.base_model.sed_time) and isinstance(self.data,datasets.dataset_grb):
        # #     logger.info("not tested")
        # #     return self._fit_f0_binned_data(name_f0,**kw)
        # else:
        #     logger.error("input is unsupported")


    def _fit_f0_binned_data(self,name_f0,**kw):
        f'''
        should be a standard way for binned data
        
        '''
        data=self.data 
        model=self.model 
        model_bk=self.model_bk 
        
    
        ibins=data.ibins 
        ibins=ibins[0]

        tevs=[]
        vs=[]
        verrs=[]
        
        for ibin in ibins:

            data_iter=data[ibin]

            c_iter=fitters.cost_likelihood(model,data_iter,model_bk=model_bk)
            tev=c_iter.r.tev_percent(0.5)

            logger.info(f"fit {model.name} with {data.name}, bin {ibin} @ {tev:.3f} TeV")
            m=fitters.fitter.get_minuit(c_iter)

            m.fixed=True 
            m.fixed[name_f0]=False
            m.migrad(**kw) 
            
            if not m.valid:
                logger.error(f"fit not valid {model} {data_iter}, bin {ibin} @ {tev}")


            logger.debug("\n"+str(m))
            
            v,verr=m.values[name_f0],m.errors[name_f0]

            ratio=(model.flux(tevs=np.array([tev]))/model.flux(tevs=np.array([model.epiv])))[0]

            v=v*ratio*model.unit
            verr=verr*ratio*model.unit

            tevs.append(tev)
            vs.append(v)
            verrs.append(verr)
        
        return np.asanyarray(tevs),np.asanyarray(vs),np.asanyarray(verrs)



    def fit_f0_not_use(self,name_f0,**kw):
        '''
        kw -> migrad
        free name_f0, fix other parameters, sum result over all dimention
        '''
        model=self.c.r.model 
        data=self.c.r.data 
        model_bk=self.c.r.data_bk
        
        if isinstance(self.model,models.sed.base) and isinstance(self.data,datasets.dataset_sed):
            
            tevs=responses.sed.sed(model,data).tev_percent(0.5)

            vs=np.empty_like(tevs)
            verrs=np.empty_like(tevs)

            for i,ibin in enumerate(data.unique_iergest):
                select=data.selector(iergest_sel=np.array([ibin]))
                data_iter=data.copy(select)
                c_iter=cost_likelihood(model,data_iter)

                m=fitter.get_minuit(c_iter)
                
                m.fixed=True 
                m.fixed[name_f0]=False
                m.migrad() 
                if not m.valid:
                    logger.error(f"fit not valid {data_iter}  {i}")

                #logger.debug(str(m))

                v,verr=m.values[name_f0],m.errors[name_f0]
                ratio=(model.flux(tevs=tevs[i:i+2])/model.flux(tevs=np.array([model.epiv])))[0]
                v=v*ratio*model.unit
                verr=verr*ratio*model.unit

                vs[i]=v 
                verrs[i]=verr 
                
            return tevs,vs,verrs
        

        elif isinstance(self.data,datasets._dataset_energy_time.dataset_grb_pse):
            pass
        
        elif isinstance(self.c.r,responses.sed_space.sed_space):

            pass 
        else:
            logger.debug("only integrated over selected space region")

            # if self.c.r.data.device=="cpu":
            #     data=self.c.r.data
            # else:
            #     data=copy.deepcopy(self.c.r.data)
            #     data.to_cpu()
            
            data=self.r.data 
            model=self.r.model
            vas_backup=copy.deepcopy(model.vas)

            tevs=responses.m3d.m3d(model,data,enable_psf=True).tev_percent(0.5)
            #tevs=self.tev_percent(0.5)
            
            vs=np.empty_like(tevs)
            verrs=np.empty_like(tevs)

            ibins=data.unique_iergest
            
            for i,(tev,ibin) in enumerate(zip(tevs,ibins)):    
                logger.info(f"fit data {data} with bin {ibin} @ {tev:.3f} TeV")
                #for i,tev in enumerate(tevs):
                select=data.selector(iergest_sel=np.array([ibin]))
                data_iter=data.copy(select)
                
                model.parameters=vas_backup.parameters 

                c_iter=cost_likelihood(model,data_iter,responses.m3d.m3d,enable_psf=True)

                #c_iter=self.c.__class__(model,data_iter,self.c.r.__class__)

                m=fitter.get_minuit(c_iter)
                m.fixed=True 
                m.fixed[name_f0]=False
                m.migrad(**kw) 
                #f.fit(**kw)
                
                if not m.valid:
                    logger.error(f"fit not valid, with {data_iter}, bin {ibin} @ {tev:.3f} TeV")

                logger.debug(str(m))

                v,verr=m.values[name_f0],m.errors[name_f0]
                ps=c_iter.r.get_ps()
                del ps["edge_tevs"]
                ps["tevs"]=np.array(tev)
                fs=np.sum(model.flux(**ps)*c_iter.r.areas_s)
                ps["tevs"]=np.array(model.epiv)
                fs_piv=np.sum(model.flux(**ps)*c_iter.r.areas_s)
                ratio=(fs/fs_piv)

                v=v*ratio*model.unit
                verr=verr*ratio*model.unit

                vs[i]=v 
                verrs[i]=verr

                # del data_iter
                # del c_iter
                # gc.collect()

            
            return tevs,vs,verrs
    
class ts_calcuator(object):
    def __init__(self,model,data,model_bk=None):
        self.model=copy.deepcopy(model)
        self.data=data 
        self.model_bk=copy.deepcopy(model_bk)

    def get_minuit(self):
        c=fitters.cost_likelihood(self.model,self.data,model_bk=self.model_bk)
        m=fitters.fitter.get_minuit(c)
        return m

    def __call__(self):
        r'''
        model,data
        '''
        c=fitters.cost_likelihood(self.model,self.data,model_bk=self.model_bk)

        excess=c.r.resp()[c.hnd_valid]
        bks=c.bks
        ons=c.ons

        if c.r.data.backend=="torch":
            ts=-2*(anp.sum(anp.xlogy(ons,bks/(bks+excess))+excess))
        else:
            ts=-2*(scipy.special.xlogy(ons,bks/(bks+excess))+excess).sum()

        ts=autoray.to_numpy(ts).item()
        return ts 

