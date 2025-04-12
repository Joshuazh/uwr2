# %%
def test_m3d():
        
    import sys 
    sys.path.append('/home/normal/code/uwr')


    import uwr 
    import numpy as np
    import logging


    # %%
    # ch = logging.StreamHandler()
    # ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    # ch.setLevel(logging.DEBUG)
    # logger=logging.getLogger("uwr.fitters")
    # logger.setLevel(logging.DEBUG)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)




    # %%

    
    circle=(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(3))  

    data_km2a=uwr.load("km2a_20210720_20220930")
    data_km2a.add_circle_sel(*circle)
    data_km2a.set_iergest([5,6,7,8,9,10,11,12,12])
    # data_km2a.backend="torch"
    # data_km2a.device="cuda"

    data_wcda=uwr.load("wcda_mk_20210305_20220930")
    data_wcda.add_circle_sel(*circle)
    data_wcda.set_iergest([1,2,3,4,5])
    # data_wcda.backend="torch"
    # data_wcda.device="cuda"


    # %%
    #model=uwr.gaus()*uwr.logparabola()

    m_sed=uwr.logparabola(f0=uwr.v("f0_crab"),alpha=uwr.v("alpha_crab"),beta=uwr.v("beta_crab"),epiv=10,unit=1e-14)
    m_space=uwr.gaus(uwr.v("ra0_crab"),uwr.v("dec0_crab"),uwr.v("sigma_crab"))
    model_crab=m_sed*m_space

    m_sed=uwr.powerecut(f0=uwr.v("f0_halo"),alpha=uwr.v("alpha_halo"),ecut=uwr.v("ecut_halo"),epiv=10,unit=1e-14)
    m_space=uwr.gaus(uwr.v("ra0_halo"),uwr.v("dec0_halo"),uwr.v("sigma_halo"))
    model_halo=m_sed*m_space

    model=model_crab+model_halo

    c_wcda=uwr.cost_likelihood(model,data_wcda,r_class=uwr.responses.sed_space,enable_psf=True,sapce=1.5)
    c_km2a=uwr.cost_likelihood(model,data_km2a,uwr.responses.sed_space,kspace=1.5)
    c=c_wcda+c_km2a

    m=uwr.fitters.get_minuit(c)
    paras=list(m.values)

    #c(paras)
    c.grad(paras)


if __name__=="__main__":
    test_m3d()