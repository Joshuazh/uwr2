# %%

from IPython.display import display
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
    data_km2a.backend="torch"
    data_km2a.device="cuda"

    data_wcda=uwr.load("wcda_mk_20210305_20220930")
    data_wcda.add_circle_sel(*circle)
    data_wcda.set_iergest([1,2,3,4,5])
    data_wcda.backend="torch"
    data_wcda.device="cuda"


    # %%
    
    file_model="./model_crab_region.json"
    import os 
    if os.path.exists(file_model):
        model=uwr.load(file_model)
        
    else:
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

        # %%
    if not os.path.exists(file_model):        
        m.values["f0_crab"]=10
        m.values["alpha_crab"]=2.8    
        m.values["beta_crab"]=0.08
        m.values["ra0_crab"]=83.63
        m.values["dec0_crab"]=22.02
        m.values["sigma_crab"]=0.1

        m.errors["f0_crab"]=4
        m.errors["alpha_crab"]=1
        m.errors["beta_crab"]=0.1
        m.errors["ra0_crab"]=0.1
        m.errors["dec0_crab"]=0.1
        m.errors["sigma_crab"]=0.1

        m.limits["f0_crab"]=(0,None)
        m.limits["alpha_crab"]=(0,5)
        m.limits["beta_crab"]=(0,2)
        m.limits["ra0_crab"]=(80,86)
        m.limits["dec0_crab"]=(20,24)
        m.limits["sigma_crab"]=(0,1)


        m.values["f0_halo"]=2
        m.values["alpha_halo"]=1.5
        m.values["ecut_halo"]=28

        m.values["ra0_halo"]=85.63
        m.values["dec0_halo"]=23.02
        m.values["sigma_halo"]=1

        m.errors["f0_halo"]=1  
        m.errors["alpha_halo"]=0.5
        m.errors["ecut_halo"]=5
        m.errors["ra0_halo"]=0.4
        m.errors["dec0_halo"]=0.4

        m.limits["f0_halo"]=(0,None)
        m.limits["alpha_halo"]=(0,5)
        m.limits["ecut_halo"]=(0,100)

        m.limits["ra0_halo"]=(80,86)
        m.limits["dec0_halo"]=(20,24)
        m.limits["sigma_halo"]=(0,2)


    m.throw_nan=True
    display(m)    
    m.migrad(ncall=10000)
    display(m)


    # %%
    uwr.vas_transfer(m,model)
    uwr.save(file_model,model)
    #uwr.save("model_crab_region.json",model)   


if __name__=="__main__":
    test_m3d()