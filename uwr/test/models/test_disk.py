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


    data_wcda=uwr.load("wcda_mk_20210305_20220930")
    data_wcda.add_circle_sel(*circle)
    data_wcda.set_iergest([1,2,3,4,5])



    # %%
    
    m_sed=uwr.logparabola(f0=uwr.v("f0_crab"),alpha=uwr.v("alpha_crab"),beta=uwr.v("beta_crab"),epiv=10,unit=1e-14)
    m_space=uwr.disk()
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
    
    m.throw_nan=True
    m.migrad(ncall=10000)
    from IPython.display import display
    display(m)

    # # %%
    # model

    # # %%


    # # %%
    # m.throw_nan=True 
    # m.migrad()
    # from IPython.display import display
    # display(m)

    # %%
    # import matplotlib.pyplot as plt

    # # %%
    # extent=(80,86,20,24)
    # ras=np.deg2rad(np.linspace(80,86,100))
    # decs=np.deg2rad(np.linspace(20,24,100))
    # uwr.vas_transfer(m,model)
    # fs=model.flux(tevs=10,ras=ras[:,None],decs=decs[None,:])
    # plt.imshow(fs.T,aspect="auto",extent=extent,origin="lower")




if __name__=="__main__":
    test_m3d()