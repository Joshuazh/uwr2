import uproot 
import numpy as  np 

import logging 

logger=logging.getLogger(__name__)

from .. import util 
theta2mjd=util.theta2mjd 


class mc_grb_from_crab(object):
    '''

    flux(self.events["mc_tev"],self.events["mc_sec"])*self.events["mc_weight]
    
    '''

    def __init__(self,ra0,dec0,mjdbegin,mjdend,mjd0):
        '''
        mjd0: used as 0 for sec
        '''

        self.ra0=ra0 
        self.dec0=dec0 
        self.mjdbegin=mjdbegin
        self.mjdend=mjdend
        self.mjd0=mjd0 
        if self.mjd0 is None:
            self.mjd0=self.mjdbegin
        
    def to_gpu(self):
        import cupy as cp
        for key in self.events.keys():
            self.events[key]=cp.array(self.events[key])

    def to_cpu(self):
        import cupy as cp
        for key in self.events.keys():
            self.events[key]=cp.asnumpy(self.events[key])


    def load(self, infile_mc,f0,alpha,epiv,transit,**kw):
        keys=["mc_theta","mc_tev","ergest","mc_weight"]
        events=uproot.open(infile_mc+":wcdaevent").arrays(keys,library="np")

        #events["log10tev"]=np.log10(events["mc_tev"])
    
        '''
        mc_theta mc_tev ergest mc_weight
        '''
        '''
        epiv=1 #TeV
        
        f0=2.83e-11 # 1/(TeV*cm^2*sec)
        alpha=2.62
        s=2000*2000*100*100 # cm^2

        #sec=9.755225634462935846e8*10 # 10 times use
        transit=601626/2*10*2  # 10 times use
        '''

        #f0*sec*(events["mc_tev"]/epiv)**(-alpha)*s
        tooltrans_grb=theta2mjd.theta_mjd_grb(self.ra0,self.dec0,self.mjdbegin,self.mjdend)
        tooltrans=theta2mjd.theta_mjd()


        thetamin=tooltrans_grb.get_thetamin_period()
        thetamax=tooltrans_grb.get_thetamax_period()

        
        sel=(events["mc_theta"]<thetamax) & (events["mc_theta"]>thetamin)
        for key in events.keys():
            events[key]=events[key][sel]

        events["mc_weight"]=events["mc_weight"]/(2*transit)
        events["mc_weight"]=events["mc_weight"]/(f0*(events["mc_tev"]/epiv)**(-alpha))    # change distritutin along E


    
        events_more={}
        thetamin_crab=np.deg2rad(np.abs(29.357656306-22.02))
        if thetamin<thetamin_crab:
            
            logger.warning(f"MC data is incomplete, [deg]: min theta for model < min theta for MC. data: {np.rad2deg(thetamin)} {np.rad2deg(thetamax)}, MC: ({np.rad2deg(thetamin_crab)}, ...). Try to use data at close theta")
            
            delta_theta=np.abs(thetamin_crab-thetamin)
            sel=events["mc_theta"]<thetamin_crab +delta_theta

            for key,value in events.items():
                events_more[key]=value[sel]

            dmjd_dtheta_crab_more=tooltrans.dmjd_dtheta(events_more["mc_theta"],decs=np.deg2rad(22.02))
            events_more["mc_theta"]=events_more["mc_theta"]-delta_theta

            sel=(events_more["mc_theta"]<thetamax) & (events_more["mc_theta"]>thetamin)
            for key in events_more.keys():
                events_more[key]=events_more[key][sel]

            if events_more["mc_theta"].size==0:
                logger.warning("No MC data at close theta")
                events_more={}
            else:
                mjds_grb_more,dmjd_dtheta_grb_more=tooltrans_grb.theta_trans(events_more["mc_theta"])

                events_more["mjd"]=mjds_grb_more
                
                dmjd_dtheta_crab_more=dmjd_dtheta_crab_more[sel]

                dmjd_ratio_more=dmjd_dtheta_grb_more/dmjd_dtheta_crab_more
                events_more["mc_weight"]=events_more["mc_weight"]*dmjd_ratio_more

            
  
        dmjd_dtheta_crab=tooltrans.dmjd_dtheta(events["mc_theta"],decs=np.deg2rad(22.02))

        if events["mc_theta"].size==0:
            logger.warning("No MC data")
            events["mc_sec"]=np.array([])
            
        else:
            mjds_grb,dmjd_dtheta_grb=tooltrans_grb.theta_trans(events["mc_theta"])
            events["mjd"]=mjds_grb 

            dmjd_ratio=dmjd_dtheta_grb/dmjd_dtheta_crab
            events["mc_weight"]=events["mc_weight"]*dmjd_ratio
            
            if events_more !={}:
                for key in events.keys():
                    events[key]=np.concatenate([events[key],events_more[key]])

            indexes=np.argsort(events["mc_theta"])
            #indexes=np.arange(len(events["mc_weight"]))
            #np.random.default_rng(seed=100).shuffle(indexes)
            for key in events.keys():
                events[key]=events[key][indexes]


            if tooltrans_grb.get_mjdend()<tooltrans_grb.get_mjdlow():
                events["mjd"]=2*tooltrans_grb.get_mjdlow()-events["mjd"]

            elif tooltrans_grb.get_mjdbegin()<tooltrans_grb.get_mjdlow() and tooltrans_grb.get_mjdend()>tooltrans_grb.get_mjdlow():
                theta_temp=min(tooltrans_grb.get_thetabegin(),tooltrans_grb.get_thetaend())
                sel=events["mc_theta"]>theta_temp
                
                events["mc_weight"][sel]=events["mc_weight"][sel]*2
        
                indexes=np.argwhere(sel)[1::2]
                temp=2*tooltrans_grb.get_mjdlow()-events["mjd"][indexes]
                events["mjd"][indexes]=temp 

            events["mc_sec"]=(events["mjd"]-self.mjd0)*86400
            del events["mjd"]
            
        del events["mc_theta"]

        '''
        mc_sec
        mc_tev
        ergest
        weight
        '''

        self.events=events
        return 




class mc_grb_from_fullsky(object):
    '''

    flux(self.events["mc_tev"],self.events["mc_sec"])*self.events["mc_weight]
    
    '''

    def __init__(self,ra0,dec0,mjdbegin,mjdend,mjd0):
        '''
        mjd0: used as 0 for sec
        '''

        self.ra0=ra0 
        self.dec0=dec0 
        self.mjdbegin=mjdbegin
        self.mjdend=mjdend
        self.mjd0=mjd0 
        if self.mjd0 is None:
            self.mjd0=self.mjdbegin
        
    def to_gpu(self):
        import cupy as cp
        for key in self.events.keys():
            self.events[key]=cp.array(self.events[key])


    def load(self, infile_mc,f0,alpha,epiv,t_mc,**kw):
        keys=["mc_theta","mc_tev","ergest","mc_weight"]
        events=uproot.open(infile_mc+":wcdaevent").arrays(keys,library="np")

        #events["log10tev"]=np.log10(events["mc_tev"])
    
        '''
        mc_theta mc_tev ergest mc_weight
        '''
        '''
        epiv=1 #TeV
        
        f0=2.83e-11 # 1/(TeV*cm^2*sec)
        alpha=2.62
        s=2000*2000*100*100 # cm^2

        #sec=9.755225634462935846e8*10 # 10 times use
        transit=601626/2*10*2  # 10 times use

        9.755225634462935846*10^8
        '''

        #t_mc=1.2096e10

        #f0*sec*(events["mc_tev"]/epiv)**(-alpha)*s
        tooltrans_grb=theta2mjd.theta_mjd_grb(self.ra0,self.dec0,self.mjdbegin,self.mjdend)
        thetamin=tooltrans_grb.get_thetamin_period()
        thetamax=tooltrans_grb.get_thetamax_period()

        
        sel=(events["mc_theta"]<thetamax) & (events["mc_theta"]>thetamin)
            
        assert sel.any(),f"no mc events, theta [deg]: {np.rad2deg(thetamin)} {np.rad2deg(thetamax)}"
            
        for key in events.keys():
            events[key]=events[key][sel]


        #events["mc_weight"]=events["mc_weight"]/(2*transit)
        events["mc_weight"]=events["mc_weight"]/(f0*(events["mc_tev"]/epiv)**(-alpha)*t_mc*np.pi*np.sin(2*events["mc_theta"]))    # change distritutin along E

        # tooltrans=theta2mjd.theta_mjd()
        # dmjd_dtheta_crab=tooltrans.dmjd_dtheta(events["mc_theta"],decs=np.deg2rad(22.02))

        
        mjds_grb,dmjd_dtheta_grb=tooltrans_grb.theta_trans(events["mc_theta"])
        events["mjd"]=mjds_grb 
        events["mc_weight"]=events["mc_weight"]*(dmjd_dtheta_grb*86400)

        indexes=np.argsort(events["mc_theta"])
        #indexes=np.arange(len(events["mc_weight"]))
        #np.random.default_rng(seed=100).shuffle(indexes)
        for key in events.keys():
            events[key]=events[key][indexes]


        if tooltrans_grb.get_mjdend()<tooltrans_grb.get_mjdlow():
            events["mjd"]=2*tooltrans_grb.get_mjdlow()-events["mjd"]


        elif tooltrans_grb.get_mjdbegin()<tooltrans_grb.get_mjdlow() and tooltrans_grb.get_mjdend()>tooltrans_grb.get_mjdlow():

            
            theta_temp=min(tooltrans_grb.get_thetabegin(),tooltrans_grb.get_thetaend())
            sel=events["mc_theta"]<theta_temp
            
            if tooltrans_grb.get_thetabegin()>tooltrans_grb.get_thetaend():
                events["mjd"][~sel]=2*tooltrans_grb.get_mjdlow()-events["mjd"][~sel]

            events["mc_weight"][sel]=events["mc_weight"][sel]*2
    
            indexes=np.argwhere(sel)[1::2]
            temp=2*tooltrans_grb.get_mjdlow()-events["mjd"][indexes]
            events["mjd"][indexes]=temp 


        events["mc_sec"]=(events["mjd"]-self.mjd0)*86400
        del events["mjd"]
        del events["mc_theta"]

        '''
        mc_sec
        mc_tev
        ergest
        weight
        '''

        self.events=events


