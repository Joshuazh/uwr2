"""
Astronomical coordinate and time conversion utilities.

This module provides functions and classes for converting between different
astronomical coordinate systems and time representations, particularly for
the LHAASO observatory. It includes utilities for converting between:
- Modified Julian Date (MJD)
- Local sidereal time (represented as RA at LHAASO)
- Zenith angle (theta)
- Celestial coordinates (RA/Dec)

The module is particularly useful for calculating when a celestial source
will be at a specific zenith angle from the LHAASO observatory.
"""

from autoray import numpy as anp
import numpy as np
import math

from astropy import units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz
from astropy.coordinates.erfa_astrom import erfa_astrom, ErfaAstromInterpolator


def distance(ras1_rad, decs1_rad, ras2_rad, decs2_rad):
    """
    Calculate the angular distance between two points on the celestial sphere.
    
    This function uses the Haversine formula to calculate the great-circle distance
    between two points specified by their right ascension and declination.
    
    Args:
        ras1_rad: Right ascension of first point in radians
        decs1_rad: Declination of first point in radians
        ras2_rad: Right ascension of second point in radians
        decs2_rad: Declination of second point in radians
        
    Returns:
        float: Angular distance in radians
        
    Note:
        Input arrays should have compatible shapes for broadcasting.
    """

    xp = anp
    return 2 * xp.arcsin(
        xp.sqrt(
            xp.sin((decs1_rad - decs2_rad) / 2) ** 2
            + xp.cos(decs1_rad)
            * xp.cos(decs2_rad)
            * xp.sin((ras1_rad - ras2_rad) / 2) ** 2
        )
    )


class theta_mjd(object):
    """
    Base class for converting between zenith angle (theta) and Modified Julian Date (MJD).
    
    This class provides methods for converting between zenith angles and time (MJD),
    which is useful for determining when a celestial source will be at a specific
    zenith angle from the LHAASO observatory.
    
    Attributes:
        mjd_ratio: Ratio between sidereal day and solar day (approximately 0.9972695)
        mjd0_default: Default reference MJD (60000)
        lat_lhaaso: Latitude of LHAASO observatory in radians
        lon_lhaaso: Longitude of LHAASO observatory in radians
        lhaaso_site: EarthLocation object for LHAASO site
    """

    mjd_ratio = 0.9972695  # Ratio between sidereal day and solar day

    mjd0_default = 60000  # Default reference MJD

    lat_lhaaso = np.deg2rad(29.357656306).item()
    lon_lhaaso = np.deg2rad(100.138794639).item()

    lhaaso_site = EarthLocation(
        lat=lat_lhaaso * u.rad, lon=lon_lhaaso * u.rad, height=4400 * u.m
    )

    def __init__(self, mjd0=None) -> None:
        """
        Initialize the theta_mjd converter with a reference MJD.
        
        Args:
            mjd0: Reference Modified Julian Date. If None, uses the default value.
                 Results will be in range [mjd0, mjd0+mjd_ratio]
        """
        self.mjd0 = mjd0
        if self.mjd0 is None:
            self.mjd0 = self.mjd0_default

        # Calculate the sidereal time at the reference MJD
        self._raoffset_total = (
            Time(self.mjd0, format="mjd", location=self.lhaaso_site)
            .sidereal_time("apparent")
            .rad
        )

    def get_mjdlow(self, ras):
        """
        Get the MJD when the local hour angle at LHAASO equals the given RA.
        
        Args:
            ras: Right ascension in radians
            
        Returns:
            float: Modified Julian Date
        """
        raslhaaso = ras
        return self.ralhaaso2mjd(raslhaaso)

    def get_obstime(self, decs, thetas):
        """
        Calculate the time period from minimum zenith angle to the specified zenith angle.
        
        Args:
            decs: Declination in radians
            thetas: Zenith angle in radians
            
        Returns:
            float: Time period in days
        """
        xp = anp
        dra = 2 * xp.arcsin(
            xp.sqrt(
                (xp.sin(thetas / 2) ** 2 - xp.sin((decs - self.lat_lhaaso) / 2) ** 2)
                / (xp.cos(decs) * xp.cos(self.lat_lhaaso))
            )
        )
        return dra / (2 * math.pi) * self.mjd_ratio

    def wrap_mjd(self, mjds, mjdend=None):
        """
        Wrap MJD values to be within a specific range.
        
        This ensures all MJD values are within the range [mjdend-mjd_ratio, mjdend).
        
        Args:
            mjds: Array of MJD values to wrap
            mjdend: End of the range. If None, uses self.mjd0.
            
        Returns:
            Array of wrapped MJD values
        """
        if mjdend is None:
            mjdend = self.mjd0

        xp = anp
        mjds = mjds - xp.ceil((mjds - mjdend) / self.mjd_ratio) * self.mjd_ratio
        return mjds

    def mjd2ralhaaso(self, mjds):
        """
        Convert MJD to local hour angle at LHAASO (represented as RA).
        
        Args:
            mjds: Modified Julian Date(s)
            
        Returns:
            float: Local hour angle in radians, in range [0, 2π)
        """
        ras_lhaaso = (
            2 * math.pi / self.mjd_ratio * (mjds - self.mjd0) + self._raoffset_total
        )
        ras_lhaaso = ras_lhaaso - np.floor(ras_lhaaso / (2 * math.pi)) * 2 * math.pi
        return ras_lhaaso

    def is_theta_possible(self, thetas, decs):
        """
        Check if a zenith angle is possible for a given declination.
        
        Args:
            thetas: Zenith angle(s) in radians
            decs: Declination(s) in radians
            
        Returns:
            bool: True if the zenith angle is possible, False otherwise
        """
        thetas_min = anp.abs(decs - self.lat_lhaaso)
        return thetas > thetas_min

    def ralhaaso2mjd(self, ras_lhaaso):
        """
        Convert local hour angle at LHAASO to MJD.
        
        Args:
            ras_lhaaso: Local hour angle in radians
            
        Returns:
            float: Modified Julian Date
        """
        return self.mjd0 + self.mjd_ratio / (2 * math.pi) * (
            ras_lhaaso - self._raoffset_total
        )

    def dralhaaso_dmjd(self):
        """
        Calculate the derivative of local hour angle with respect to MJD.
        
        Returns:
            float: Derivative value (radians per day)
        """
        return 2 * math.pi / self.mjd_ratio

    def dmjd_dralhaaso(self):
        """
        Calculate the derivative of MJD with respect to local hour angle.
        
        Returns:
            float: Derivative value (days per radian)
        """
        return 1 / self.dralhaaso_dmjd()

    def mjd2theta(self, mjds, ras, decs):
        """
        Convert MJD to zenith angle for a celestial source.
        
        Args:
            mjds: Modified Julian Date(s)
            ras: Right ascension of the source in radians
            decs: Declination of the source in radians
            
        Returns:
            float: Zenith angle in radians
        """
        ras_lhaaso = self.mjd2ralhaaso(mjds)
        thetas = distance(ras_lhaaso, self.lat_lhaaso, ras, decs)
        return thetas

    def dtheta_dmjd(self, mjds, ras, decs):
        """
        Calculate the derivative of zenith angle with respect to MJD.
        
        Args:
            mjds: Modified Julian Date(s)
            ras: Right ascension of the source in radians
            decs: Declination of the source in radians
            
        Returns:
            float: Derivative value (radians per day)
        """
        xp = anp

        ras_lhaaso = self.mjd2ralhaaso(mjds)
        dtemp_dralhaaso = (
            xp.cos(decs)
            * xp.cos(self.lat_lhaaso)
            * xp.cos((ras_lhaaso - ras) / 2)
            * xp.sin((ras_lhaaso - ras) / 2)
        )

        temp = (
            xp.sin((decs - self.lat_lhaaso) / 2) ** 2
            + xp.cos(decs)
            * xp.cos(self.lat_lhaaso)
            * xp.sin((ras - ras_lhaaso) / 2) ** 2
        )
        dtheta_dtemp = xp.sqrt(1 / ((1 - temp) * temp))

        dtheta_mjd = dtheta_dtemp * dtemp_dralhaaso * self.dralhaaso_dmjd()

        return dtheta_mjd

    def theta2mjd(self, thetas, ras, decs):
        """
        Convert zenith angle to MJD for a celestial source.
        
        Args:
            thetas: Zenith angle(s) in radians
            ras: Right ascension of the source in radians
            decs: Declination of the source in radians
            
        Returns:
            float: Modified Julian Date
        """
        xp = anp
        with anp.errstate(invalid="ignore"):
            ras_lhaaso = ras + 2 * xp.arcsin(
                xp.sqrt(
                    (
                        xp.sin(thetas / 2) ** 2
                        - xp.sin((decs - self.lat_lhaaso) / 2) ** 2
                    )
                    / (xp.cos(decs) * xp.cos(self.lat_lhaaso))
                )
            )

        mjds = self.ralhaaso2mjd(ras_lhaaso)
        return mjds

    def dmjd_dtheta(self, thetas, decs):
        """
        Calculate the derivative of MJD with respect to zenith angle.
        
        Args:
            thetas: Zenith angle(s) in radians
            decs: Declination of the source in radians
            
        Returns:
            float: Derivative value (days per radian)
        """
        xp = anp
        temp = (xp.cos(decs - self.lat_lhaaso) - xp.cos(thetas)) * (
            xp.cos(decs + self.lat_lhaaso) + xp.cos(thetas)
        )

        with xp.errstate(invalid="ignore"):
            temp = xp.sqrt(temp)
        with xp.errstate(divide="ignore"):
            dralhaaso_dtheta = xp.sin(thetas) / temp

        dmjd_dtheta = self.dmjd_dralhaaso() * dralhaaso_dtheta
        return dmjd_dtheta


class theta_mjd_grb(theta_mjd):
    """
    Enhanced theta_mjd class for precise calculations with Gamma-Ray Bursts (GRBs).
    
    This class extends the base theta_mjd class to provide more precise calculations
    for specific time periods, particularly useful for analyzing Gamma-Ray Bursts.
    It finds the exact times when a source is at minimum and maximum zenith angles
    within a specified time period.
    
    Attributes:
        _mjd_pivot: Reference MJD (60000)
        mjd_ratio: Ratio between sidereal day and solar day (0.9972695)
    """

    _mjd_pivot = 60000
    mjd_ratio = 0.9972695

    def __init__(self, ra0, dec0, mjdbegin, mjdend) -> None:
        """
        Initialize the GRB theta-MJD converter for a specific source and time period.
        
        Args:
            ra0: Right ascension of the source in radians
            dec0: Declination of the source in radians
            mjdbegin: Start of the time period in MJD
            mjdend: End of the time period in MJD
            
        Raises:
            AssertionError: If mjdend <= mjdbegin or if the time period is too long
        """

        assert mjdend > mjdbegin, (
            f"mjdend should be larger than mjdbegin, {mjdend} {mjdbegin} "
        )
        assert mjdend - mjdbegin < self.mjd_ratio * 1.1, (
            f"mjdbegin mjdend should be less than self.mjd_ratio, {mjdend} {mjdbegin} "
        )

        super().__init__(mjdbegin)

        self.ra0 = ra0
        self.dec0 = dec0
        self._mjdbegin = mjdbegin
        self._mjdend = mjdend

        self._thetabegin = None
        self._thetaend = None

        self._thetalow = None
        self._thetahigh = None

        self._thetamin_period = None
        self._thetamax_period = None

        # self._mjd_pivot=60000
        self._mjdlow = None  # almost most close to (mjdbegin,mjdend)
        self._mjdhigh = None

        self._init()

    def _init(self):
        """
        Initialize the object by finding the times of minimum and maximum zenith angles.
        
        This method calculates:
        1. The MJD when the source is at minimum zenith angle (closest to zenith)
        2. The MJD when the source is at maximum zenith angle (farthest from zenith)
        3. The corresponding zenith angles at these times and at period boundaries
        """
        # Get a rough estimate of when the source crosses the meridian
        mjdlow_rough = super().get_mjdlow(self.ra0)
        mjdlow_rough = super().wrap_mjd(
            mjdlow_rough, mjdend=self._mjdbegin + 0.5 * self.mjd_ratio
        )

        # Set search range based on source declination relative to observatory latitude
        lat_lhaaso = np.deg2rad(29.357656306)
        if np.abs(lat_lhaaso - self.dec0) < np.deg2rad(15):
            mjd0 = mjdlow_rough - 100 / 86400
            mjd1 = mjdlow_rough + 100 / 86400
        elif np.abs(lat_lhaaso - self.dec0) < np.deg2rad(30):
            mjd0 = mjdlow_rough - 500 / 86400
            mjd1 = mjdlow_rough + 500 / 86400
        else:
            mjd0 = mjdlow_rough - 1000 / 86400
            mjd1 = mjdlow_rough + 1000 / 86400

        def shorter_range(mjd0, mjd1):
            """
            Recursively narrow down the time range to find the exact time of minimum/maximum zenith angle.
            
            Args:
                mjd0: Start of the time range in MJD
                mjd1: End of the time range in MJD
                
            Returns:
                tuple: (mjd0, mjd1) narrowed down time range
            """
            np = anp

            mjds = np.linspace(mjd0, mjd1, 100)
            with erfa_astrom.set(ErfaAstromInterpolator(100 * u.s)):
                ps = SkyCoord(ra=self.ra0 * u.rad, dec=self.dec0 * u.rad).transform_to(
                    AltAz(location=self.lhaaso_site, obstime=Time(mjds, format="mjd"))
                )
            alts = ps.alt.rad
            dalts = np.diff(alts)
            indexes = np.argwhere(dalts[:-1] * dalts[1:] < 0)

            if len(indexes) == 0:
                thetas = math.pi / 2 - alts
                if thetas[0] > thetas[1]:
                    mjd0 = mjd1 - 1 / 86400
                    mjd1 = mjd0 + 500 / 86400
                else:
                    mjd1 = mjd0 + 1 / 86400
                    mjd0 = mjd1 - 500 / 86400

                return shorter_range(mjd0, mjd1)

            assert len(indexes) == 1, f"len(indexes)!=1  {len(indexes)}"

            index = indexes[0, 0] + 1
            mjd0 = mjds[index - 1]
            mjd1 = mjds[index + 1]
            if mjd1 - mjd0 < 1 / 86400 * 0.1:
                return mjd0, mjd1
            else:
                return shorter_range(mjd0, mjd1)

        mjd0, mjd1 = shorter_range(mjd0, mjd1)
        mjdlow = (mjd0 + mjd1) / 2
        self._mjdlow = mjdlow

        mjdrough = mjdlow + 0.5 * self.mjd_ratio
        mjd0, mjd1 = shorter_range(mjdrough - 100 / 86400, mjdrough + 100 / 86400)
        self._mjdhigh = (mjd0 + mjd1) / 2

        with erfa_astrom.set(ErfaAstromInterpolator(100 * u.s)):
            ps = SkyCoord(ra=self.ra0 * u.rad, dec=self.dec0 * u.rad).transform_to(
                AltAz(
                    location=self.lhaaso_site,
                    obstime=Time(
                        [self._mjdbegin, self._mjdend, self._mjdlow, self._mjdhigh],
                        format="mjd",
                    ),
                )
            )

        self._thetabegin, self._thetaend, self._thetalow, self._thetahigh = (
            math.pi / 2 - ps.alt.rad
        )

        assert self._mjdhigh > self._mjdend, (
            f"Error, not implemented, cannot deal with such a period {self._mjdbegin} {self._mjdend} {self._mjdlow}  {self._mjdhigh}"
        )

        if self._mjdlow > self._mjdend or self._mjdlow < self._mjdbegin:
            self._thetamin_period = min(self._thetabegin, self._thetaend)
            self._thetamax_period = max(self._thetabegin, self._thetaend)

        else:
            self._thetamin_period = self._thetalow
            self._thetamax_period = max(self._thetabegin, self._thetaend)

    def get_mjdlow(self):
        """
        Get the MJD when the source is at minimum zenith angle.
        
        Returns:
            float: Modified Julian Date when the source is closest to zenith
        """
        return self._mjdlow

    def get_mjdhigh(self):
        """
        Get the MJD when the source is at maximum zenith angle.
        
        Returns:
            float: Modified Julian Date when the source is farthest from zenith
        """
        return self._mjdhigh

    def get_thetalow(self):
        """
        Get the minimum zenith angle of the source.
        
        Returns:
            float: Minimum zenith angle in radians
        """
        return self._thetalow

    def get_thetahigh(self):
        """
        Get the maximum zenith angle of the source.
        
        Returns:
            float: Maximum zenith angle in radians
        """
        return self._thetahigh

    def get_thetamax_period(self):
        """
        Get the maximum zenith angle within the specified period.
        
        Returns:
            float: Maximum zenith angle in radians within the period
        """
        return self._thetamax_period

    def get_thetamin_period(self):
        """
        Get the minimum zenith angle within the specified period.
        
        Returns:
            float: Minimum zenith angle in radians within the period
        """
        return self._thetamin_period

    def get_mjdbegin(self):
        """
        Get the beginning MJD of the period.
        
        Returns:
            float: Beginning Modified Julian Date of the period
        """
        return self._mjdbegin

    def get_mjdend(self):
        """
        Get the ending MJD of the period.
        
        Returns:
            float: Ending Modified Julian Date of the period
        """
        return self._mjdend

    def get_thetabegin(self):
        """
        Get the zenith angle at the beginning of the period.
        
        Returns:
            float: Zenith angle in radians at the beginning of the period
        """
        return self._thetabegin

    def get_thetaend(self):
        """
        Get the zenith angle at the end of the period.
        
        Returns:
            float: Zenith angle in radians at the end of the period
        """
        return self._thetaend

    def theta_trans(self, thetas, precision=1 / 86400):
        """
        Convert zenith angles to MJDs with high precision.
        
        This method provides a more precise conversion from zenith angle to MJD
        than the base class method, using interpolation for better accuracy.
        Results are guaranteed to be within the range (self._mjdlow, self._mjdhigh).
        
        Args:
            thetas: Zenith angle(s) in radians
            precision: Desired precision in MJD (default: 1/86400 = 1 second)
            
        Returns:
            tuple: (mjds, dmjd_dtheta) where:
                - mjds is the array of MJD values
                - dmjd_dtheta is the derivative of MJD with respect to zenith angle
        """

        np = anp
        # xp=ar.infer_backend(thetas)
        # thetas=ar.to_backend(..., "numpy")(thetas)
        # if xp is not np:
        #    thetas=thetas.get()

        mjds_rough = super().theta2mjd(thetas, self.ra0, self.dec0)
        theta_medien = self._thetahigh + self._thetalow
        sel = np.isnan(mjds_rough) & (thetas > theta_medien)
        mjds_rough[sel] = self._mjdhigh
        sel = np.isnan(mjds_rough) & (thetas < theta_medien)
        mjds_rough[sel] = self._mjdlow

        mjds_rough = super().wrap_mjd(mjds_rough, mjdend=self._mjdhigh)

        indexes_theta = np.argsort(mjds_rough)
        thetas_inter = thetas[indexes_theta]
        mjds_rough_inter = mjds_rough[indexes_theta]

        nsplit = (
            int((mjds_rough_inter[-1] - mjds_rough_inter[0]) / (5000 * precision)) + 1
        )
        if nsplit == 1:
            list_thetas_inter = [thetas_inter]
        else:
            temp_edge_mjd = np.linspace(
                mjds_rough_inter[0], mjds_rough_inter[-1], nsplit + 1
            )[1:-1]
            index_temp = (
                np.searchsorted(mjds_rough_inter, temp_edge_mjd, side="right") - 1
            )
            list_thetas_inter = np.array_split(thetas_inter, index_temp)

        list_mjds = []
        list_dmjd_dtheta = []

        for thetas_item in list_thetas_inter:
            if len(thetas_item) == 0:
                continue

            temp = super().theta2mjd(
                np.array([thetas_item[0], thetas_item[-1]]), self.ra0, self.dec0
            )
            mjd0, mjd1 = super().wrap_mjd(temp, mjdend=self._mjdhigh)

            mjd0 = max(self._mjdlow, mjd0 - 1300 / 86400)
            mjd1 = min(self._mjdhigh, mjd1 + 1300 / 86400)
            mjds_sub = np.linspace(mjd0, mjd1, int((mjd1 - mjd0) / precision) + 1)
            thetas_sub = self.mjd2theta(mjds_sub)

            width_mjd_sub = np.diff(mjds_sub)
            width_theta_sub = np.diff(thetas_sub)
            indexes_sub = np.searchsorted(thetas_sub, thetas_item, side="right") - 1
            dmjd_dtheta = width_mjd_sub[indexes_sub] / width_theta_sub[indexes_sub]

            mjds_sub_out = mjds_sub[indexes_sub] + dmjd_dtheta * (
                thetas_item - thetas_sub[indexes_sub]
            )
            list_mjds.append(mjds_sub_out)
            list_dmjd_dtheta.append(dmjd_dtheta)

        mjds_out = np.concatenate(list_mjds)
        dmjd_dtheta_out = np.concatenate(list_dmjd_dtheta)

        mjds_extern = np.empty_like(mjds_out)
        mjds_extern[indexes_theta] = mjds_out

        dmjd_dtheta_extern = np.empty_like(dmjd_dtheta_out)
        dmjd_dtheta_extern[indexes_theta] = dmjd_dtheta_out

        return mjds_extern, dmjd_dtheta_extern

    def dtheta_dmjd(self, mjds, ras, decs):
        """not test"""
        xp = anp

        ras_lhaaso = self.mjd2ralhaaso(mjds)
        dtemp_dralhaaso = (
            xp.cos(decs)
            * xp.cos(self.lat_lhaaso)
            * xp.cos((ras_lhaaso - ras) / 2)
            * xp.sin((ras_lhaaso - ras) / 2)
        )

        temp = (
            xp.sin((decs - self.lat_lhaaso) / 2) ** 2
            + xp.cos(decs)
            * xp.cos(self.lat_lhaaso)
            * xp.sin((ras - ras_lhaaso) / 2) ** 2
        )
        dtheta_dtemp = xp.sqrt(1 / ((1 - temp) * temp))

        dtheta_mjd = dtheta_dtemp * dtemp_dralhaaso * self.dralhaaso_dmjd()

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

    def mjd2theta(self, mjds):
        with erfa_astrom.set(ErfaAstromInterpolator(100 * u.s)):
            ps = SkyCoord(ra=self.ra0 * u.rad, dec=self.dec0 * u.rad).transform_to(
                AltAz(location=self.lhaaso_site, obstime=Time(mjds, format="mjd"))
            )
        thetas = math.pi / 2 - ps.alt.rad
        return thetas


class dist_theta(theta_mjd):
    def __init__(self, mjd0=None, alive=None):
        assert alive is not None, "alive must not None"
        super().__init__(mjd0=mjd0)

        self.alive = alive

    def dist(self, thetas, ra0, dec0):
        """
        return dsec/dtheta
        """

        # return self.dmjd_dtheta(thetas,ra=ra0,dec=dec0)*86400
        pass
