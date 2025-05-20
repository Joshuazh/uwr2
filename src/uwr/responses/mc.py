try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None

"""
Module for handling Monte Carlo (MC) simulation data to generate instrument responses,
particularly tailored for Gamma-Ray Burst (GRB) observations using existing MC datasets
(e.g., from Crab Nebula simulations or full-sky simulations).

This module provides classes to load MC events, re-weight them according to a specific
source spectrum and observation geometry (defined by RA, Dec, and time window),
and transform event times and zenith angles to match the target observation.
"""
import logging

import numpy as np
import uproot

from .. import util

logger = logging.getLogger(__name__)
theta2mjd = util.theta2mjd


class mc_grb_from_crab(object):
    """
    Generates GRB response events based on Crab Nebula Monte Carlo simulations.

    Loads MC events simulated for the Crab Nebula, selects events within the
    observable zenith angle range of the target GRB, and re-weights them
    based on a power-law spectrum and the GRB's transit time characteristics.
    The final output provides MC events (energy, time) suitable for simulating
    the detector response to the GRB, weighted such that the expected number
    of events can be calculated by multiplying with the GRB flux:
    Expected Counts = flux(self.events["mc_tev"], self.events["mc_sec"]) * self.events["mc_weight"]

    Attributes:
        ra0 (float): Right Ascension of the target GRB (radians).
        dec0 (float): Declination of the target GRB (radians).
        mjdbegin (float): Start time of the GRB observation window (MJD).
        mjdend (float): End time of the GRB observation window (MJD).
        mjd0 (float): Reference time (MJD) for calculating relative seconds.
                      Defaults to mjdbegin if None.
        events (dict): Dictionary containing the processed MC event data arrays
                       (e.g., 'mc_tev', 'mc_sec', 'ergest', 'mc_weight').
    """

    def __init__(self, ra0, dec0, mjdbegin, mjdend, mjd0):
        """
        Initializes the mc_grb_from_crab instance.

        Args:
            ra0 (float): Right Ascension of the target GRB (radians).
            dec0 (float): Declination of the target GRB (radians).
            mjdbegin (float): Start time of the GRB observation window (MJD).
            mjdend (float): End time of the GRB observation window (MJD).
            mjd0 (float): Reference time (MJD) used as time zero for calculating
                          event times in seconds ('mc_sec'). If None, mjdbegin is used.
        """

        self.ra0 = ra0
        self.dec0 = dec0
        self.mjdbegin = mjdbegin
        self.mjdend = mjdend
        self.mjd0 = mjd0
        if self.mjd0 is None:
            self.mjd0 = self.mjdbegin  # Default reference MJD

    def to_gpu(self):
        """
        Moves the event data arrays to the GPU using CuPy.
        
        This method transfers all arrays in the events dictionary to GPU memory
        for faster computation when using CUDA-enabled GPUs. This is particularly
        useful for large datasets or computationally intensive operations.
        """
        if not HAS_CUPY:
            raise ImportError("cupy is required for this functionality")

        for key in self.events.keys():
            self.events[key] = cp.array(self.events[key])

    def to_cpu(self):
        """
        Moves the event data arrays back to the CPU from the GPU.
        
        This method transfers all arrays in the events dictionary from GPU memory
        back to CPU memory. This is useful after GPU computations are complete,
        especially when the results need to be saved to disk or used with libraries
        that don't support GPU arrays.
        """
        if not HAS_CUPY:
            raise ImportError("cupy is required for this functionality")

        for key in self.events.keys():
            self.events[key] = cp.asnumpy(self.events[key])

    def load(self, infile_mc, f0, alpha, epiv, transit, **kw):
        """
        Loads and processes Crab MC data to simulate GRB response.

        Reads MC events from a ROOT file, applies spectral re-weighting based
        on a power-law flux model (f0, alpha, epiv), adjusts weights based on
        transit time differences between Crab and the GRB, and calculates
        event times in seconds relative to mjd0.

        Args:
            infile_mc (str): Path to the input Crab MC ROOT file (e.g., 'file.root').
                             Should contain a TTree named 'wcdaevent'.
            f0 (float): Normalization flux constant for the Crab spectrum
                        at epiv (e.g., in units of 1 / (TeV * cm^2 * s)).
            alpha (float): Spectral index for the Crab power-law spectrum (E^-alpha).
            epiv (float): Pivot energy for the Crab spectrum (e.g., in TeV).
            transit (float): Effective transit time used in the original Crab MC
                             simulation weighting (in seconds). This is used to
                             normalize the original weights.
            **kw: Additional keyword arguments (currently unused).
        """
        keys = ["mc_theta", "mc_tev", "ergest", "mc_weight"]
        # Load required branches from the MC file
        events = uproot.open(infile_mc + ":wcdaevent").arrays(keys, library="np")

        # events["log10tev"]=np.log10(events["mc_tev"]) # Optional: log energy

        # --- Calculate GRB observation window and select relevant MC events ---
        tooltrans_grb = theta2mjd.theta_mjd_grb(
            self.ra0, self.dec0, self.mjdbegin, self.mjdend
        )
        tooltrans = theta2mjd.theta_mjd()  # Tool for Crab transit calculations

        # Get the min/max zenith angle (theta) during the GRB observation period
        thetamin = tooltrans_grb.get_thetamin_period()
        thetamax = tooltrans_grb.get_thetamax_period()

        # Select MC events within the GRB's observable zenith angle range
        sel = (events["mc_theta"] < thetamax) & (events["mc_theta"] > thetamin)
        for key in events.keys():
            events[key] = events[key][sel]

        # --- Re-weight MC events ---
        # 1. Normalize original MC weight by the Crab transit time used in simulation
        events["mc_weight"] = events["mc_weight"] / (2 * transit) # Factor of 2 likely accounts for rise/set
        # 2. Re-weight based on the ratio of the target GRB spectrum (assumed power-law)
        #    to the original Crab spectrum used for MC generation.
        #    Here, it effectively removes the Crab spectral weighting.
        #    The target GRB flux will be applied later when calculating expected counts.
        events["mc_weight"] = events["mc_weight"] / (
            f0 * (events["mc_tev"] / epiv) ** (-alpha)
        )

        # --- Handle cases where GRB theta_min < Crab MC theta_min ---
        events_more = {} # Dictionary to store events from the 'borrowed' theta range
        thetamin_crab = np.deg2rad(np.abs(29.357656306 - 22.02)) # Approx. Crab min theta at LHAASO latitude
        if thetamin < thetamin_crab:
            logger.warning(
                f"MC data is incomplete, [deg]: min theta for model < min theta for MC. data: {np.rad2deg(thetamin)} {np.rad2deg(thetamax)}, MC: ({np.rad2deg(thetamin_crab)}, ...). Try to use data at close theta"
            )

            # Define a range around the Crab minimum theta to 'borrow' events from
            delta_theta = np.abs(thetamin_crab - thetamin)
            sel_more = events["mc_theta"] < thetamin_crab + delta_theta # Select events just above Crab min theta

            # Copy selected events to events_more
            for key, value in events.items():
                events_more[key] = value[sel_more]

            if events_more: # Check if any events were selected
                # Calculate Crab transit time derivative for the borrowed events
                dmjd_dtheta_crab_more = tooltrans.dmjd_dtheta(
                    events_more["mc_theta"], decs=np.deg2rad(22.02) # Crab declination
                )
                # Shift the theta of borrowed events down to fill the missing range
                events_more["mc_theta"] = events_more["mc_theta"] - delta_theta

                # Ensure the shifted thetas are still within the GRB's observable range
                sel_shifted = (events_more["mc_theta"] < thetamax) & (
                    events_more["mc_theta"] > thetamin
                )
                for key in events_more.keys():
                    events_more[key] = events_more[key][sel_shifted]

                if events_more["mc_theta"].size == 0:
                    logger.warning("No MC data at close theta after shifting.")
                    events_more = {} # Clear if no valid events remain
                else:
                    # Calculate GRB transit time and derivative for the shifted events
                    mjds_grb_more, dmjd_dtheta_grb_more = tooltrans_grb.theta_trans(
                        events_more["mc_theta"]
                    )
                    events_more["mjd"] = mjds_grb_more # Assign MJD based on shifted theta

                    # Filter the Crab derivative array
                    dmjd_dtheta_crab_more = dmjd_dtheta_crab_more[sel_shifted]

                    # Calculate the ratio of time spent per unit theta for GRB vs Crab
                    dmjd_ratio_more = dmjd_dtheta_grb_more / dmjd_dtheta_crab_more
                    # Apply this ratio to the weights of the borrowed events
                    events_more["mc_weight"] = events_more["mc_weight"] * dmjd_ratio_more

        # --- Calculate transit time weighting for the main event sample ---
        # Calculate Crab transit time derivative for the original theta range
        dmjd_dtheta_crab = tooltrans.dmjd_dtheta(
            events["mc_theta"], decs=np.deg2rad(22.02) # Crab declination
        )

        if events["mc_theta"].size == 0 and not events_more:
            logger.warning("No MC data selected for the given GRB parameters.")
            self.events = {key: np.array([]) for key in keys if key != "mc_theta"}
            self.events["mc_sec"] = np.array([])
            return
        elif events["mc_theta"].size > 0:
            # Calculate GRB transit time and derivative for the original theta range
            mjds_grb, dmjd_dtheta_grb = tooltrans_grb.theta_trans(events["mc_theta"])
            events["mjd"] = mjds_grb # Assign MJD based on original theta

            # Calculate and apply the time weighting ratio
            dmjd_ratio = dmjd_dtheta_grb / dmjd_dtheta_crab
            events["mc_weight"] = events["mc_weight"] * dmjd_ratio

        # --- Combine original and borrowed events if necessary ---
        if events_more:
            for key in events.keys():
                # Ensure 'mjd' exists in the main events dict before concatenating
                if key == 'mjd' and key not in events:
                    events[key] = np.array([]) # Initialize if it wasn't created (e.g., if original selection was empty)
                events[key] = np.concatenate([events[key], events_more[key]])

        # --- Final time adjustments and cleanup ---
        # Sort events (optional, but can be useful)
        indexes = np.argsort(events["mc_theta"])
        # indexes=np.arange(len(events["mc_weight"])) # Alternative: keep original order
        # np.random.default_rng(seed=100).shuffle(indexes) # Alternative: shuffle
        for key in events.keys():
            events[key] = events[key][indexes]

        # Handle MJD folding/wrapping around the local meridian transit (mjdlow)
        # This ensures correct time assignment when the observation window crosses midnight
        # or the source transits.
        mjdlow = tooltrans_grb.get_mjdlow() # MJD of lowest zenith angle (highest elevation)
        if self.mjdend < mjdlow:
            # If observation ends before transit, reflect times around transit
            events["mjd"] = 2 * mjdlow - events["mjd"]
        elif self.mjdbegin < mjdlow < self.mjdend:
            # If observation window crosses the transit
            # Identify the minimum theta reached during the observation window parts
            theta_temp = min(
                tooltrans_grb.get_thetabegin(), tooltrans_grb.get_thetaend()
            )
            # Select events that occur *before* the source reaches theta_temp (i.e., during the first part of the transit)
            sel_first_half = events["mc_theta"] > theta_temp # Note: theta decreases towards transit

            # Double the weight for events occurring only once (before reaching theta_temp)
            # because the MC simulation covers both rise and set, but the GRB might only be observed during one.
            # This logic seems complex and might need verification based on how transit is defined.
            # It assumes events with theta > theta_temp happen only once in the window.
            events["mc_weight"][sel_first_half] = events["mc_weight"][sel_first_half] * 2

            # Reflect the MJD for every second event in the first half
            # This seems to distribute events symmetrically around the transit time.
            # The exact purpose requires deeper understanding of the theta_mjd tool.
            indexes_to_reflect = np.argwhere(sel_first_half).flatten()[1::2] # Get indices of alternate events in the first half
            if indexes_to_reflect.size > 0:
                events["mjd"][indexes_to_reflect] = 2 * mjdlow - events["mjd"][indexes_to_reflect]

        # Convert MJD to seconds relative to the reference MJD (mjd0)
        events["mc_sec"] = (events["mjd"] - self.mjd0) * 86400

        # Remove intermediate columns
        del events["mjd"]
        del events["mc_theta"]

        # Store the final processed events
        self.events = events
        return


class mc_grb_from_fullsky(object):
    """
    Generates GRB response events based on full-sky Monte Carlo simulations.

    Loads MC events simulated over a wide range of zenith angles (full sky),
    selects events within the observable zenith angle range of the target GRB,
    and re-weights them based on a power-law spectrum and the GRB's transit
    time characteristics, accounting for the solid angle coverage of the MC.
    The final output provides MC events (energy, time) suitable for simulating
    the detector response to the GRB, weighted such that the expected number
    of events can be calculated by multiplying with the GRB flux:
    Expected Counts = flux(self.events["mc_tev"], self.events["mc_sec"]) * self.events["mc_weight"]

    Attributes:
        ra0 (float): Right Ascension of the target GRB (radians).
        dec0 (float): Declination of the target GRB (radians).
        mjdbegin (float): Start time of the GRB observation window (MJD).
        mjdend (float): End time of the GRB observation window (MJD).
        mjd0 (float): Reference time (MJD) for calculating relative seconds.
                      Defaults to mjdbegin if None.
        events (dict): Dictionary containing the processed MC event data arrays
                       (e.g., 'mc_tev', 'mc_sec', 'ergest', 'mc_weight').
    """

    def __init__(self, ra0, dec0, mjdbegin, mjdend, mjd0):
        """
        Initializes the mc_grb_from_fullsky instance.

        Args:
            ra0 (float): Right Ascension of the target GRB (radians).
            dec0 (float): Declination of the target GRB (radians).
            mjdbegin (float): Start time of the GRB observation window (MJD).
            mjdend (float): End time of the GRB observation window (MJD).
            mjd0 (float): Reference time (MJD) used as time zero for calculating
                          event times in seconds ('mc_sec'). If None, mjdbegin is used.
        """

        self.ra0 = ra0
        self.dec0 = dec0
        self.mjdbegin = mjdbegin
        self.mjdend = mjdend
        self.mjd0 = mjd0
        if self.mjd0 is None:
            self.mjd0 = self.mjdbegin # Default reference MJD

    def to_gpu(self):
        """
        Moves the event data arrays to the GPU using CuPy.
        
        This method transfers all arrays in the events dictionary to GPU memory
        for faster computation when using CUDA-enabled GPUs. This is particularly
        useful for large datasets or computationally intensive operations.
        """
        if not HAS_CUPY:
            raise ImportError("cupy is required for this functionality")

        for key in self.events.keys():
            self.events[key] = cp.array(self.events[key])

    def load(self, infile_mc, f0, alpha, epiv, t_mc, **kw):
        """
        Loads and processes full-sky MC data to simulate GRB response.

        Reads MC events from a ROOT file, selects events based on the GRB's
        zenith angle range, applies spectral re-weighting (f0, alpha, epiv),
        adjusts weights based on the total MC simulation time (t_mc), solid angle,
        and the GRB's transit characteristics (dmjd_dtheta_grb), and calculates
        event times in seconds relative to mjd0.

        Args:
            infile_mc (str): Path to the input full-sky MC ROOT file (e.g., 'file.root').
                             Should contain a TTree named 'wcdaevent'.
            f0 (float): Normalization flux constant for the reference spectrum used
                        in MC generation (e.g., in units of 1 / (TeV * cm^2 * s)).
            alpha (float): Spectral index for the reference power-law spectrum (E^-alpha)
                           used in MC generation.
            epiv (float): Pivot energy for the reference spectrum (e.g., in TeV).
            t_mc (float): Total effective time simulated in the full-sky MC
                          (in seconds). Used for normalizing weights.
            **kw: Additional keyword arguments (currently unused).
        """
        keys = ["mc_theta", "mc_tev", "ergest", "mc_weight"]
        # Load required branches
        events = uproot.open(infile_mc + ":wcdaevent").arrays(keys, library="np")

        # events["log10tev"]=np.log10(events["mc_tev"]) # Optional: log energy

        # --- Calculate GRB observation window and select relevant MC events ---
        tooltrans_grb = theta2mjd.theta_mjd_grb(
            self.ra0, self.dec0, self.mjdbegin, self.mjdend
        )
        # Get the min/max zenith angle (theta) during the GRB observation period
        thetamin = tooltrans_grb.get_thetamin_period()
        thetamax = tooltrans_grb.get_thetamax_period()

        # Select MC events within the GRB's observable zenith angle range
        sel = (events["mc_theta"] < thetamax) & (events["mc_theta"] > thetamin)

        assert sel.any(), (
            f"No MC events found within the GRB zenith angle range [deg]: {np.rad2deg(thetamin)} to {np.rad2deg(thetamax)}"
        )

        for key in events.keys():
            events[key] = events[key][sel]

        # --- Re-weight MC events ---
        # 1. Normalize original MC weight by the reference spectrum, total MC time,
        #    and the solid angle factor (sin(2*theta) arises from integrating over azimuth).
        #    This removes the weighting applied during MC generation.
        events["mc_weight"] = events["mc_weight"] / (
            f0
            * (events["mc_tev"] / epiv) ** (-alpha)
            * t_mc
            * np.pi
            * np.sin(2 * events["mc_theta"]) # Solid angle element factor d(cos theta) dphi -> sin(theta)cos(theta)dtheta dphi? Check MC generation details. Assuming dOmega ~ sin(2theta)dtheta
        )

        # --- Apply GRB transit time weighting ---
        # Calculate GRB transit time (MJD) and derivative (dMJD/dTheta)
        mjds_grb, dmjd_dtheta_grb = tooltrans_grb.theta_trans(events["mc_theta"])
        events["mjd"] = mjds_grb # Assign MJD based on GRB transit

        # 2. Apply weighting based on the time the GRB spends per unit zenith angle (dMJD/dTheta).
        #    Convert dMJD/dTheta to seconds/radian.
        events["mc_weight"] = events["mc_weight"] * (dmjd_dtheta_grb * 86400)

        # --- Final time adjustments and cleanup ---
        # Sort events (optional)
        indexes = np.argsort(events["mc_theta"])
        # indexes=np.arange(len(events["mc_weight"])) # Alternative: keep original order
        # np.random.default_rng(seed=100).shuffle(indexes) # Alternative: shuffle
        for key in events.keys():
            events[key] = events[key][indexes]

        # Handle MJD folding/wrapping around the local meridian transit (mjdlow)
        mjdlow = tooltrans_grb.get_mjdlow()
        if self.mjdend < mjdlow:
            # If observation ends before transit, reflect times
            events["mjd"] = 2 * mjdlow - events["mjd"]
        elif self.mjdbegin < mjdlow < self.mjdend:
            # If observation window crosses the transit
            theta_temp = min(
                tooltrans_grb.get_thetabegin(), tooltrans_grb.get_thetaend()
            )
            # Select events occurring *before* the source reaches theta_temp
            sel_first_half = events["mc_theta"] < theta_temp # Corrected logic: theta decreases towards transit

            # Reflect MJD for the part of the transit *after* reaching the minimum theta (theta_temp)
            # if the observation started before transit and ended after.
            # This handles the case where the source rises, transits, and sets within the window.
            if tooltrans_grb.get_thetabegin() > tooltrans_grb.get_thetaend(): # Check if source sets after rising
                sel_second_half = ~sel_first_half # Events after reaching min theta
                events["mjd"][sel_second_half] = (
                    2 * mjdlow - events["mjd"][sel_second_half]
                )

            # Double the weight for events occurring only once (before reaching theta_temp)
            # This part seems identical to the crab version and might need review.
            # It assumes events with theta < theta_temp happen only once if the window doesn't cover the full transit.
            events["mc_weight"][sel_first_half] = events["mc_weight"][sel_first_half] * 2

            # Reflect the MJD for every second event in the first half
            # Similar complex logic as in the crab version, likely distributing events around transit.
            indexes_to_reflect = np.argwhere(sel_first_half).flatten()[1::2]
            if indexes_to_reflect.size > 0:
                events["mjd"][indexes_to_reflect] = 2 * mjdlow - events["mjd"][indexes_to_reflect]

        # Convert MJD to seconds relative to the reference MJD (mjd0)
        events["mc_sec"] = (events["mjd"] - self.mjd0) * 86400

        # Remove intermediate columns
        del events["mjd"]
        del events["mc_theta"]

        # Store the final processed events
        self.events = events
