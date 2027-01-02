import jax
import jax.numpy as jnp
from functools import partial

import cosmicjellyfish.configs.config as cfg
import cosmicjellyfish.LSSsurvey.spectro_obs as spec_obs
from cosmicjellyfish.utilities.utils import physmath as upm

def volume_bin(zi, zj, di, dj):
    """
    Calculates the comoving volume of a spherical shell
    
    Parameters
    ----------
    zi : float, jax.numpy.ndarray
        Redshift of the inner sphere
    zj : float, jax.numpy.ndarray
        Redshift of the outer sphere
    di : float, jax.numpy.ndarray
        angular diameter distance at the inner redshift
    dj : float, jax.numpy.ndarray
        angular diameter distance at the outer redshift
    Returns
    -------
    float, jax.numpy.ndarray
        Volume of the comoving spherical shell between zj and zi
    """
    sphere_vol = (4 * jnp.pi / 3) * (jnp.power((1 + zj) * dj, 3) - jnp.power((1 + zi) * di, 3))
    return sphere_vol   

def volume_survey(V_bin, fsky):
    """
    Calculates the survey volume of a redshift bin
    
    Parameters
    ----------
    V_bin : float, jax.numpy.ndarray
        The comoving volume of the bin
    fsky : float, jax.numpy.ndarray

    Returns
    -------
    float
        survey volume of the redshift bin
    """
    vol = fsky * V_bin
    return vol

def n_density(dz, dnz, V_bin):
    """
    Calculate the comoving number density of the probe
    """    
    ndens = (dnz * dz) / V_bin
    return upm.areasky() * ndens  ## multiply with the full sky area in degrees

def Tsys_func(T):
    """
    Calculates Tsys in mK

    """
    units = 1000  # convert from K to mK
    Tsys_mK = units * T
    return Tsys_mK

def P_noise_21(z, fsky_IM, f_21, t_tot, comoving_z, H, Tsys, temp, alpha, beta):
    """
    Compute the shotnoise of the 21 centimeter intensity mapping probe
    """
    pref = (2 * jnp.pi * fsky_IM) / (f_21 * t_tot)
    cosmo =  ((1 + z) ** 2 * comoving_z ** 2) / H
    T_term = (Tsys / temp)**2
    noise = pref * cosmo * T_term * (alpha / beta**2)
    return noise

@partial(jax.jit, static_argnums=(3,4))
def noisy_P_ij(P_noise, n, P_obs_ij, si="I", sj="g"):
    if si == "I" and sj == "I":
        noiseterm = P_noise
    elif si == "g" and sj == "g":
        noiseterm = 1 / n
    else:
        noiseterm = 0
    pnoisy_ij=P_obs_ij + noiseterm
    return pnoisy_ij

def veff(P_obs, n):
    """
    calculate the effective volume entering the covariance of the galaxy clustering probe
    """
    npobs = n * P_obs
    prefactor = 1 / (8 * (jnp.pi**2))
    covterm = prefactor * jnp.power(npobs / (1 + npobs), 2)
    return covterm

def veff_II(P_obs_II, P_noisy, zi, z_min, z_max):
    """
    calculate the effective volume entering the covariance of the line intensity mapping probe
    """
    prefactor = 1 / (8 * (jnp.pi**2))
    covterm = prefactor * (P_obs_II / P_noisy) ** 2
    inside = (zi >= z_min) & (zi <= z_max)
    return jnp.where(inside, covterm, jnp.zeros_like(covterm))

def veff_Ig(pobs_Ig, pnoisy_gg, pnoisy_II, pnoisy_Ig, zi, z_min, z_max):
    """
    calculate the effective volume entering the covariance of the cross correlation of galaxy clustering and intensity mapping
    """
    prefactor = 1 / (4 * (jnp.pi**2))
    term = pobs_Ig**2 / (pnoisy_gg * pnoisy_II + pnoisy_Ig * pnoisy_Ig)
    covterm = prefactor * term
    inside = (zi >= z_min) & (zi <= z_max)
    return jnp.where(inside, covterm, jnp.zeros_like(covterm))
                            
@jax.jit
def cov(P_obs, dz, dnz, fsky, zi, zj, di, dj, k):
    """
    Function to calculate the covariance the galaxy clustering probe
    """
    V_bin = volume_bin(zi, zj, di, dj)
    V_survey = volume_survey(V_bin, fsky)
    n = n_density(dz, dnz, V_bin)
    v_eff = veff(P_obs, n)
    veffS = v_eff * V_survey
    prefactor = 2 * (2 * jnp.pi) ** 3
    cov = (prefactor / veffS) * jnp.power(P_obs, 2) * jnp.power(k, -3)
    return cov



class SpectroCov:
    def __init__(
            self, fiducialpars, fiducial_specobs=None, bias_samples=["g", "g"], configuration=None
        ):
            """
            Initializes an object with specified fiducial parameters and computes
            various power spectra
            (IM, XC, and gg) using those parameters depending on which observables
            are present.
    
            Parameters
            ----------
            fiducialpars : dict
                           A dictionary containing the cosmological parameters of the fiducial/reference cosmology
    
            fiducial_specobs : cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalSpectro, cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalIM, optional
                               An optional fiducial spectroscopic observation.
    
            bias_samples : list
                           A list of two strings specifying if galaxy clustering, intensity mapping or cross correlation power spectrum should be computed. Use "g" for galaxy and "I" for intensity mapping. (default ['g', 'g'])
    
            Attributes
            ----------
            pk_obs                    : cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalSpectro, cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalIM
                                        Fiducial instance of the observable of the spectroscopic probe. Either Galaxy Clustering, Intensity  mapping or cross correlation.
            pk_obs_II                 : cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalSpectro, cosmicjellyfish.LSSsurvey.spectro_obs.ComputeGalIM
                                        Fiducial instance of the intensity mapping autocorrelation observable of the spectroscopic probe if cross correlation is asked for.
            area_survey_spectro       : float
                                        Size of the survey sky coverage in square arc minutes
            fsky_spectro              : float
                                        Survey coverage fraction of the total sky
            fsky_volume               : float
                                        Sky fraction entering ``volume_survey``: ``fsky_spectro``
                                        for galaxy clustering, ``fsky_IM`` for intensity mapping
                                        and, for a cross-spectrum, the explicit ``fsky_cross``
                                        specification key when present. Otherwise the smaller of
                                        the two footprints is used, which assumes that the smaller
                                        footprint is fully contained in the larger one.
            fsky_cross_assumed_nested : bool
                                        True when a cross-spectrum volume used the
                                        nested-footprint default instead of an explicit
                                        ``fsky_cross``.
            dnz                       : float, list
                                        Galaxies per square arc minute per redshift bin
            z_bins                    : list
                                        Redshift bin edges
            z_bin_mids                : list
                                        Redshift bin centers
            dz_bins                   : list
                                        Redshift sizes
            global_z_bin_mids         : list
                                        Redshift bin centers
            global_z_bins             : list
                                        Redshift bin edges
            """
            # initializing the class only with fiducial parameters
            if configuration is None:
                self.config = cfg
            else:
                self.config = configuration
            self.feed_lvl = self.config.settings["feedback"]
            try:
                self.fsky_spectro = self.config.specs["fsky_spectro"]
                self.area_survey = self.fsky_spectro * upm.areasky()
            except KeyError:
                self.area_survey = self.config.specs["area_survey_spectro"]
                self.fsky_spectro = self.area_survey / upm.areasky()
            if fiducial_specobs is None:
                self.pk_obs = spec_obs.ComputeGalSpectro(
                    fiducialpars,
                    fiducial_cosmopars=fiducialpars,
                    bias_samples=bias_samples,
                    configuration=self.config,
                )
                # if no other parameters are provided, the method will use the fiducials from config
            else:
                self.pk_obs = fiducial_specobs

            if "GCsp" in self.pk_obs.observables:
                self.z_bins = jnp.array(self.pk_obs.nuisance.gcsp_zbins())
                self.z_bin_mids = jnp.array(self.pk_obs.nuisance.gcsp_zbins_mids())
                self.dz = jnp.diff(self.z_bins)
                self.dnz = jnp.array(self.pk_obs.nuisance.gcsp_dndz())
                self.z_lo = self.z_bins[:-1]
                self.z_hi = self.z_bins[1:]
                self.d_lo = jnp.array([self.pk_obs.fiducialcosmo.angdist(z) for z in self.z_lo])
                self.d_hi = jnp.array([self.pk_obs.fiducialcosmo.angdist(z) for z in self.z_hi])
                self.inter_z_bin_mids = jnp.array(self.z_bin_mids)
                self.inter_z_bins = jnp.array(self.z_bins)
                if "IM" not in self.pk_obs.observables:
                    self.global_z_bin_mids = self.z_bin_mids
                    self.global_z_bins = self.z_bins
            if "IM" in self.pk_obs.observables:
                self.IM_z_bins = jnp.array(self.pk_obs.nuisance.IM_zbins)
                self.IM_z_bin_mids = jnp.array(self.pk_obs.nuisance.IM_zbins_mids)
                self.Tsys_interp = self.pk_obs.nuisance.IM_THI_noise()
                self.Tsys = jnp.array([Tsys_func(self.Tsys_interp(z)) for z in self.IM_z_bin_mids])
                self.comoving = jnp.array([self.pk_obs.fiducialcosmo.comoving(z) for z in self.IM_z_bin_mids])
                self.Hubble = jnp.array([self.pk_obs.fiducialcosmo.Hubble(z) for z in self.IM_z_bin_mids])
                self.f_21 = jnp.array(self.pk_obs.f_21)
                self.t_tot = jnp.array(self.pk_obs.t_tot)
                self.alpha = jnp.array(self.pk_obs.alpha_SD())
                self.inter_z_bin_mids =  jnp.array(self.IM_z_bin_mids)
                self.inter_z_bins =  jnp.array(self.IM_z_bins)
                if "GCsp" not in self.pk_obs.observables:
                    self.global_z_bin_mids = self.IM_z_bin_mids
                    self.global_z_bins = self.IM_z_bins
            if "GCsp" in self.pk_obs.observables and "IM" in self.pk_obs.observables:
                self.global_z_bin_mids = jnp.union1d(self.z_bin_mids, self.IM_z_bin_mids)
                self.global_z_bins = jnp.union1d(self.z_bins, self.IM_z_bins)
                ## overlapping z bins
                self.inter_z_bin_mids = jnp.intersect1d(self.z_bin_mids, self.IM_z_bin_mids)
                self.inter_z_bins = jnp.intersect1d(self.z_bins, self.IM_z_bins)
            if hasattr(self, "inter_z_bin_mids"):
                self._set_shared_bins()
            # The comoving volume is set by the probe that bounds it. For an
            # intensity-mapping-only forecast that is the IM footprint, not the spectroscopic
            # one that may also be loaded by the survey block; for a cross-spectrum it is the
            # sky observed by both probes. The cross-spectrum sky fraction can be given
            # explicitly with ``fsky_cross``; without it we use min(fsky_spectro, fsky_IM),
            # which is only exact when the smaller footprint is contained in the larger one.
            fsky_im = float(self.config.specs.get("fsky_IM", 0.0) or 0.0)
            self.fsky_cross_assumed_nested = False
            if "IM" in self.pk_obs.observables and "GCsp" in self.pk_obs.observables:
                nested = min(self.fsky_spectro, fsky_im) if fsky_im > 0 else self.fsky_spectro
                fsky_cross = self.config.specs.get("fsky_cross")
                if fsky_cross is None:
                    self.fsky_volume = nested
                    self.fsky_cross_assumed_nested = True
                else:
                    fsky_cross = float(fsky_cross)
                    if not 0.0 < fsky_cross <= nested * (1.0 + 1.0e-12):
                        raise ValueError(
                            "fsky_cross must be positive and no larger than the nested "
                            f"footprint min(fsky_spectro, fsky_IM) = {nested}, got {fsky_cross}"
                        )
                    self.fsky_volume = fsky_cross
            elif "IM" in self.pk_obs.observables:
                self.fsky_volume = fsky_im if fsky_im > 0 else self.fsky_spectro
            else:
                self.fsky_volume = self.fsky_spectro    
    def _set_shared_bins(self):
        """Resolve every bin of ``inter_z_bin_mids`` to its own edges and galaxy-array index.

        ``inter_z_bin_mids`` holds the bins that both probes share. When the galaxy and the
        intensity-mapping grids differ in extent, the position of a shared bin in that array is
        not its position in the union of the edges (``global_z_bins``) or in the galaxy arrays
        (``dnz``, ``dz_bins``). Looking each shared bin up by its midpoint gives the volume and
        the galaxy density of the right redshift interval. For identical grids the lookup is
        the identity, so the results do not change.
    
        Sets ``inter_bin_edges`` (the ``(lo, hi)`` edges of each shared bin) and
        ``inter_gal_index`` (its index in the galaxy arrays, ``None`` without ``GCsp``).
    
        Raises
        ------
        ValueError
            If the galaxy and intensity-mapping bins that share a midpoint do not share their
            edges. Combining different intervals would need a rebinning that is not implemented.
        """
        has_gc = "GCsp" in self.pk_obs.observables
        has_im = "IM" in self.pk_obs.observables
        if has_gc:
            edges, mids = jnp.asarray(self.z_bins), jnp.asarray(self.z_bin_mids)
        else:
            edges, mids = jnp.asarray(self.IM_z_bins), jnp.asarray(self.IM_z_bin_mids)
        self.inter_bin_edges = []
        self.inter_gal_index = []
        for zmid in self.inter_z_bin_mids:
            index = int(jnp.argmin(jnp.abs(mids - zmid)))
            lo, hi = float(edges[index]), float(edges[index + 1])
            if has_gc and has_im:
                im_mids = jnp.asarray(self.IM_z_bin_mids)
                im_index = int(jnp.argmin(jnp.abs(im_mids - zmid)))
                im_lo, im_hi = self.IM_z_bins[im_index], self.IM_z_bins[im_index + 1]
                if not (jnp.isclose(lo, im_lo) and jnp.isclose(hi, im_hi)):
                    raise ValueError(
                        f"galaxy bin [{lo:g}, {hi:g}] and intensity-mapping bin "
                        f"[{im_lo:g}, {im_hi:g}] share the midpoint {zmid:g} but not their "
                        "edges; the cross and joint analyses need identical bins where the "
                        "two surveys overlap"
                    )
            self.inter_bin_edges.append((lo, hi))
            self.inter_gal_index.append(index if has_gc else None)
    
    

    def compute_cov(self, p_obs, k):
        """
        Computes the covariance for the given observed power spectrum.
        
        Parameters
        ----------
        p_obs : jax.numpy.ndarray
            The observed power spectrum 
        k : jax.numpy.ndarray
            The wavenumber
            
        Returns
        -------
        jax.numpy.ndarray
            The resulting covariance
        """
        covariance = cov(P_obs=p_obs,dz=self.dz,dnz=self.dnz,fsky=self.fsky_volume,zi=self.z_lo,zj=self.z_hi,di=self.d_lo,dj=self.d_hi,k=k)
        return covariance