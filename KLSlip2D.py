"""

N O R T H   S U L A W E S I   T S U N A M I  
configuration : KL slip 2D
===========================================

"""


import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
from numpy import random
from clawpack.geoclaw import topotools, dtopotools
from clawpack.visclaw import colormaps


def savefigp(fname='fig.png'):
    """Save figure as png in the output directory."""
    # Create output directory
    subdir='figs_sulawesi_2d'
    os.makedirs(subdir, exist_ok=True)
    fname = os.path.join(subdir, fname)
    plt.savefig(fname, dpi=250, bbox_inches='tight')
    print(f"Created {fname}")

def setup_topo(topo_fname, topo_type=2, make_plot=None):
    """read and display topography"""
    topo_dir = os.path.join(os.getcwd(),'topo')
    topo_fname = os.path.join(topo_dir, topo_fname)
    topo = topotools.Topography(topo_fname, topo_type=2)
    print(f"reading topography: {topo_fname}, topo type = {topo_type}")
    topo.read(topo_fname, topo_type=topo_type)

    if make_plot:
        plt.figure(figsize=(10,10))
        plt.contourf(topo.X,topo.Y,topo.Z,[0,20000],colors=[[.3,1,.3]])
        savefigp("topography.png")

    return topo

def setup_fault(filename):
    """Read fault parameters from sulawesi.csv and return relevant values."""
    column_map = {"longitude": 1, "latitude": 2, "depth": 3, "strike": 4,
                  "length": 5, "width": 6, "dip": 7}
    defaults = {'rake': 90, 'slip': 1.0}
    coordinate_specification = 'top center'
    input_units = {'slip': 'm', 'depth': 'km', 'length': 'km', 'width': 'km'}
    rupture_type = 'static'
    skiprows = 1
    delimiter = ','
    fault = dtopotools.Fault()
    fault.read(filename, column_map, coordinate_specification,
               rupture_type, skiprows, delimiter, input_units, defaults)
    print (f"There are {len(fault.subfaults)} subfaults")
    # adjust to W coordinates (check sulawesi_fgout_2_sept_2025)
    for s in fault.subfaults:
        s.longitude = s.longitude - 360.  
    
    # return fault in meter by dtopotools
    return fault

def subdivide_fault(fault, total_length, total_width):
    """Subdivide the fault into smaller subfaults for 2D analysis."""
    phi_plate = 60.         # angle oceanic plate moves clockwise from north, to set rake
    new_subfaults = []      # initialize subfault matrix
    for subfault in fault.subfaults:
        subfault.rake = subfault.strike - phi_plate - 180.
        nstrike = int(subfault.length / total_length)
        ndip = int(subfault.width / total_width)
        f = dtopotools.SubdividedPlaneFault(subfault, nstrike, ndip)
        new_subfaults += f.subfaults
    
    # reset fault.subfaults to the new list of all subfaults after subdividing:
    new_fault = dtopotools.Fault(subfaults=new_subfaults)
    n = len(new_fault.subfaults)
    print (f"Subdivided fault has {n} subfaults")

    return new_fault

def plot_subfault(fault, new_fault, shore, filename='sub_fault.png'):
    """plot fault and new fault"""
    fig, axs = plt.subplots(1, 3, figsize=(10, 6))
    # plot original fault
    fault.plot_subfaults(axs[0])
    axs[0].axis([-128, -123, 40, 50])
    axs[0].set_title('original Fault')      
    # plot new fault
    new_fault.plot_subfaults(axs[1])
    axs[1].axis([-128, -123, 40, 50])
    axs[1].set_title('divided Fault')
    # plot new_fault on shorelines)
    axs[2].plot(shore[:,0]-360., shore[:,1], 'g', linewidth=2)
    new_fault.plot_subfaults(axs[2])
    axs[2].axis([-128, -123, 40, 50])
    axs[2].set_title('Fault over shorelines')

    savefigp(filename)

def compute_subfault_distances(fault):
    """Estimate distances between subfaults in strike and dip directions."""
    rad = np.pi / 180.
    rr = 6.378e6  # Earth radius (m)
    lat2meter = rr * rad # latitude to meters
    MIN_SIN = 1e-3 # to avoid Ddip > Depth
    
    print(f"computing subfault distances ...\n")    
    nsubfaults = len(fault.subfaults)
    D = np.zeros((nsubfaults, nsubfaults))
    Dstrike = np.zeros((nsubfaults, nsubfaults))
    Ddip = np.zeros((nsubfaults, nsubfaults))    
    for i, si in enumerate(fault.subfaults):
        xi, yi, zi = si.longitude, si.latitude, si.depth
        for j, sj in enumerate(fault.subfaults):
            xj, yj, zj = sj.longitude, sj.latitude, sj.depth
            dx = abs(xi-xj) * np.cos(0.5*(yi+yj)*np.pi/180.) * lat2meter
            dy = abs(yi-yj) * lat2meter
            dz = abs(zi-zj)
            # Euclidean distance:
            D[i, j] = np.sqrt(dx**2 + dy**2 + dz**2) 
            # estimate distance down-dip based on depths:
            dip = 0.5 * (si.dip + sj.dip)
            sin_dip = np.maximum(np.sin(dip * np.pi / 180.), MIN_SIN)
            ddip1 = dz / sin_dip
            Ddip[i, j] = ddip1
            Ddip[i, j] = min(ddip1, D[i, j]) # 29/08/2025
            dstrike2 = max(D[i, j]**2 - Ddip[i, j]**2, 0.0)
            Dstrike[i, j] = np.sqrt(dstrike2)
    
    return D, Dstrike, Ddip

def compute_subfault_distances_A(fault):
    """
    Compute pairwise distances between subfault centers.
    """

    n = len(fault.subfaults)

    # Extract positions and strike
    x = np.array([sf.longitude for sf in fault.subfaults])  # degrees
    y = np.array([sf.latitude  for sf in fault.subfaults])  # degrees
    z = np.array([sf.depth     for sf in fault.subfaults])  # meters
    strikes = np.array([sf.strike for sf in fault.subfaults])  # degrees

    # Rough degree → meters conversion (valid near 42°N)
    deg2m_lat = 111e3
    deg2m_lon = deg2m_lat * np.cos(np.deg2rad(42.0))

    # Pairwise differences
    Dx = (x[:, None] - x[None, :]) * deg2m_lon
    Dy = (y[:, None] - y[None, :]) * deg2m_lat
    Dz = z[:, None] - z[None, :]   # already meters

    # 3D Euclidean distance
    D = np.sqrt(Dx**2 + Dy**2 + Dz**2)

    # Local strike unit vectors (east, north)
    th = np.deg2rad(strikes)
    ex = np.sin(th)  # east component
    ey = np.cos(th)  # north component

    # Average strike direction per pair
    EX = (ex[:, None] + ex[None, :]) / 2.0
    EY = (ey[:, None] + ey[None, :]) / 2.0
    norm = np.sqrt(EX**2 + EY**2) + 1e-12
    EX /= norm
    EY /= norm

    # Projections
    Dstrike = np.abs(Dx * EX + Dy * EY)
    Ddip    = np.abs(Dx * (-EY) + Dy * EX)

    # Clamp so projections are not larger than full 3D distance
    Dstrike = np.minimum(Dstrike, D)
    Ddip    = np.minimum(Ddip, D)

    return D, Dstrike, Ddip


def get_taper_function(taper_name, x, depth0=10e3, max_depth = 32500., dip=13., W=100e3, make_plot=None):
    """Return the specified taper function using a dictionary."""
    def none(x):
        tau = np.ones(x.shape)
        return tau
    
    def cospower(x):
        power = 10
        tau =  1. - (1. - 0.5 * (1. + np.cos(2 * np.pi * (x + 0.5 * W) / W)))**power
        return tau
    
    def cospower_downdip(x):
        power = 10
        tau =  np.where(x < W / 2, 1., 1. - (1. - 0.5 * (1. + np.cos(2 * np.pi * (x + 0.5 * W) / W)))**power)
        return tau

    def WangHe(x):
        broadness = 0.25
        qskew = 0.65

        def delta(xp):
            d1 = (12. / qskew**3) * xp**2 * (qskew / 2. - xp / 3.)
            dq = 2.
            d2 = dq + (12. / (1. - qskew)**3) * (
                (xp**3 / 3. - xp**2 * (1 + qskew) / 2. + qskew * xp) -
                (qskew**3 / 3. - qskew**2 * (1 + qskew) / 2. + qskew**2))
            return np.where(xp <= qskew, d1, d2)
        
        def tau_x(x):
            xp = (x - x[0]) / (x[-1] - x[0])
            return delta(xp) * (1. + np.sin(broadness * np.pi * delta(xp)))
        
        tau = tau_x(x)
        return tau
    
    def exp_depth(x):
        tau_depth = lambda d: 1. - np.exp((d - max_depth) * 20 / max_depth)
        tau = tau_depth(depth0 + x * np.sin(dip * np.pi / 180.))
        return tau
    
    taper_functions = {
        'none': none,
        'cospower': cospower,
        'cospower_downdip': cospower_downdip,
        'WangHe': WangHe,
        'exp_depth': exp_depth
    }
    
    if taper_name not in taper_functions:
        raise ValueError(f"Unknown taper: {taper_name}. Choose from {list(taper_functions.keys())}")
    print(f"Selected taper function: {taper_name}")

       # Buat plot jika make_plot=True atau (make_plot=None dan taper='exp_depth')
    if make_plot or (make_plot is None and taper_name == 'exp_depth'):
        plt.figure(figsize=(5, 3))
        plt.plot(x/1000., tau(x), label=f'Taper: {taper_name}')
        plt.xlabel('km down-dip')
        plt.ylabel('Taper value')
        plt.title('Taper Function')
        plt.ylim(-0.1, 1.1)
        plt.legend()
        plt.grid(True)
        savefigp('taper.png')

    return taper_functions[taper_name]


def compute_deformation(new_fault, x_dtopo, y_dtopo):
    """Compute sea floor deformation for each subfault."""
    n_subfaults = len(new_fault.subfaults)
    dZ = np.zeros((len(y_dtopo), len(x_dtopo), n_subfaults))
    print(f'Computing deformation for {n_subfaults} subfault')
    for j in range(n_subfaults):
        sfault = dtopotools.Fault(subfaults=[new_fault.subfaults[j]])
        sfault.subfaults[0].slip = 1.
        dtopo = sfault.create_dtopography(x_dtopo, y_dtopo, times=[1.], verbose=False)
        sys.stdout.write(f'{j}...')
        sys.stdout.flush()
        dZ[:, :, j] = dtopo.dZ[0, :, :]

    return dZ, dtopo

def compute_correlation_matrix(Dstrike, Ddip, Lstrike, Ldip):
    """Compute 2D correlation matrix."""
    r = np.sqrt((Dstrike / Lstrike)**2 + (Ddip / Ldip)**2)
    C = np.exp(-r)
    
    return C

def compute_mean_slip(fault, Mw_desired=9.0):
    """Compute mean slip from desired Mw """
    lengths = np.array([s.length for s in fault.subfaults])
    widths = np.array([s.width for s in fault.subfaults])
    areas = lengths * widths
    total_area = sum(areas)

    Mo_desired = 10.**(1.5 * Mw_desired + 9.05)
    mean_slip = Mo_desired / (fault.subfaults[0].mu * total_area)
    print(f"Mean slip {mean_slip} meters for Mw {Mw_desired}")

    return mean_slip 

def compute_eigenmodes(C, mean_slip):
    """Compute eigenvalues and eigenvectors of the covariance matrix."""
    alpha = 0.5
    sigma_slip = alpha * mean_slip*np.ones_like(C)
    # Lognormal:
    Cov_g = np.log((sigma_slip/mean_slip) * (C*(sigma_slip/mean_slip)).T + 1.)
    mean_slip_g = np.log(mean_slip) - np.diag(Cov_g)/2.
    # This should be the same:
    Cov_g_1 = Cov_g
    Cov_g = np.log(alpha**2 * C + 1.)
    # mean_slip_g = np.log(mean_slip) - np.diag(Cov_g) / 2.
    absolute_difference = np.linalg.norm(Cov_g_1 - Cov_g, ord='fro')
    print("compute eigen modes:")
    print(f"Absolute difference (Frobenius norm): {absolute_difference}")
    
    print (f"Finding eigenmodes from matrix C ({C.shape})")
    lam, V = np.linalg.eig(Cov_g)
    # takes real parts only
    lam = np.real(lam)
    V = np.real(V)
    # sort eigen values and vectors
    i = list(np.argsort(lam))
    i.reverse()
    lam = lam[i]
    V = V[:, i]
    
    return lam, V, mean_slip_g

def plot_eigenvalues(lam, kplot=20, filename='eigenvalues.png'):
    """Plot the first kplot eigenvalues."""
    plt.figure(figsize=(5, 4))
    plt.loglog(range(1, kplot+1), lam[:kplot], 'o', label=r'$\lambda$')
    k = np.linspace(1, kplot, kplot)
    numer = int(round(lam[0]))
    plt.plot(k, numer / k**2, 'r', label='$%i/k^2$' % numer)
    plt.legend(fontsize=24)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.title(f"First {kplot} eigenvalues of Covariance matrix", fontsize=12)
    savefigp(filename)

def plot_eigenmodes(fault, new_fault, topo, V, modes, slip_factor=15., filename='CSZmodes.png'):
    """Plot the first nmodes eigenmodes."""

    plt.figure(figsize=(14,6))
    cmap_slip = colormaps.make_colormap({0:'g',0.5:'w',1.:'m'})

    ni, nj = modes
    ax = plt.axes((.1,.3,.2,.4))
    plt.contourf(topo.X,topo.Y,topo.Z,[0,20000],colors=[[.3,1,.3]])
    plt.contour(topo.X,topo.Y,topo.Z,[0],colors='g')
    fault.plot_subfaults(ax)
    plt.axis((-126,-123,40,44))

    cmap_slip = colormaps.make_colormap({0: 'g', 0.5: 'w', 1.: 'm'})
    
    for ii in range(ni):
        for jj in range(nj):
            pij = ii*nj + jj
            if jj==0:
                ax = plt.axes((.35 + jj*0.14, .5, .12, .38))
                shrink = 0
            else:
                ax = plt.axes((.35 + jj*0.14, .1, .12, .38))
                shrink = 0.
            V_amp = np.sqrt(sum(V[:,pij]**2))    # abs(V[:,pij]).max()
            #weight = sqrt(eigenvals[pij]) * V_amp / mean_amp
            for j,s in enumerate(new_fault.subfaults):
                s.slip = -V[j,pij] * slip_factor

            new_fault.plot_subfaults(ax,slip_color=True,cmin_slip=-1,cmax_slip=1,
                    plot_box=0., cmap_slip=cmap_slip, colorbar_shrink=shrink)
            plt.title(f"Mode {pij}", fontsize=18)
            plt.axis('off')

    savefigp(filename)

def KL_expansion(z, lam, V, new_fault, tau, 
                 Mo_desired=10.**(1.5 * 7.8 + 9.05)):
    """Perform 2D K-L expansion to compute slip."""
    nsubfaults = len(new_fault.subfaults)
    KL_slip = np.zeros(nsubfaults)
    # add in the terms in the K-L expansion:  (dropping V[:,0]) 
    for k in range(1, len(z)):
        KL_slip += z[k] * np.sqrt(lam[k]) * V[:, k]
    # Lognormal:
    KL_slip = np.exp(KL_slip)
    # Set the fault slip for the resulting realization:
    for j, s in enumerate(new_fault.subfaults):
        s.slip = KL_slip[j] * tau(s.depth)
    # Rescale to have desired magnitude:
    Mo = new_fault.Mo()
    KL_slip *= Mo_desired / Mo
    for j, s in enumerate(new_fault.subfaults):
        s.slip = KL_slip[j] * tau(s.depth)
    
    return KL_slip

def compute_PotentialEnergy(dZr, y_dtopo):
    """Compute Potential Energy"""
    dy = 1./60. * 111.e3  # m
    # Use y_dtopo grid for correct shape
    dx = dy * np.cos(y_dtopo[:, None] * np.pi / 180.)  # shape (361, 1), broadcasts to (361, 181)
    grav = 9.81  # m/s^2
    rho_water = 1000  # kg/m^3
    # Mask land using topo.Z interpolated to dZr grid, or just mask nothing if dZr is only ocean
    # If you want to mask land, you need topo.Z interpolated to dZr grid. Otherwise, skip masking:
    # eta = ma.masked_where(interpolated_topoZ > 0, dZr)
    eta = dZr  # if dZr is already only ocean
    Energy = np.sum(eta**2 * dx * dy) * grav * rho_water * 1e-15  # PetaJoules

    return Energy

def plot_realizations(new_fault, dZ, y_dtopo, lam, V, tau, nterms, Mo_desired):
    """Plot sample realizations for different numbers of K-L terms."""
    random.seed(13579)
    nterms2 = 7
    plt.figure(figsize=(10,12))
    for i in range(1,6):
        z = np.random.randn(nterms)
        KL_slip = KL_expansion(z, lam, V, new_fault, tau, Mo_desired)
        ax = plt.subplot(4,5,i)
        new_fault.plot_subfaults(ax, slip_color=True, cmax_slip=20., plot_box=False, colorbar_shrink=0)
        plt.axis('off')
        plt.title('Realization %i\n %i terms' % (i,nterms), fontsize=14)
        #dtopo = new_fault.create_dtopography(x_dtopo,y_dtopo,times=[1.], verbose=False)
        dZr = np.dot(dZ,KL_slip)  # linear combination of dZ from unit sources
        ax = plt.subplot(4,5,5+i)
        dtopotools.plot_dZ_colors(dtopo.X,dtopo.Y,dZr, axes=ax, cmax_dZ = 8., \
                                dZ_interval = 1., add_colorbar=False)
        plt.ylim(39.5,44.5)
        plt.plot([xcc],[ycc],'wo')
        plt.plot([xcc],[ycc],'kx')
        Energy = compute_PotentialEnergy(dZr, y_dtopo)
        plt.title('E=%4.2f,\n dB=%5.2f' % (Energy,dZ_CrescentCity(dZr)), fontsize=14)
        plt.axis('off')
        
        z = z[:nterms2]
        KL_slip =  KL_expansion(z, lam, V, new_fault, tau, Mo_desired)
        ax = plt.subplot(4,5,10+i)
        new_fault.plot_subfaults(ax, slip_color=True, cmax_slip=20., plot_box=False, colorbar_shrink=0)
        plt.axis('off')
        plt.title('%i terms' % nterms2, fontsize=14)
        #dtopo = new_fault.create_dtopography(x_dtopo,y_dtopo,times=[1.], verbose=False)
        dZr = np.dot(dZ,KL_slip)  # linear combination of dZ from unit sources
        ax = plt.subplot(4,5,15+i)
        dtopotools.plot_dZ_colors(dtopo.X,dtopo.Y,dZr, axes=ax, cmax_dZ = 8., dZ_interval = 1., add_colorbar=False)
        plt.ylim(39.5,44.5)
        plt.plot([xcc],[ycc],'wo')
        plt.plot([xcc],[ycc],'kx')
        Energy = compute_PotentialEnergy(dZr, y_dtopo)
        plt.title('E=%4.2f,\n dB=%5.2f' % (Energy,dZ_CrescentCity(dZr)), fontsize=14)
        plt.axis('off')
        
    savefigp('CSZrealizations.png')

def test_realizations(ntrials, nterms, dZ, y_dtopo, new_fault, lam, V, tau, Mo_desired):
    """Generate realizations and compute quantities."""
    Energy = np.zeros(ntrials)
    Amplitude = np.zeros(ntrials)
    z_shore = np.zeros(ntrials)
    EtaMax = np.zeros(ntrials)
    zvals = np.zeros((ntrials, nterms+1))
    print(f"\nTest realizations: {ntrials} trials for {nterms} terms")
    for j in range(ntrials):
        z = random.randn(nterms+1)
        zvals[j, :] = z
        KL_slip = KL_expansion(z, lam, V, new_fault, tau, Mo_desired)
        dZr = np.dot(dZ, KL_slip)  # linear combination of dZ from unit sources
        Energy[j] = compute_PotentialEnergy(dZr, y_dtopo)
        # z_offshore = where(topo.Z < 0, dZr, 0.)
        z_offshore = dZr.copy()
        Amplitude[j] = z_offshore.max() - z_offshore.min()
        z_shore[j] = dZ_CrescentCity(dZr)
        EtaMax[j] = z_offshore.max()
        if (j+1)%100==0:
            sys.stdout.write(f'{j+1}...')
            sys.stdout.flush()
    # save into pandas data frame
    realizations = pd.DataFrame({
        'Energy': Energy,
        'uplift': z_shore,
        'EtaMax': EtaMax,
        'depth proxy': EtaMax - z_shore, })

    return realizations

def plot_hazard_curves(realizations_dict, zetai):
    """Plot hazard curves for depth proxy."""
    plt.figure(figsize=(10, 6))
    for nterms, realizations in realizations_dict.items():
        counts = np.zeros(len(zetai))
        for j in range(len(zetai)):
            counts[j] = np.sum(realizations['depth proxy'] > zetai[j])
        prob = counts / len(realizations)
        plt.semilogy(zetai, prob, label=f'{nterms} terms')
    
    plt.legend(loc='lower left', fontsize=16)
    plt.title('Hazard curve for depth proxy', fontsize=18)
    plt.xlabel('Exceedance value (meters)', fontsize=16)
    plt.ylabel('probability', fontsize=16)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    savefigp('hazcurves1.png')
    print('Printing: hazcurves1.png')

def plot_kde(realizations_dict, dzs, nterms_list=[60, 7]):
    """Plot kernel density estimates for subsidence/uplift."""
    plt.figure(figsize=(5, 3))
    for nterms in nterms_list:
        kde = stats.gaussian_kde(realizations_dict[nterms]['uplift'])
        rho = kde.pdf(dzs)
        plt.plot(dzs, rho, label=f'{nterms} terms')
    
    plt.xlim(-4, 4)
    plt.ylim(0, 1.0)
    plt.legend(fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title("Kernel density estimates for dZ at shore", fontsize=14)
    plt.xlabel('Meters', fontsize=14)
    savefigp('DBshore-samples.png')

def joint_plot(x,y,rho,xlimits=None,ylimits=None,xname=None,yname=None,fig=None):

    """
    Plot joint probability density rho along with marginal of each variable.
    x,y,rho should be 2d arrays of the same shape
    """

    # marginals:
    rho_x = rho.sum(0)
    rho_y = rho.sum(1)

    if fig is None:
        fig = plt.figure(figsize=(8,8))

    plt.axes([.1,.1,.55,.55])
    
    clines = rho.max()*np.linspace(.1,.9,9)
    plt.contour(x,y,rho,clines,colors='k')
    if xlimits is not None:
        plt.xlim(xlimits)
    if ylimits is not None:
        plt.ylim(ylimits)

    if xname is not None:
        plt.xlabel(xname,fontsize=14)
    if yname is not None:
        plt.ylabel(yname,fontsize=14)

    plt.axes([.1,.7,.55,.13])
    plt.plot(x[0,:],rho_x,'k')
    if xlimits is not None:
        plt.xlim(xlimits)
    plt.ylim(0,1.1*rho_x.max())
    plt.yticks([])

    plt.axes([.7,.1,.13,.55])
    plt.xticks([]); 
    plt.plot(rho_y,y[:,0],'k')
    plt.xlim(0,1.1*rho_y.max())
    if ylimits is not None:
        plt.ylim(ylimits)

    return fig

def plot_joint_kde(realizations_dict, Q1, Q2, x0, x1, y0, y1, Nx=200, Ny=201):
    """Plot joint density of two quantities using KDEplots.joint_plot."""
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    X, Y = np.meshgrid(x, y)
    xy = np.vstack((X.flatten(), Y.flatten()))
    
    for nterms, realizations in realizations_dict.items():
        rvals = np.vstack((realizations[Q1].T, realizations[Q2].T))
        kde = stats.gaussian_kde(rvals)
        p = kde.pdf(xy) * (x1 - x0) * (y1 - y0) / (Nx * Ny)
        rho = np.reshape(p, (Ny, Nx))
        xname = f'{Q1} (m)'
        yname = f'{Q2} (PetaJoules)' if Q2=='Energy' else f'{Q2} (m)'
        joint_plot(X, Y, rho, xname=xname, yname=yname)
        savefigp(f'joint_{Q1}_{Q2}_{nterms}.png')

def dZ_CrescentCity(dZr):
    """Interpolate dz around Crescent City"""
    dzy1 = (1.-a1cc)*dZr[j1cc,i1cc] + a1cc*dZr[j1cc,i1cc+1]
    dzy2 = (1.-a1cc)*dZr[j1cc+1,i1cc] + a1cc*dZr[j1cc+1,i1cc+1]
    dzcc = (1.-a2cc)*dzy2 + a2cc*dzy1
    return dzcc

# ---------------------------------------------------------------------------- 
#
#                      M  A  I  N        P  R  O  G  R  A  M 
#
# ---------------------------------------------------------------------------- 

if __name__ == "__main__":

    try:
        CLAW = os.environ['CLAW']
    except:
        raise Exception("*** Must first set CLAW enviornment variable")

    # scratch directory for storing topo and dtopo files:
    scratch_dir = os.path.join(CLAW, 'geoclaw', 'scratch')

    # =======================================================================
    # 1. Setup topography and fault
    # =======================================================================
    topo_fname = 'etopo1min130E210E0N60N.asc' # ganti
    topo = setup_topo(topo_fname, topo_type=2, make_plot=True)

    # shorelines
    shore_filename = 'pacific_shorelines_east_4min.npy' # ganti
    shore_filename = os.path.join(scratch_dir, shore_filename)
    shore = np.load(shore_filename)
      
    # setup fault # ganti dengan sullawesi.csv (sulawesi_fgout_2_sept_2025)
    fault_filename='CSZe01.csv'
    fault = setup_fault(fault_filename)

    # ----- Compute and plot eigenmodes of covarian matrix ---------
    
    # CASE #1 : FULL LENGTH FAULT strike: 400.000 m dip: 40.000 m; Mw = 9.0
    print("\nCASE #1: FULL LENGTH FAULT")
    print("-----------------------------------------\n")

    # Subdivide the fault into smaller subfaults for 2D analysis.
    total_length, total_width  = 12000, 10000
    new_fault = subdivide_fault(fault, total_length, total_width)
    plot_subfault(fault, new_fault, shore, filename='sub_fault-1.png')

    Lstrike, Ldip = 400e3, 40e3
    # compute subfault distances
    D, Dstrike, Ddip = compute_subfault_distances_A(new_fault)
 
    # correlation matrix: Gaussian with correlation lengths Lstrike and Ldip:
    C = compute_correlation_matrix(Dstrike, Ddip, Lstrike, Ldip)
    # compute mean slip from desired Mw
    mean_slip = compute_mean_slip(fault, Mw_desired=9.0)
    # Find eigenvalues, and eigenvector matrix. Columns V[:,k] are eigenvectors.
    lam, V, mean_slip_g = compute_eigenmodes(C, mean_slip)
    plot_eigenvalues(lam, kplot=20,  filename='eigenvalues-1.png')

    plot_eigenmodes(fault, new_fault, 
                    topo, V, modes=[1,4], slip_factor= 15., 
                    filename='CSZmodes-1.png')

    # CASE #2 : SELECT ONLY SOUTHERN SUB FAULTS strike: 400.000 m dip: 40.000 m; Mw = 9.0
    print("\nCASE #2: SELECT ONLY SOUTHERN SUB FAULTS")
    print("-----------------------------------------\n")

    # we consider only 8 subfault
    number_subfaults = 8
    fault_southern = dtopotools.Fault(subfaults=list(fault.subfaults))
    fault_southern.subfaults = fault_southern.subfaults[:number_subfaults]
    total_length, total_width  = 8000, 8000
    new_fault_southern = subdivide_fault(fault_southern, total_length, total_width)
    plot_subfault(fault_southern, new_fault_southern, shore, filename='sub_fault-2.png')

    Lstrike, Ldip = 130e3, 40e3
    # compute subfault distances
    D, Dstrike, Ddip = compute_subfault_distances(new_fault_southern)

    # correlation matrix: Gaussian with correlation lengths Lstrike and Ldip:
    C = compute_correlation_matrix(Dstrike, Ddip, Lstrike, Ldip)
    # compute mean slip from desired Mw
    mean_slip = compute_mean_slip(fault_southern, Mw_desired=8.8)
    # Find eigenvalues, and eigenvector matrix. Columns V[:,k] are eigenvectors.
    lam, V, mean_slip_g = compute_eigenmodes(C, mean_slip)
    plot_eigenvalues(lam, kplot=20,  filename='eigenvalues-2.png')

    plot_eigenmodes(fault_southern, new_fault_southern, topo, V,
                modes=[2, 4], slip_factor=18.,
                filename='CSZmodes-2.png')

    # ------------------------------------------------------------------
    # sys.exit("\nEXIT PROGRAM AT CASE #2\n")
    # ------------------------------------------------------------------

    # Taper functions
    max_depth = 20000.
    tau = lambda d: 1. - np.exp((d - max_depth)*20/max_depth)

    # Compute deformation (GANTI)
    nx_dtopo = 181
    ny_dtopo = 361
    x_dtopo = np.linspace(-126, -123, nx_dtopo)
    y_dtopo = np.linspace(39, 45, ny_dtopo)       
    dZ, dtopo = compute_deformation(new_fault_southern, x_dtopo, y_dtopo)

    # Pelajari interpolasi di sekitar Crescent City
    print("\ninterpolate dtopo around Crescent City location:")
    xcc, ycc = -124.1838, 41.7456
    i1cc = np.where(dtopo.x<xcc)[0].max()
    j1cc = np.where(dtopo.y<ycc)[0].max()
    a1cc = (xcc-dtopo.x[i1cc])/(dtopo.x[i1cc+1]-dtopo.x[i1cc])
    a2cc = (ycc-dtopo.y[j1cc])/(dtopo.y[j1cc+1]-dtopo.y[j1cc])
    if (a1cc<0.) or (a1cc>1.) or (a2cc<0.) or (a2cc>1.):
        print ('*** Interpolation to CC not correct!')

    # test realization
    ntrials = 1000   # 10000
    nterms = 60
    Mo_desired_south = 10.**(1.5 * 8.8 + 9.05)
    realizations = test_realizations(ntrials, nterms, dZ, y_dtopo, new_fault_southern, lam, V, tau, Mo_desired_south)
    plot_realizations(new_fault_southern, dZ, y_dtopo, lam, V, tau, nterms, Mo_desired_south)
    
    # Generate realizations
    random.seed(12345)
    ntrials = 2000  # 20000
    realizations_dict = {}
    for nterms in [60, 7]:
        realizations = test_realizations(ntrials, nterms, dZ, y_dtopo, new_fault_southern, lam, V, tau, Mo_desired_south)
        realizations_dict[nterms] = realizations
    
    # Plot hazard curves
    print("Plot hazard curve")
    zetai = np.linspace(0, 8, 121)
    plot_hazard_curves(realizations_dict, zetai)
    
    # Plot KDE
    print("Plot KDE")
    dzs = np.linspace(-4, 4, 1001)
    plot_kde(realizations_dict, dzs)
    
    # Plot joint KDEs
    print("Plot KDE #1")
    plot_joint_kde(realizations_dict, 'EtaMax', 'Energy', x0=3, x1=12, y0=0, y1=4)
    print("Plot KDE #2")
    plot_joint_kde(realizations_dict, 'EtaMax', 'uplift', x0=1, x1=14, y0=-2, y1=6)

