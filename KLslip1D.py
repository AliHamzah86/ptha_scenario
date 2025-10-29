'''
KLslip1D.py

References:
Generating Random Earthquake Events for Probabilistic Tsunami Hazard Assessment, 
by R. J. LeVeque, K. Waagan, F. I. Gonzlez, D. Rim, and G. Lin,
http://arxiv.org/abs/1605.02863. 

'''

import numpy as np
import matplotlib.pyplot as plt
import dtopotools
from scipy import stats
import pandas as pd
import numpy as np
import os
import KDEplots

verbose = True

subdir = 'figs_sulawesi_1d'
os.makedirs(subdir, exist_ok=True)

# fungsi unutk menyimpan gambar
def savefigp(fname):
    fname = fname.replace('png', 'jpg')
    fname = os.path.join(subdir, fname)
    plt.savefig(fname, dpi=250, bbox_inches='tight')
    print(f"Created {fname}")

def calculate_rigidity(L, W, mean_slip, Mo_desired):
        """
        Menghitung modulus geser berdasarkan panjang, lebar, dan slip.
        
        Parameters:
        -----------
        L : float
            Panjang sesar (m).
        W : float
            Lebar sesar (m).
        mean_slip : float
            Slip rata-rata (m).
        Mo_desired : float
            Momen seismik yang diinginkan (N*m).
        
        Returns:
        --------
        rigidity : float
            Modulus geser (N/m^2).
    
        """
        Mo_desired = 10**(Mw_desired * 3./2. + 9.05)  # m^3
        rigidity = Mo_desired / (L * W * mean_slip)  # hitung modulus geser
    
        return rigidity
    

# Hitung magnitudo
def magnitude(L, W, mean_slip, rigidity):
    """    Menghitung magnitudo berdasarkan panjang, lebar, slip rata-rata, dan modulus ges er.
    Parameters:
    -----------
    L : float
        Panjang sesar (m).
    W : float
        Lebar sesar (m).
    mean_slip : float
        Slip rata-rata (m).
    rigidity : float
        Modulus geser (N/m^2).
    Returns:
    --------
    Mw : float
        Magnitudo momen (Mw).
    """  
    
    Mo = L * W * mean_slip * rigidity
    Mw = 2./3. * (np.log10(Mo) - 9.05)
    if verbose:
        print(f"Mo = {Mo:.2e} N*m")
        print(f"mean magnitude Mw = {Mw:.2f}")

    return Mw

# Fungsi taper untuk distribusi slip sepanjang arah down-dip
# Taper ini digunakan untuk mengatur distribusi slip pada sesar berdasarkan kedalaman atau posisi 
# down-dip.
def taper(W=15e3, depth0=11.99e3, max_depth=53.88e3, dip=21, taper='exp_depth', make_plot=None):
    """
    Menghitung fungsi taper tau(x) untuk distribusi slip sepanjang arah down-dip.
    
    Parameters:
    -----------
    taper : str, default='exp_depth'
        Jenis taper yang digunakan. Pilihan:
        - 'none': Slip seragam (tau = 1).
        - 'cospower': Taper simetris berbasis kosinus pangkat.
        - 'cospower_downdip': Taper kosinus hanya di bagian bawah sesar.
        - 'WangHe': Taper tidak simetris berdasarkan Wang dan He (2008).
        - 'exp_depth': Taper eksponensial berdasarkan kedalaman.
    make_plot : bool, default=None
        Jika True, buat plot tau(x) vs. jarak down-dip (km).
        Jika None, plot hanya dibuat untuk taper='exp_depth'.

    Parameter sesar untuk Sulawesi Utara.    
    W : float, default=15e3
    depth0 : float, default=11.99e3
    max_depth : float, default=53.88e3
    dip : float, default=21
 
    Returns:
    --------
    tau : callable
        Fungsi tau(x) yang menghitung nilai taper untuk posisi down-dip x (m).
    
    Notes:
    ------
    - Parameter sesar disesuaikan untuk Sulawesi Utara berdasarkan sulawesi.csv.
    - Plot menampilkan taper sepanjang arah down-dip dalam km.
    """
       
    # Posisi down-dip untuk evaluasi
    x = np.linspace(0, W, 201)[:-1]  # Posisi down-dip (m)
    xkm = x / 1e3  # Konversi ke km untuk plotting
    
    # Definisi fungsi taper berdasarkan jenis
    if taper == 'none':
        tau = lambda x: np.ones(x.shape)
    
    elif taper == 'cospower':
        power = 10
        tau = lambda x: 1. - (1. - 0.5 * (1. + np.cos(2 * np.pi * (x + 0.5 * W) / W))) ** power
    
    elif taper == 'cospower_downdip':
        power = 10
        tau = lambda x: np.where(x < W / 2, 1., 
                                1. - (1. - 0.5 * (1. + np.cos(2 * np.pi * (x + 0.5 * W) / W))) ** power)
    
    elif taper == 'WangHe':
        broadness = 0.25
        qskew = 0.65
        
        def delta(xp):
            d1 = (12. / qskew ** 3) * xp ** 2 * (qskew / 2. - xp / 3.)
            dq = 2.
            d2 = dq + (12. / (1. - qskew) ** 3) * (
                (xp ** 3 / 3. - xp ** 2 * (1 + qskew) / 2. + qskew * xp) -
                (qskew ** 3 / 3. - qskew ** 2 * (1 + qskew) / 2. + qskew ** 2)
            )
            d = np.where(xp <= qskew, d1, d2)
            return d
        
        def tau(x):
            xp = (x - x[0]) / (x[-1] - x[0])
            return delta(xp) * (1. + np.sin(broadness * np.pi * delta(xp)))
    
    elif taper == 'exp_depth':
        tau_depth = lambda d: 1. - np.exp((d - max_depth) * 20 / max_depth)
        tau = lambda x: tau_depth(depth0 + x * np.sin(dip * np.pi / 180.))
    
    else:
        raise ValueError(f"Taper '{taper}' tidak dikenali. Pilihan: none, cospower, cospower_downdip, WangHe, exp_depth")    
    
   # Buat plot jika make_plot=True atau (make_plot=None dan taper='exp_depth')
    if make_plot or (make_plot is None and taper == 'exp_depth'):
        plt.figure(figsize=(5, 3))
        plt.plot(xkm, tau(x), label=f'Taper: {taper}')
        plt.xlabel('km down-dip')
        plt.ylabel('Taper value')
        plt.title('Taper Function')
        plt.ylim(-0.1, 1.1)
        plt.legend()
        plt.grid(True)
        savefigp('taper.png')

    return tau


# Hitung Covariance matrix dan eigen-decomposition
def covariance_matrix(x, mu, cdip):
    """
    Menghitung matriks kovarians berdasarkan posisi down-dip x, 
    mean slip mu, dan panjang korelasi cdip.
    
    Parameters:
    -----------
    x : array_like
        Posisi down-dip (m).
    mu : array_like
        Mean slip pada posisi down-dip.
    cdip : float
        Panjang korelasi (m).
    
    Returns:
    --------
    C : ndarray
        Matriks kovarians.
    """
    m = len(x)
    
    # Fungsi korelasi
    def corr(x1, x2):
        return np.exp(-abs(x1 - x2) / cdip)
    
    # Matriks korelasi
    Chat = np.eye(m)
    for i in range(m):
        for j in range(m):
            Chat[i, j] = corr(x[i], x[j])
    
    # Matriks kovarians
    alpha = 0.75
    sigma = alpha * mu
    S = np.diag(sigma)
    C = S @ Chat @ S
    
    return C


# Hitung Dekomposisi eigen
def eigen_decomposition(C):
    """
    Menghitung dekomposisi eigen dari matriks kovarians C.
    
    Parameters:
    -----------
    C : ndarray
        Matriks kovarians.
    
    Returns:
    --------
    lam : ndarray
        Nilai eigen (eigenvalues).
    V : ndarray
        Vektor eigen (eigenvectors).
    """
    lam, V = np.linalg.eig(C)
    lam = np.real(lam)
    V = np.real(V)
    
    # Normalisasi vektor eigen
    for k in range(len(lam)):
        V[:, k] = V[:, k] / np.linalg.norm(V[:, k], 2)
        if V[10, k] < 0:
            V[:, k] = -V[:, k]
    
    # Urutkan nilai dan vektor eigen
    i = np.argsort(lam)[::-1]
    lam = lam[i]
    V = V[:, i]
    
    return lam, V


# Plot eigenvalue
def plot_eigenvalues(lam, kplot=20):
    """
    Plot nilai eigen dari matriks kovarians.
    
    Parameters:
    -----------
    lam : ndarray
        Nilai eigen (eigenvalues).
    kplot : int, default=20
        Jumlah nilai eigen yang akan diplot.
    """
    plt.figure(figsize=(5, 4))
    plt.loglog(range(1, kplot + 1), lam[:kplot], 'o', label=r'$\lambda$')
    k = np.linspace(1, kplot, kplot)
    numer = int(round(lam[0]))
    plt.plot(k, numer / k**2, 'r', label='$%i/k^2$' % numer)
    plt.legend(fontsize=24)
    plt.xlim(1, 20)
    plt.ylim(10, 10**4.5)
    plt.title(f"First {kplot} eigenvalues of Covariance matrix", fontsize=24)
    savefigp('eigenvalues_sulawesi.png')
    return plt


# Plot eigenmodes
def plot_eigenmodes(xkm, tau, V):
    """
    Plot eigenmodes dari matriks kovarians.
    
    Parameters:
    -----------
    xkm : array_like
        Posisi down-dip dalam km.
    tau : callable
        Fungsi taper yang menghitung nilai taper untuk posisi down-dip x (m).
    V : ndarray
        Vektor eigen (eigenvectors).
    """
    plt.figure(figsize=(12, 7))
    plt.plot(xkm, tau(x), 'k--', label='taper', linewidth=3)
    for k in range(5):
        plt.plot(xkm, V[:, k] / np.max(V[:, k]), label=f'k = {k}')
    plt.legend(loc='lower right', fontsize=24)
    plt.xlim(0, 20)
    plt.ylim(-1.1, 1.1)
    plt.xlabel('km down-dip', fontsize=22)
    plt.title('Eigenmodes', fontsize=24)
    savefigp('eigenmodes_sulawesi.png')

    return plt


# Hitung slip dan deformasi dasar laut menggunakan KL
# Fungsi KL (Karhunen-Loève) untuk menghitung slip dan deformasi dasar laut 
def KL(z, mu, lam, V, dZ):
    slip = mu.copy()
    for k in range(1, len(z)):
        slip += z[k] * np.sqrt(lam[k]) * V[:, k]
    z_dtopo = dZ[:, 0].copy()
    for k in range(1, len(z)):
        z_dtopo += z[k] * np.sqrt(lam[k]) * dZ[:, k]

    return slip, z_dtopo



# program utama
if __name__ == "__main__":

    make_plot = True  # Atur ke True untuk membuat plot
    verbose = True  # Atur ke True untuk menampilkan informasi rinci

    # Parameter sesar untuk Sulawesi Utara
    dip = 21.                                   # sudut dip dari sulawesi.csv
    depth0 = 11.99e3                            # kedalaman atas sesar (m)
    W = 15e3                                    # lebar sesar rata-rata (m)
    x = np.linspace(0, W, 201)[:-1]             # posisi down-dip (m)
    xkm = x / 1e3                               # km untuk plotting
    ndip = len(x)                               # jumlah subfaults down-dip 
    m = ndip                                    # jumlah total subfaults (1 dimensi)

    cdip_fraction = 0.4                         # faktor korelasi
    cdip = cdip_fraction * W                    # panjang korelasi (m)
    mean_slip = 9.1                             # mean slip dari sulawesi.csv (m)
    L = 500e3                                   # panjang sesar (m)   [asumsi]                ???????
    rigidity = 3.55e10                          # modulus geser (N/m^2)
    
    if verbose:
        Mw_desired = 7.5
        rigidity_desired = calculate_rigidity(L, W, mean_slip, Mw_desired)
        print(f"rigidity [given]   = {rigidity:.2e} N/m^2")
        print(f"rigidity [desired] = {rigidity_desired:.2e} N/m^2")

    # Hitung modulus geser
    Mw = magnitude(L, W, mean_slip, rigidity)

    # Taper default ('exp_depth')
    tau = taper(W=15e3, depth0=11.99e3, max_depth=53.88e3, dip=21, taper='exp_depth', make_plot=None)
 
    # Hitung total slip dan mu
    total_slip = mean_slip * len(x)
    mu = total_slip * tau(x) / np.sum(tau(x))
    # hitung matriks kovarians
    C = covariance_matrix(x, mu, cdip)
    # hitung dekomposisi eigen
    lam, V = eigen_decomposition(C)
    if make_plot:
        plt = plot_eigenvalues(lam, kplot=20)
        plt1 = plot_eigenmodes(xkm, tau, V)

    # Definisikan subfault
    subfault = dtopotools.SubFault()
    subfault.coordinate_specification = "top center"
    subfault.longitude = 121.575  # rata-rata longitude
    subfault.latitude = 1.34      # rata-rata latitude
    subfault.depth = depth0
    subfault.strike = 65.225      # rata-rata strike
    subfault.length = L
    subfault.width = W
    subfault.dip = dip
    subfault.rake = 115.425       # rata-rata rake
    subfault.slip = 9.1

    # Subdivisi sesar
    fault = dtopotools.SubdividedPlaneFault(subfault, nstrike=1, ndip=ndip)

    # Grid deformasi
    n_dtopo = 1001
    x_dtopo = np.linspace(119, 124, n_dtopo)  # longitude Sulawesi Utara
    xkm_dtopo = x_dtopo * 111  # konversi ke km
    y_dtopo = np.array([0, 1.34, 3])  # latitude Sulawesi Utara

    nterms = 20
    dZ = np.zeros((n_dtopo, nterms + 1))
    for j in range(nterms + 1):
        for k, s in enumerate(fault.subfaults):
            s.slip = V[k, j]
        dtopo = fault.create_dtopography(x_dtopo, y_dtopo, times=[1.], verbose=False)
        dZ[:, j] = dtopo.dZ[0, 1, :]

        # Plot realisasi
        np.random.seed(12333)
        for rno in range(1, 5):
            z = np.random.randn(nterms + 1)
            slip, z_dtopo = KL(z, mu, lam, V, dZ)
            nterms3 = 3
            slip3, z_dtopo3 = KL(z[:nterms3], mu, lam, V, dZ)

            plt.figure(figsize=(14, 3))
            plt.subplot(121)
            plt.plot(xkm, slip, 'b', lw=2, label=f"{nterms} terms")
            plt.plot(xkm, slip3, 'r', lw=2, label=f"{nterms3} terms")
            plt.legend(fontsize=16)
            plt.ylim(-5, 25)
            plt.xlabel('km down-dip', fontsize=18)
            plt.title('Slip on fault plane', fontsize=20)

            Mo = L * W * np.sum(np.abs(slip)) / len(slip) * rigidity
            Mw = 2./3. * (np.log10(Mo) - 9.05)
            plt.text(15, 5, f"Mw = {Mw:.2f}", fontsize=16, color='b')
            Mo = L * W * np.sum(np.abs(slip3)) / len(slip3) * rigidity
            Mw = 2./3. * (np.log10(Mo) - 9.05)
            plt.text(15, 2, f"Mw = {Mw:.2f}", fontsize=16, color='r')

            plt.subplot(122)
            plt.plot(xkm_dtopo, z_dtopo, 'b', lw=2, label=f"{nterms} terms")
            plt.plot(xkm_dtopo, z_dtopo3, 'r', lw=2, label=f"{nterms3} terms")
            plt.legend(fontsize=16)
            plt.xlim(119 * 111, 124 * 111)
            plt.ylim(-5, 10)
            plt.xlabel('km from trench', fontsize=18)
            plt.title('Sea floor deformation', fontsize=20)
            savefigp(f'sample_realization_sulawesi_{str(rno).zfill(2)+str(j).zfill(2)}.png')
            print(f"Created sample_realization_sulawesi_{str(rno).zfill(2)+str(j).zfill(2)}.png")
        
        plt.close('all')