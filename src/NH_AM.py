#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 11 21:15:57 2026

@author: noone
"""

import numpy as np
import matplotlib.pyplot as plt
import math
import numpy.linalg as LA
from scipy.linalg import expm, eig, eigvals
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D

class NH_AM:
    """
    Complete simulation suite for Hermitian and Non-Hermitian Topological systems.
    Includes 3D spectral surfaces, EP winding, and Parameter Path analysis.
    """
    def __init__(self, t, l, d, d1, B, g1, g2, B1, t1):
        self.t, self.l, self.d, self.d1 = t, l, d, d1
        self.B, self.g1, self.g2, self.B1, self.t1 = B, g1, g2, B1, t1

        # Basis Matrices
        self.s_0 = np.eye(2, dtype=complex)
        self.s_x = np.array([[0, 1], [1, 0]], dtype=complex)
        self.s_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        self.s_z = np.array([[1, 0], [0, -1]], dtype=complex)

    # --- CORE HAMILTONIANS (PREVIOUSLY DEFINED) ---

    def Herm_H(self, kx, ky):
        return -self.t*(math.cos(kx) + math.cos(ky))*self.s_0 + self.l*(-math.sin(kx)*self.s_y + math.sin(ky)*self.s_x) + self.d*(math.cos(kx)-math.cos(ky))*self.s_z + self.B*self.s_z

    def NH_H(self, kx, ky):
        return -self.t*(math.cos(kx) + math.cos(ky))*self.s_0 + self.l*(math.sin(kx)*self.s_y - math.sin(ky)*self.s_x) + self.d*(math.cos(kx)-math.cos(ky))*self.s_z + 1j*self.d1*(math.cos(kx)-math.cos(ky))*self.s_0 + self.B*self.s_z

    def NH_H_1(self, kx, ky):
        return -self.t*(math.cos(kx) + math.cos(ky))*self.s_0 + self.l*(math.sin(kx)*self.s_y - math.sin(ky)*self.s_x) + self.d*(math.cos(kx)-math.cos(ky))*self.s_z + 1j*self.d1*(math.cos(kx)-math.cos(ky))*self.s_0

    def NH_H_EP(self, kx, ky):
        return -self.t*(2-0.5*(kx**2 + ky**2))*self.s_0 + self.l*(-kx*self.s_y + ky*self.s_x) + self.d*(0.5*(-kx**2 + ky**2))*self.s_z - (1j)*self.g1*self.s_0 - 1j*self.g2*self.s_z + (self.B1*self.s_x + self.B1*self.s_y)

    # --- SPECTRAL HELPER FUNCTIONS ---

    def Eigen(self, kx, ky):
        return np.sort(LA.eigvals(self.Herm_H(kx, ky)))

    def abs_Eigen(self, kx, ky):
        return np.sort(np.abs(LA.eigvals(self.NH_H(kx, ky))))

    def abs_Eigen_1(self, kx, ky):
        return np.sort(np.abs(LA.eigvals(self.NH_H_1(kx, ky))))

    # --- MATRIX GENERATORS FOR 3D PLOTTING ---

    def _generate_matrix(self, kx_s, ky_s, eigen_func, band_idx):
        """Generic helper to generate Z-axis data for 3D surfaces."""
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        Z = np.zeros([len(kxs), len(kys)], dtype=complex)
        for i in range(len(kxs)):
            for j in range(len(kys)):
                Z[i, j] = eigen_func(kxs[i], kys[j])[band_idx]
        return Z

    def Herm_contr_matrix_0(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.Eigen, 0)
    def Herm_contr_matrix_1(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.Eigen, 1)
    def NH_contr_matrix_0(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.abs_Eigen, 0)
    def NH_contr_matrix_1(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.abs_Eigen, 1)
    def NH_1_contr_matrix_0(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.abs_Eigen_1, 0)
    def NH_1_contr_matrix_1(self, kx_s, ky_s): return self._generate_matrix(kx_s, ky_s, self.abs_Eigen_1, 1)

    # --- 3. 3D VISUALIZATION METHODS ---

    def _plot_3d_surface(self, kx_s, ky_s, mat0, mat1, title):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        KY, KX = np.meshgrid(kxs, kys)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        ax.plot_surface(KX, KY, mat0, cmap=cmap, alpha=0.8)
        ax.plot_surface(KX, KY, mat1, cmap=cmap, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("kx"); ax.set_ylabel("ky"); ax.set_zlabel("Energy")
        plt.show()

    def Herm_3d_contr(self, kx_s, ky_s):
        self._plot_3d_surface(kx_s, ky_s, self.Herm_contr_matrix_0(kx_s, ky_s), 
                              self.Herm_contr_matrix_1(kx_s, ky_s), "Hermitian Bands: t=0, l=0.4, d=0.2, B=0")

    def NH_3d_contr(self, kx_s, ky_s):
        self._plot_3d_surface(kx_s, ky_s, self.NH_contr_matrix_0(kx_s, ky_s), 
                              self.NH_contr_matrix_1(kx_s, ky_s), "Non-Hermitian Bands (abs)")

    # --- 4. ENERGY WINDING & PARAMETER PATHS ---

    def Energy_spectrum_winding(self, r, n):
        """Plots the complex energy winding around an Exceptional Point."""
        theta = np.linspace(0, 2*np.pi, n)
        energies = []
        for t in theta:
            kx, ky = r * np.cos(t), r * np.sin(t) # Circular path around origin
            H = self.NH_H_EP(kx, ky)
            energies.append(LA.eigvals(H))
        
        energies = np.array(energies)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(theta, np.real(energies[:, 0]), np.imag(energies[:, 0]), color='red', label="Band 0")
        ax.plot(theta, np.real(energies[:, 1]), np.imag(energies[:, 1]), color='black', label="Band 1")
        ax.set_xlabel('Theta (Path)'); ax.set_ylabel('Real(E)'); ax.set_zlabel('Imag(E)')
        plt.legend(); plt.show()
        
    def calculate_spin_texture(self, kx, ky, band_index=0):
        """
        Calculates the expectation values <sigma_x>, <sigma_y>, <sigma_z>
        for a specific band at (kx, ky).
        """
        H = self.H_static(kx, ky)
        eigenvalues, eigenvectors = LA.eig(H)
        
        # Sort by real part of eigenvalues to pick the specific band
        idx = np.argsort(np.real(eigenvalues))
        psi = eigenvectors[:, idx[band_index]]
        
        # Normalize the state for expectation value calculation
        psi = psi / LA.norm(psi)
        
        sx_exp = np.real(np.conj(psi).T @ self.s_x @ psi)
        sy_exp = np.real(np.conj(psi).T @ self.s_y @ psi)
        sz_exp = np.real(np.conj(psi).T @ self.s_z @ psi)
        
        return sx_exp, sy_exp, sz_exp

    def plot_spin_texture(self, grid_size=20):
        """
        Visualizes the spin orientation across the Brillouin Zone using a quiver plot.
        """
        ks = np.linspace(-np.pi, np.pi, grid_size)
        KX, KY = np.meshgrid(ks, ks)
        SX, SY, SZ = np.zeros(KX.shape), np.zeros(KY.shape), np.zeros(KX.shape)

        for i in range(grid_size):
            for j in range(grid_size):
                SX[i, j], SY[i, j], SZ[i, j] = self.calculate_spin_texture(ks[j], ks[i])

        plt.figure(figsize=(10, 8))
        q = plt.quiver(KX, KY, SX, SY, SZ, cmap='RdYlBu')
        plt.colorbar(q, label='$\langle \sigma_z \\rangle$ (Out-of-plane spin)')
        plt.title("Spin Texture of the Lower Band")
        plt.xlabel("$k_x$"); plt.ylabel("$k_y$")
        plt.show()

if __name__ == "__main__":
    # Example Parameters from your script
    sim = NH_AM(t=1, l=0.4, d=0.2, d1=1, B=0, g1=0, g2=0, B1=0, t1=0)
    # Generate the 3D surfaces
    sim.Herm_3d_contr(30, 30)