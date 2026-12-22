import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon, resize
import time

def dft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    omega = np.exp(-1j*2*np.pi/N)
    x = np.array([omega**i for i in range(N)])
    dft_mat = np.column_stack([x**i for i in range(N)])
    return dft_mat @ mat
    
def inv_dft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    omega = np.exp(1j*2*np.pi/N)
    x = np.array([omega**i for i in range(N)])
    inv_dft_mat = (1/N)*np.column_stack([x**i for i in range(N)])
    return inv_dft_mat @ mat

class FBP:
    def __init__(self, sinogram: np.ndarray, theta: np.ndarray, x_dim, y_dim):
        self.sinogram = sinogram
        self.theta = theta
        self.cos_theta = np.cos(theta)
        self.sin_theta = np.sin(theta)
        self.x_dim = x_dim
        self.y_dim = y_dim

        self.N, self.M = self.sinogram.shape

        start = time.time()
        self.filtered_projection = self._filtered_projection(self.sinogram).real
        print(f"Time, filtered_projection: {time.time()-start}")
        
        self.image_reconstructed = np.zeros((self.x_dim, self.y_dim))

    def _filtered_projection(self, sinogram: np.ndarray) -> np.ndarray:
        padded_sinogram = np.zeros((2*self.N, self.M), dtype=complex)
        padded_sinogram[:self.N, :] = self.sinogram
        padded_sinogram_ft = dft(padded_sinogram)
        k = np.arange(2*self.N)
        ramp = np.minimum(k, 2*self.N-k)/(2*self.N)
        padded_filtered_sinogram_ft = padded_sinogram_ft * ramp[:, None] # Hadamard product
        return inv_dft(padded_filtered_sinogram_ft)[:self.N, :]

    def reconstruct(self) -> np.ndarray:
        start = time.time()
        x, y = np.mgrid[:self.x_dim, :self.y_dim] - self.N//2
        for i in range(self.M):
            t = np.round(y*self.cos_theta[i] - x*self.sin_theta[i] + self.N //2).astype(int)
            t = np.clip(t, 0, self.N - 1)
            self.image_reconstructed += self.filtered_projection[t, i]
        self.image_reconstructed = np.pi*self.image_reconstructed/self.M
        print(f"Time, reconstruct: {time.time() - start}")
        return self.image_reconstructed

    def plot(self):
        plt.figure()
        plt.imshow(self.image_reconstructed, cmap="gray")
        plt.colorbar()
        plt.show()

    def error(self, image: np.ndarray) -> float:
        print("Max error: ", np.max(np.abs(image-self.image_reconstructed)))
        return 0.0

    def plot_error(self, image: np.ndarray) -> None:
        plt.figure()
        plt.imshow(np.abs(image-self.image_reconstructed), cmap="gray")
        plt.colorbar()
        plt.show()
        return None


def main():
    N = 400
    image = resize(shepp_logan_phantom(), (N, N), anti_aliasing=True)
    x_dim, y_dim = image.shape

    theta = np.linspace(0.0, 180, 50*N, endpoint=False)
    sinogram = radon(image, theta=theta, circle=True)

    app = FBP(sinogram, np.deg2rad(theta), x_dim, y_dim)
    print(sinogram.shape)
    print(app.M)
    app.reconstruct()
    app.plot()
    app.plot_error(image)
    app.error(image)

def save_data_for_cpp():
    image = shepp_logan_phantom()
    x_dim, y_dim = image.shape

    theta = np.linspace(0.0, 180, 50*x_dim, endpoint=False)
    sinogram = radon(image, theta=theta, circle=True)
    np.savetxt("data/sinogram.csv", sinogram, delimiter=",")
    np.savetxt("data/theta.csv", np.deg2rad(theta), delimiter=",")

if __name__=="__main__":
    main() 
    



