import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import multivariate_normal

# Define parameters for the multi-modal Gaussian mixture in 2D
# Four components with means along the x-axis, isotropic covariances
means = [np.array([-3, 0]), np.array([-1, 0]), np.array([1, 0]), np.array([3, 0])]
covariances = [np.array([[0.5, 0], [0, 0.5]]) for _ in means]  # Circular Gaussians
weights = [0.3, 0.25, 0.25, 0.2]  # Adjust weights to vary peak heights slightly

# Create a grid for x and y
x = np.linspace(-5, 5, 200)
y = np.linspace(-3, 3, 200)  # Wider in y for base similar to image
X, Y = np.meshgrid(x, y)

# Stack for PDF evaluation
pos = np.dstack((X, Y))

# Compute the mixture density
Z = np.zeros_like(X)
for w, mu, cov in zip(weights, means, covariances):
    Z += w * multivariate_normal(mean=mu, cov=cov).pdf(pos)

# Normalize Z to make peaks around 0.1-0.2 like in the image
Z = Z / np.max(Z) * 0.2

# Plot the 3D surface
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, cmap='RdBu_r', rstride=5, cstride=5, linewidth=0.5, edgecolor='gray', antialiased=True)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('p(x,y)')
ax.set_title('3D Surface of Multi-Modal Gaussian Mixture')
ax.view_init(elev=20, azim=-45)  # Adjust to match the image's perspective
ax.set_zlim(0, 0.25)  # Approximate z-range from image
plt.show()
plt.savefig('multi_modal_3d_distribution.svg', dpi=300)