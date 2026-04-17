"""mediante el uso del operador de sobel y el algoritmo de las abejas, hacer un
detector de bordee de imagen. Debe mostrar la imagen original y la imagen con los
bordes optenidos. Asi como la mascara generada por este algoritmo"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

# Artificial Bee Colony
class ArtificialBeeColony:
    def __init__(self, fitness_function, lower_bounds, upper_bounds, num_bees=20, max_iter=50):
        self.fitness_function = fitness_function
        self.lower_bounds = np.array(lower_bounds)
        self.upper_bounds = np.array(upper_bounds)
        self.num_bees = num_bees
        self.max_iter = max_iter
        self.num_params = len(lower_bounds)
        self.population = np.random.uniform(self.lower_bounds, self.upper_bounds,(self.num_bees, self.num_params))
        self.fitness = np.apply_along_axis(self.fitness_function, 1, self.population)
        self.best_bee = self.population[np.argmin(self.fitness)]

    def optimize(self):
        for iteration in range(self.max_iter):
            for i in range(self.num_bees):
                k = np.random.randint(0, self.num_params)
                phi = np.random.uniform(-1, 1)
                new_solution = np.copy(self.population[i])
                new_solution[k] = self.population[i, k] + phi * (self.population[i, k] - self.best_bee[k])
                new_solution = np.clip(new_solution, self.lower_bounds, self.upper_bounds)
                new_fitness = -self.fitness_function(new_solution)

                if new_fitness < self.fitness[i]:
                    self.population[i] = new_solution
                    self.fitness[i] = new_fitness

                if new_fitness < np.min(self.fitness):
                    self.best_bee = new_solution

            print(f"Iteration {iteration + 1}, Best Fitness: {np.min(self.fitness)}")

        return self.best_bee

# Leer imagen
img = cv2.imread('images.jpg', cv2.IMREAD_GRAYSCALE)

# Operador de Sobel
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

gradient = np.sqrt(sobelx**2 + sobely**2)
gradient = gradient / gradient.max() * 255
gradient = gradient.astype(np.uint8)

# Funcion fitness
def fitness(x):
    threshold = int(x[0])
    mask = gradient > threshold

    # queremos maximizar contraste borde / no borde
    edge_strength = np.mean(gradient[mask]) if np.sum(mask) > 0 else 0
    background = np.mean(gradient[~mask]) if np.sum(~mask) > 0 else 0
    score = -(edge_strength - background)

    return score

# Ejecutar ABC
lower_bounds = [0]
upper_bounds = [50]
abc = ArtificialBeeColony(fitness, lower_bounds, upper_bounds)
best_solution = abc.optimize()
best_threshold = int(best_solution[0])

print("Mejor umbral encontrado:", best_threshold)


# Generar mascara de bordes
edge_mask = gradient > best_threshold
edge_mask = edge_mask.astype(np.uint8) * 255
sobel_combined = cv2.addWeighted(edge_mask, 0.5, gradient, 0.5, 0)

# Mostrar resultados
"""
plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.title("Imagen original")
plt.imshow(img, cmap="gray")
plt.axis("off")
plt.subplot(1,3,2)
plt.title("Bordes detectados")
plt.imshow(edge_mask, cmap="gray")
plt.axis("off")
plt.subplot(1,3,3)
plt.title("Mascara generada")
plt.imshow(gradient, cmap="gray")
plt.axis("off")
plt.show()
"""

cv2.imshow('Original', img)
cv2.imshow('Bordes detectados', edge_mask)
cv2.imshow('Mascara', gradient)
cv2.imshow('Sobel Combinado', sobel_combined)
cv2.waitKey(0)
cv2.destroyAllWindows()