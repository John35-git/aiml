import numpy as np
import matplotlib.pyplot as plt

x = np.array([1,2,4,3,5])
y = np.array([1,3,3,2,5])

mx, my = np.mean(x), np.mean(y)
vx, vy = np.var(x), np.var(y)
cov = np.mean((x-mx)*(y-my))

b1 = cov/vx
b0 = my-b1*mx
pred = b0+b1*x
rmse = np.sqrt(np.mean((y-pred)**2))

print("Mean X:", mx, "\nMean Y:", my)
print("Variance X:", vx, "\nVariance Y:", vy)
print("Covariance:", cov)
print("Slope:", b1, "\nIntercept:", b0)
print("Equation: Y =", b0, "+", b1, "X")
print("RMSE:", round(rmse,4))

plt.figure(figsize=(10,6))
plt.scatter(x,y,color="blue",label="Actual Data Points")
plt.plot([0,6], b0+b1*np.array([0,6]), "r-",label="Regression Line")
plt.scatter(0,b0,color="green",s=100,label="Y-intercept")
plt.plot([2,3],[2,2],"m--",label="Run = 1")
plt.plot([3,3],[2,2.8],"--",color="orange",label="Rise = 0.8")
plt.text(3.5,5,f"Y = {b0} + {b1}X\nRMSE = {rmse:.4f}")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Simple Linear Regression")
plt.grid()
plt.legend()
plt.show()
