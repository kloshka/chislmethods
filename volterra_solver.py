import math
import numpy as np
import matplotlib.pyplot as plt


def kernelFunc(x, t):
    return x


def rhsFunc(x):
    return math.cosh(x) - x * math.sinh(x)


def exactSolution(x):
    return math.cosh(x)


def solveVolterra(a, b, n, lam, kFunc, fFunc):
    h = (b - a) / n
    xGrid = [a + i * h for i in range(n + 1)]
    yGrid = [0.0] * (n + 1)
    yGrid[0] = fFunc(xGrid[0])
    for i in range(1, n + 1):
        xi = xGrid[i]
        quadSum = 0.5 * kFunc(xi, xGrid[0]) * yGrid[0]
        for j in range(1, i):
            quadSum += kFunc(xi, xGrid[j]) * yGrid[j]
        denom = 1.0 - 0.5 * lam * h * kFunc(xi, xi)
        yGrid[i] = (fFunc(xi) + lam * h * quadSum) / denom
    return xGrid, yGrid


def printComparisonTable(a, b, n, lam):
    xGrid, yGrid = solveVolterra(a, b, n, lam, kernelFunc, rhsFunc)
    print(f"=== Таблица сравнения при N = {n} (h = {(b - a) / n:.4f}) ===")
    print(f"{'i':>3} | {'x_i':>6} | {'y_i (числ.)':>14} | {'y(x_i) (точн.)':>14} | {'Погрешность':>14}")
    print("-" * 63)
    for i, (xi, yi) in enumerate(zip(xGrid, yGrid)):
        yEx = exactSolution(xi)
        err = abs(yEx - yi)
        print(f"{i:3d} | {xi:6.2f} | {yi:14.6f} | {yEx:14.6f} | {err:14.6e}")
    print()


def printConvergenceTable(a, b, lam, gridSizes):
    print("=== Исследование скорости сходимости ===")
    print(f"{'N':>6} | {'h':>8} | {'Макс. погрешность E(h)':>22} | {'E(2h) / E(h)':>14}")
    print("-" * 58)
    prevErr = None
    for n in gridSizes:
        xGrid, yGrid = solveVolterra(a, b, n, lam, kernelFunc, rhsFunc)
        maxErr = max(abs(exactSolution(xi) - yi) for xi, yi in zip(xGrid, yGrid))
        ratioStr = f"{prevErr / maxErr:14.3f}" if prevErr is not None else f"{'—':>14}"
        print(f"{n:6d} | {(b - a) / n:8.4f} | {maxErr:22.6e} | {ratioStr}")
        prevErr = maxErr
    print()


def buildReportPlots(a, b, lam, outputPath="volterra_plot.png"):
    x5, y5 = solveVolterra(a, b, 5, lam, kernelFunc, rhsFunc)
    x10, y10 = solveVolterra(a, b, 10, lam, kernelFunc, rhsFunc)

    err5 = [abs(exactSolution(xi) - yi) for xi, yi in zip(x5, y5)]
    err10 = [abs(exactSolution(xi) - yi) for xi, yi in zip(x10, y10)]

    xFine = np.linspace(a, b, 200)
    yFine = np.cosh(xFine)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=220)

    ax1.plot(xFine, yFine, "k-", lw=1.8, label="Точное решение $y(x) = \\cosh(x)$")
    ax1.plot(x10, y10, "bo--", ms=5, lw=1.2, label="Численное ($N = 10$)")
    ax1.plot(x5, y5, "rs:", ms=5, lw=1.2, label="Численное ($N = 5$)")
    ax1.set_title("Сравнение точного и численного решений", fontsize=11)
    ax1.set_xlabel("$x$", fontsize=10)
    ax1.set_ylabel("$y(x)$", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9)

    ax2.plot(x10, err10, "bo-", ms=5, lw=1.3, label="Погрешность $|y(x_i) - y_i|$ ($N = 10$)")
    ax2.plot(x5, err5, "rs--", ms=5, lw=1.3, label="Погрешность $|y(x_i) - y_i|$ ($N = 5$)")
    ax2.set_title("Распределение абсолютной погрешности", fontsize=11)
    ax2.set_xlabel("$x$", fontsize=10)
    ax2.set_ylabel("$\\Delta(x)$", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(outputPath, dpi=220)
    plt.show()


if __name__ == "__main__":
    a, b, lam = 0.0, 1.0, 1.0
    printComparisonTable(a, b, 5, lam)
    printComparisonTable(a, b, 10, lam)
    printConvergenceTable(a, b, lam, [5, 10, 20, 40, 80])
    buildReportPlots(a, b, lam, "volterra_plot.png")
