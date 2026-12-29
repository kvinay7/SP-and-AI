## 1. Train/Val/Test Split, Stratified K-Fold & Leakage Check

### Step 1: Concept & Interview Points
- **Golden rule:** Fit scalers, imputers, encoders, and vocabulary counts **inside** each training fold—never before splitting.
- **Stratified K-Fold:** Preserves class proportions across folds; always assert disjointness and full index coverage.
- **Production gotchas:** Random splits leak when data has user IDs, sessions, entities (use `GroupKFold`), or timestamps (use time-based splits).

### Step 2: Tiny-Data Hand Calculation
Suppose $n = 6$ samples with labels $y = [0, 0, 0, 1, 1, 1]$ and $k = 3$ folds:
- Class `0` indices: `[0, 1, 2]` $\rightarrow$ deal round-robin into folds 0, 1, 2.
- Class `1` indices: `[3, 4, 5]` $\rightarrow$ deal round-robin into folds 0, 1, 2.
- **Result:** Every fold has exactly **1** class-`0` and **1** class-`1` sample (ratio 50/50 preserved), with zero overlap.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def train_val_test_split_indices(n_samples, ratios=(0.6, 0.2, 0.2), seed=42):
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Ratios must sum to 1.0.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * ratios[0])
    n_val = int(n_samples * ratios[1])
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    assert set(train_idx).isdisjoint(val_idx)
    assert set(train_idx).isdisjoint(test_idx)
    assert set(val_idx).isdisjoint(test_idx)
    return train_idx, val_idx, test_idx


def stratified_kfold_indices(y, k=5, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(k)]
    for cls in np.unique(y):
        cls_idx = rng.permutation(np.flatnonzero(y == cls))
        for i, idx in enumerate(cls_idx):
            buckets[i % k].append(idx)

    folds = []
    seen = set()
    for i in range(k):
        val_idx = np.sort(np.asarray(buckets[i], dtype=int))
        train_idx = np.sort(
            np.concatenate([np.asarray(buckets[j], dtype=int) for j in range(k) if j != i])
        )
        assert set(train_idx).isdisjoint(val_idx)
        seen.update(val_idx.tolist())
        folds.append((train_idx, val_idx))
    assert seen == set(range(len(y)))
    return folds
```

#### Plain Java
```java
import java.util.*;

public final class SplitUtils {
    public record SplitIndices(int[] train, int[] val, int[] test) {}
    public record Fold(int[] train, int[] val) {}

    public static SplitIndices trainValTestSplit(int n, double[] ratios, long seed) {
        if (Math.abs(ratios[0] + ratios[1] + ratios[2] - 1.0) > 1e-9) {
            throw new IllegalArgumentException("Ratios must sum to 1.0");
        }
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        Random rng = new Random(seed);
        for (int i = n - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        }
        int nTrain = (int) (n * ratios[0]);
        int nVal = (int) (n * ratios[1]);
        int[] train = Arrays.copyOfRange(idx, 0, nTrain);
        int[] val = Arrays.copyOfRange(idx, nTrain, nTrain + nVal);
        int[] test = Arrays.copyOfRange(idx, nTrain + nVal, n);
        assertDisjoint(train, val);
        assertDisjoint(train, test);
        assertDisjoint(val, test);
        return new SplitIndices(train, val, test);
    }

    public static List<Fold> stratifiedKFold(int[] y, int k, long seed) {
        Map<Integer, List<Integer>> byClass = new TreeMap<>();
        for (int i = 0; i < y.length; i++) {
            byClass.computeIfAbsent(y[i], _k -> new ArrayList<>()).add(i);
        }
        Random rng = new Random(seed);
        List<List<Integer>> buckets = new ArrayList<>();
        for (int i = 0; i < k; i++) buckets.add(new ArrayList<>());

        for (List<Integer> indices : byClass.values()) {
            Collections.shuffle(indices, rng);
            for (int i = 0; i < indices.size(); i++) buckets.get(i % k).add(indices.get(i));
        }

        List<Fold> folds = new ArrayList<>();
        Set<Integer> seen = new HashSet<>();
        for (int i = 0; i < k; i++) {
            int[] val = buckets.get(i).stream().mapToInt(Integer::intValue).sorted().toArray();
            List<Integer> trainList = new ArrayList<>();
            for (int j = 0; j < k; j++) if (j != i) trainList.addAll(buckets.get(j));
            int[] train = trainList.stream().mapToInt(Integer::intValue).sorted().toArray();
            assertDisjoint(train, val);
            for (int v : val) seen.add(v);
            folds.add(new Fold(train, val));
        }
        if (seen.size() != y.length) throw new IllegalStateException("Fold coverage mismatch");
        return folds;
    }

    private static void assertDisjoint(int[] a, int[] b) {
        Set<Integer> set = new HashSet<>();
        for (int x : a) set.add(x);
        for (int x : b) if (set.contains(x)) throw new AssertionError("Leakage detected: " + x);
    }
}
```

### Step 4: Library (`sklearn`) & Verification Plot
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold

y = np.array([0] * 70 + [1] * 30)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ratios = [y[val_idx].mean() for _, val_idx in skf.split(np.zeros((len(y), 1)), y)]

plt.figure(figsize=(6, 3))
plt.bar(range(1, 6), ratios)
plt.axhline(y.mean(), color="red", linestyle="--", label="Global class-1 ratio")
plt.ylabel("Class-1 Fraction")
plt.xlabel("Fold")
plt.title("Stratified K-Fold Class Balance")
plt.legend()
plt.show()
```

---

## 2. Confusion Matrix & Classification Metrics

### Step 1: Concept & Interview Points
- **0–1 loss vs. metrics:** $\text{Accuracy} = 1 - \text{Error Rate}$, which is misleading on imbalanced classes.
- **Trade-offs:**
  - **Precision** $= \frac{\text{TP}}{\text{TP}+\text{FP}}$: prioritize when false positives are costly (spam, alerting).
  - **Recall / Sensitivity** $= \frac{\text{TP}}{\text{TP}+\text{FN}}$: prioritize when false negatives are costly (fraud, medical screening).
  - **Specificity** $= \frac{\text{TN}}{\text{TN}+\text{FP}}$ and **FPR** $= \frac{\text{FP}}{\text{FP}+\text{TN}}$ drive ROC curves.
  - **F1:** Harmonic mean of precision and recall; always guard against zero denominators.

### Step 2: Tiny-Data Hand Calculation
`y_true = [1, 1, 0, 0]`, `y_pred = [1, 0, 0, 1]`:
- $\text{TP} = 1,\ \text{FN} = 1,\ \text{TN} = 1,\ \text{FP} = 1$.
- $\text{Accuracy} = \frac{2}{4} = 0.50$, $\text{Error Rate} = 0.50$.
- $\text{Precision} = \frac{1}{2} = 0.50$, $\text{Recall} = \frac{1}{2} = 0.50$, $\text{F1} = \frac{2(0.5)(0.5)}{1.0} = 0.50$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def classification_metrics(y_true, y_pred, n_classes=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max()) + 1)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)

    total = cm.sum()
    acc = np.trace(cm) / total if total > 0 else 0.0
    error_rate = 1.0 - acc

    per_class = {}
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[c] = {
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": float(precision), "recall": float(recall),
            "specificity": float(specificity), "fpr": float(fpr), "f1": float(f1),
        }

    return {"confusion_matrix": cm, "accuracy": float(acc), "error_rate": float(error_rate), "per_class": per_class}
```

#### Plain Java
```java
import java.util.Map;

public final class ClassificationMetrics {
    public static int[][] confusionMatrix(int[] yTrue, int[] yPred, int numClasses) {
        int[][] cm = new int[numClasses][numClasses];
        for (int i = 0; i < yTrue.length; i++) cm[yTrue[i]][yPred[i]]++;
        return cm;
    }

    public static Map<String, Double> classMetrics(int[][] cm, int c) {
        int k = cm.length;
        int total = 0, tp = cm[c][c], fp = 0, fn = 0;
        for (int r = 0; r < k; r++) {
            for (int col = 0; col < k; col++) total += cm[r][col];
            if (r != c) fp += cm[r][c];
        }
        for (int col = 0; col < k; col++) if (col != c) fn += cm[c][col];
        int tn = total - tp - fp - fn;

        double precision = (tp + fp) > 0 ? (double) tp / (tp + fp) : 0.0;
        double recall = (tp + fn) > 0 ? (double) tp / (tp + fn) : 0.0;
        double specificity = (tn + fp) > 0 ? (double) tn / (tn + fp) : 0.0;
        double fpr = (fp + tn) > 0 ? (double) fp / (fp + tn) : 0.0;
        double f1 = (precision + recall) > 0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
        return Map.of("precision", precision, "recall", recall, "specificity", specificity, "fpr", fpr, "f1", f1);
    }
}
```

### Step 4: Library (`sklearn`) & Plots
```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

y_true = [1, 1, 0, 0, 1, 0, 1, 0]
y_pred = [1, 0, 0, 1, 1, 0, 1, 0]
print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("Confusion Matrix")
plt.show()
```

---

## 3. ROC Curve & Trapezoidal AUC

### Step 1: Concept & Interview Points
- **What it measures:** Threshold-free ranking quality (probability a random positive scores higher than a random negative).
- **Tie handling:** Always group identical scores before stepping TP/FP so ordering artifacts do not distort the curve.
- **Imbalance caveat:** High ROC-AUC can still mask poor minority precision when negatives vastly outnumber positives—pair with PR-AUC.

### Step 2: Tiny-Data Hand Calculation
`y_true = [1, 0, 1, 0]`, `scores = [0.9, 0.7, 0.4, 0.2]`:
- Threshold sweep `(FPR, TPR)`: $(0, 0) \rightarrow (0, 0.5) \rightarrow (0.5, 0.5) \rightarrow (0.5, 1.0) \rightarrow (1.0, 1.0)$.
- Trapezoidal AUC: $0.5 \times 0.5 + 0.5 \times 1.0 = 0.75$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def roc_curve_and_auc(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    distinct_idx = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct_idx]
    fps = (1 + distinct_idx) - tps

    total_pos = tps[-1] if len(tps) else 0
    total_neg = fps[-1] if len(fps) else 0
    if total_pos == 0 or total_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.nan

    tpr = np.r_[0.0, tps / total_pos]
    fpr = np.r_[0.0, fps / total_neg]
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc
```

#### Plain Java
```java
import java.util.*;

public final class RocUtils {
    public record RocResult(double[] fpr, double[] tpr, double auc) {}

    public static RocResult rocCurveAndAuc(int[] yTrue, double[] scores) {
        int n = yTrue.length;
        Integer[] order = new Integer[n];
        int totalPos = 0, totalNeg = 0;
        for (int i = 0; i < n; i++) {
            order[i] = i;
            if (yTrue[i] == 1) totalPos++; else totalNeg++;
        }
        Arrays.sort(order, (a, b) -> Double.compare(scores[b], scores[a]));

        List<Double> fprList = new ArrayList<>();
        List<Double> tprList = new ArrayList<>();
        fprList.add(0.0);
        tprList.add(0.0);

        int tp = 0, fp = 0, i = 0;
        while (i < n) {
            double currentScore = scores[order[i]];
            while (i < n && Double.compare(scores[order[i]], currentScore) == 0) {
                if (yTrue[order[i]] == 1) tp++; else fp++;
                i++;
            }
            fprList.add(totalNeg > 0 ? (double) fp / totalNeg : 0.0);
            tprList.add(totalPos > 0 ? (double) tp / totalPos : 0.0);
        }

        double[] fpr = fprList.stream().mapToDouble(Double::doubleValue).toArray();
        double[] tpr = tprList.stream().mapToDouble(Double::doubleValue).toArray();
        double auc = 0.0;
        for (int j = 1; j < fpr.length; j++) {
            auc += 0.5 * (tpr[j] + tpr[j - 1]) * (fpr[j] - fpr[j - 1]);
        }
        return new RocResult(fpr, tpr, auc);
    }
}
```

### Step 4: Library (`sklearn`) & Plots
```python
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

y_true = [1, 0, 1, 0, 1, 0]
scores = [0.9, 0.7, 0.6, 0.4, 0.8, 0.2]
fpr, tpr, _ = roc_curve(y_true, scores)
auc = roc_auc_score(y_true, scores)

plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.show()
```

---

## 4. Regression Error Suite (MAE, MSE, RMSE)

### Step 1: Concept & Interview Points
- **MAE:** Linear penalty, robust to outliers, in target units.
- **MSE:** Quadratic penalty, heavily penalizes large errors, smooth gradient.
- **RMSE:** $\sqrt{\text{MSE}}$, brings MSE back to target units for interpretability.

### Step 2: Tiny-Data Hand Calculation
`y_true = [2, 4, 10]`, `y_pred = [2, 2, 4]` $\rightarrow$ residuals `[0, 2, 6]`:
- $\text{MAE} = \frac{0 + 2 + 6}{3} = 2.67$.
- $\text{MSE} = \frac{0 + 4 + 36}{3} = 13.33$.
- $\text{RMSE} = \sqrt{13.33} = 3.65$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def regression_errors(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    rmse = float(np.sqrt(mse))
    assert np.isclose(rmse**2, mse)
    return {"mae": mae, "mse": mse, "rmse": rmse}
```

#### Plain Java
```java
public final class RegressionErrorUtils {
    public record RegressionMetrics(double mae, double mse, double rmse) {}

    public static RegressionMetrics regressionErrors(double[] yTrue, double[] yPred) {
        double absSum = 0.0, sqSum = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double diff = yTrue[i] - yPred[i];
            absSum += Math.abs(diff);
            sqSum += diff * diff;
        }
        double mae = absSum / yTrue.length;
        double mse = sqSum / yTrue.length;
        return new RegressionMetrics(mae, mse, Math.sqrt(mse));
    }
}
```

### Step 4: Library (`sklearn`) & Plots
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

y_true = np.array([2.0, 4.0, 10.0])
y_pred = np.array([2.0, 2.0, 4.0])
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)

plt.bar(["MAE", "RMSE", "MSE"], [mae, rmse, mse])
plt.title("Regression Error Sensitivity to Outliers")
plt.show()
```

---

## 5. `exp1_case1` — 1D Bayes Classifier

### Step 1: Concept & Interview Points
- **Bayes decision rule:** For 0–1 loss, predict $\arg\max_i P(\omega_i \mid x)$.
- **Prior shift:** Increasing $P(\omega_1)$ shifts the decision boundary toward $\omega_2$, expanding the $\omega_1$ decision region.
- **Error probability:** $P(\text{Error} \mid x) = \min\{P(\omega_1 \mid x), P(\omega_2 \mid x)\}$.

### Step 2: Tiny-Data Hand Calculation
Given $p(x \mid \omega_1) = 0.08$, $p(x \mid \omega_2) = 0.02$:
- **Equal priors (0.5 / 0.5):** $P(\omega_1 \mid x) = \frac{0.04}{0.04 + 0.01} = 0.80 \rightarrow \omega_1$.
- **Skewed priors (0.1 / 0.9):** $P(\omega_1 \mid x) = \frac{0.008}{0.008 + 0.018} = 0.31 \rightarrow \omega_2$.

### Step 3: Code From Scratch

#### Python (NumPy / SciPy)
```python
import numpy as np
from scipy.stats import norm

np.random.seed(2026)
n_samples_per_class = 60
x1_pass = np.clip(np.random.normal(loc=35, scale=5, size=n_samples_per_class), 0, 50)
x1_fail = np.clip(np.random.normal(loc=20, scale=6, size=n_samples_per_class), 0, 50)

mu_pass, sigma_pass = np.mean(x1_pass), np.std(x1_pass, ddof=1)
mu_fail, sigma_fail = np.mean(x1_fail), np.std(x1_fail, ddof=1)
x_vals = np.linspace(0, 50, 500)
p_x_given_pass = norm.pdf(x_vals, loc=mu_pass, scale=sigma_pass)
p_x_given_fail = norm.pdf(x_vals, loc=mu_fail, scale=sigma_fail)

for prior_pass, prior_fail in [(0.5, 0.5), (0.3, 0.7), (0.7, 0.3)]:
    evidence = p_x_given_pass * prior_pass + p_x_given_fail * prior_fail
    post_pass = (p_x_given_pass * prior_pass) / evidence
    post_fail = (p_x_given_fail * prior_fail) / evidence
    boundary = x_vals[np.argmin(np.abs(post_pass - post_fail))]
    print(f"Priors=({prior_pass}, {prior_fail}) -> boundary ~ {boundary:.2f}")
```

#### Plain Java
```java
public final class Exp1Case1 {
    public static double normalPdf(double x, double mu, double sigma) {
        double z = (x - mu) / sigma;
        return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2.0 * Math.PI));
    }

    public static String predict(double x, double mu1, double s1, double p1, double mu2, double s2, double p2) {
        return normalPdf(x, mu1, s1) * p1 >= normalPdf(x, mu2, s2) * p2 ? "w1" : "w2";
    }
}
```

### Step 4: Library (`sklearn`) & Plots
```python
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB

X_1d = np.r_[x1_pass, x1_fail].reshape(-1, 1)
y_1d = np.array([1] * len(x1_pass) + [0] * len(x1_fail))
gnb = GaussianNB().fit(X_1d, y_1d)
probs = gnb.predict_proba(x_vals.reshape(-1, 1))[:, 1]

plt.plot(x_vals, probs, label="sklearn GaussianNB P(w1|x)")
plt.axhline(0.5, color="k", linestyle="--")
plt.xlabel("Internal Assessment Marks")
plt.ylabel("Posterior Probability")
plt.legend()
plt.show()
```

---

## 6. `exp1_case2` — 2D Two-Feature Bayes Classifier

### Step 1: Concept & Interview Points
- **Covariance geometry:** Diagonal covariances produce axis-aligned ellipses; non-zero off-diagonals tilt the ellipses according to feature correlation.
- **Two-class dichotomizer:** $g(x) = g_1(x) - g_2(x) = \ln \frac{p(x\mid\omega_1)}{p(x\mid\omega_2)} + \ln \frac{P(\omega_1)}{P(\omega_2)}$.
- **Numerical stability:** Always add small diagonal jitter ($\epsilon I$) before inverting or taking determinants of sample covariance matrices.

### Step 2: Tiny-Data Hand Calculation
For $x = [30, 80]$, $\mu_1 = [38, 85]$, $\mu_2 = [20, 55]$ with equal identity covariances:
- Squared distance to $\mu_1$: $(30-38)^2 + (80-85)^2 = 64 + 25 = 89$.
- Squared distance to $\mu_2$: $(30-20)^2 + (80-55)^2 = 100 + 625 = 725$.
- Since $89 < 725$ (with equal priors), predict **$\omega_1$**.

### Step 3: Code From Scratch

#### Python (NumPy / SciPy)
```python
import numpy as np
from scipy.stats import multivariate_normal

np.random.seed(2026)
n_per_class = 60
X_w1 = np.random.multivariate_normal([38.0, 85.0], [[25.0, 15.0], [15.0, 36.0]], n_per_class)
X_w2 = np.random.multivariate_normal([20.0, 55.0], [[36.0, -10.0], [-10.0, 49.0]], n_per_class)
for X in (X_w1, X_w2):
    X[:, 0] = np.clip(X[:, 0], 0.0, 50.0)
    X[:, 1] = np.clip(X[:, 1], 0.0, 100.0)

mu1_hat, cov1_hat = X_w1.mean(axis=0), np.cov(X_w1, rowvar=False)
mu2_hat, cov2_hat = X_w2.mean(axis=0), np.cov(X_w2, rowvar=False)

x1_grid, x2_grid = np.linspace(0.0, 50.0, 100), np.linspace(0.0, 100.0, 100)
GX1, GX2 = np.meshgrid(x1_grid, x2_grid)
grid_pts = np.dstack((GX1, GX2))

pdf_w1 = multivariate_normal(mu1_hat, cov1_hat).pdf(grid_pts)
pdf_w2 = multivariate_normal(mu2_hat, cov2_hat).pdf(grid_pts)
```

#### Plain Java (2D Gaussian Helper)
```java
public final class Exp1Case2 {
    public static double pdf2d(double[] x, double[] mu, double[][] cov) {
        double a = cov[0][0] + 1e-9, b = cov[0][1], c = cov[1][0], d = cov[1][1] + 1e-9;
        double det = a * d - b * c;
        double dx = x[0] - mu[0], dy = x[1] - mu[1];
        double quad = (d * dx * dx - (b + c) * dx * dy + a * dy * dy) / det;
        return Math.exp(-0.5 * quad) / (2.0 * Math.PI * Math.sqrt(det));
    }

    public static double[] posteriors(double[] x, double[] mu1, double[][] c1, double p1, double[] mu2, double[][] c2, double p2) {
        double u1 = pdf2d(x, mu1, c1) * p1;
        double u2 = pdf2d(x, mu2, c2) * p2;
        double ev = u1 + u2 + 1e-15;
        return new double[]{u1 / ev, u2 / ev};
    }
}
```

### Step 4: Library (`sklearn`) & Contour Plot
```python
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

X_2d = np.vstack([X_w1, X_w2])
y_2d = np.array([1] * len(X_w1) + [0] * len(X_w2))
qda = QuadraticDiscriminantAnalysis().fit(X_2d, y_2d)
Z = qda.predict_proba(np.c_[GX1.ravel(), GX2.ravel()])[:, 1].reshape(GX1.shape)

plt.contourf(GX1, GX2, Z, levels=20, alpha=0.6)
plt.contour(GX1, GX2, Z, levels=[0.5], colors="black")
plt.scatter(X_w1[:, 0], X_w1[:, 1], label="w1 (Pass)")
plt.scatter(X_w2[:, 0], X_w2[:, 1], label="w2 (Fail)")
plt.xlabel("Marks"); plt.ylabel("Attendance (%)"); plt.legend()
plt.title("QDA Decision Boundary")
plt.show()
```

---

## 7. `exp2` — Minimum Risk Bayesian Classifier

### Step 1: Concept & Interview Points
- **Conditional risk:** $R(\alpha_i \mid x) = \sum_j \lambda(\alpha_i \mid \omega_j) P(\omega_j \mid x)$.
- **Asymmetric costs:** When approving a high-risk customer costs $10\times$ more than rejecting a low-risk one, the boundary shifts sharply toward stricter approval (higher credit score, lower DTI).
- **Special case:** Under 0–1 loss ($\lambda_{ij} = 1 - \delta_{ij}$), minimum risk reduces exactly to MAP classification.

### Step 2: Tiny-Data Hand Calculation
Suppose $P(\omega_1 \mid x) = 0.85$, $P(\omega_2 \mid x) = 0.15$, and $L = \begin{bmatrix} 0 & 10 \\ 1 & 0 \end{bmatrix}$:
- $R(\text{Approve} \mid x) = 0(0.85) + 10(0.15) = 1.50$.
- $R(\text{Reject} \mid x) = 1(0.85) + 0(0.15) = 0.85$.
- Even though $\omega_1$ is far more likely, **Reject** wins because $0.85 < 1.50$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def compute_conditional_risks(p1_grid, p2_grid, prior1, prior2, L):
    evidence = p1_grid * prior1 + p2_grid * prior2 + 1e-15
    post1 = (p1_grid * prior1) / evidence
    post2 = (p2_grid * prior2) / evidence
    r_approve = L[0, 0] * post1 + L[0, 1] * post2
    r_reject = L[1, 0] * post1 + L[1, 1] * post2
    return post1, post2, r_approve, r_reject
```

#### Plain Java
```java
public final class Exp2MinRisk {
    public static double[] conditionalRisks(double[] posteriors, double[][] lossMatrix) {
        int actions = lossMatrix.length;
        double[] risks = new double[actions];
        for (int a = 0; a < actions; a++) {
            double r = 0.0;
            for (int j = 0; j < posteriors.length; j++) r += lossMatrix[a][j] * posteriors[j];
            risks[a] = r;
        }
        return risks;
    }

    public static String decideAction(double[] posteriors, double[][] lossMatrix) {
        double[] r = conditionalRisks(posteriors, lossMatrix);
        return r[0] < r[1] ? "Approve" : "Reject";
    }
}
```

### Step 4: Library (`sklearn` + `matplotlib`)
In production, pair calibrated posteriors from `QuadraticDiscriminantAnalysis` or `LogisticRegression` with the exact loss threshold $P(\omega_2 \mid x) < \frac{1}{1 + \lambda_{01}}$:
```python
# With L = [[0, 10], [1, 0]], approve only if P(w2|x) < 1/11 (~0.091)
threshold_approve = 1.0 / (1.0 + 10.0)
print(f"Approve only when P(High-Risk | x) < {threshold_approve:.3f}")
```

---

## 8. `exp3` — Bernoulli Naïve Bayes Classifier

### Step 1: Concept & Interview Points
- **Explicit absence:** Bernoulli NB models **both** $x_j = 1$ (present) and $x_j = 0$ (absent).
- **Laplace smoothing:** $\theta_{j \mid c} = \frac{\text{count}(x_j = 1, c) + \alpha}{N_c + 2\alpha}$ (note the $2\alpha$ denominator for binary outcomes).
- **Interview upgrade:** Always compute scores in **log-space** and normalize with log-sum-exp to prevent underflow for large vocabularies.

### Step 2: Tiny-Data Hand Calculation
Class `Spam` ($N_c = 2$ rows): `[[1, 0], [1, 1]]`, $\alpha = 1$:
- Feature 0 (`free`): $\theta_{0 \mid \text{Spam}} = \frac{2 + 1}{2 + 2} = 0.75$.
- Feature 1 (`offer`): $\theta_{1 \mid \text{Spam}} = \frac{1 + 1}{2 + 2} = 0.50$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def fit_bernoulli_nb(X, y, alpha=1.0):
    priors, theta = {}, {}
    n_total = len(y)
    for c in np.unique(y):
        X_c = X[y == c]
        priors[c] = len(X_c) / n_total
        theta[c] = (X_c.sum(axis=0) + alpha) / (len(X_c) + 2.0 * alpha)
    return priors, theta


def predict_bernoulli_nb_logspace(x_vec, priors, theta):
    x_vec = np.asarray(x_vec, dtype=float)
    log_scores = {}
    for c, prior in priors.items():
        p = np.clip(theta[c], 1e-12, 1.0 - 1e-12)
        log_scores[c] = np.log(prior) + np.sum(
            x_vec * np.log(p) + (1.0 - x_vec) * np.log(1.0 - p)
        )
    max_log = max(log_scores.values())
    exps = {c: np.exp(v - max_log) for c, v in log_scores.items()}
    total = sum(exps.values())
    posteriors = {c: float(v / total) for c, v in exps.items()}
    return max(posteriors, key=posteriors.get), posteriors
```

#### Plain Java (Log-Space)
```java
import java.util.*;

public final class BernoulliNB {
    public final Map<String, Double> priors = new LinkedHashMap<>();
    public final Map<String, double[]> theta = new LinkedHashMap<>();

    public void fit(double[][] X, String[] y, double alpha) {
        int d = X[0].length;
        Map<String, List<double[]>> groups = new LinkedHashMap<>();
        for (int i = 0; i < y.length; i++) groups.computeIfAbsent(y[i], _k -> new ArrayList<>()).add(X[i]);
        for (var e : groups.entrySet()) {
            List<double[]> rows = e.getValue();
            priors.put(e.getKey(), (double) rows.size() / y.length);
            double[] sums = new double[d];
            for (double[] r : rows) for (int j = 0; j < d; j++) if (r[j] > 0) sums[j] += 1.0;
            double[] probs = new double[d];
            for (int j = 0; j < d; j++) probs[j] = (sums[j] + alpha) / (rows.size() + 2.0 * alpha);
            theta.put(e.getKey(), probs);
        }
    }

    public Map<String, Double> predictProba(double[] x) {
        Map<String, Double> logScores = new LinkedHashMap<>();
        double maxLog = Double.NEGATIVE_INFINITY;
        for (String c : priors.keySet()) {
            double[] p = theta.get(c);
            double s = Math.log(priors.get(c));
            for (int j = 0; j < x.length; j++) {
                double pj = Math.min(Math.max(p[j], 1e-12), 1.0 - 1e-12);
                s += (x[j] > 0 ? 1.0 : 0.0) * Math.log(pj) + (x[j] > 0 ? 0.0 : 1.0) * Math.log(1.0 - pj);
            }
            logScores.put(c, s);
            if (s > maxLog) maxLog = s;
        }
        double sumExp = 0.0;
        Map<String, Double> post = new LinkedHashMap<>();
        for (var e : logScores.entrySet()) {
            double v = Math.exp(e.getValue() - maxLog);
            post.put(e.getKey(), v);
            sumExp += v;
        }
        post.replaceAll((_k, v) -> v / sumExp);
        return post;
    }
}
```

### Step 4: Library (`sklearn`) Verification
```python
from sklearn.naive_bayes import BernoulliNB

clf = BernoulliNB(alpha=1.0).fit(X_train_bin, y_train)
print("sklearn BernoulliNB proba:", clf.predict_proba([[1, 0, 1, 0]]))
```

---

## 9. `exp4` — Multinomial Naïve Bayes Classifier

### Step 1: Concept & Interview Points
- **Frequency counts:** Models how often each feature/token appears; uses Laplace smoothing denominator $\text{total actions in } c + \alpha V$.
- **Log-posterior scoring:** $\text{score}(c \mid x) = \ln P(c) + \sum_j x_j \ln P(j \mid c)$.
- **Strengths & limits:** Very fast $O(d)$ baseline in high dimensions; correlated features can double-count evidence and distort calibration.

### Step 2: Tiny-Data Hand Calculation
Class `Defender` ($V = 2$ features: `[Tackles, Shots]`), counts `[6, 2]` (total = 8), $\alpha = 1$:
- $P(\text{Tackles} \mid \text{Defender}) = \frac{6 + 1}{8 + 2} = 0.70$.
- $P(\text{Shots} \mid \text{Defender}) = \frac{2 + 1}{8 + 2} = 0.30$.

### Step 3: Code From Scratch

#### Python (NumPy)
```python
import numpy as np


def fit_multinomial_nb(X_tr, y_tr, alpha=1.0):
    priors, cond_probs = {}, {}
    V = X_tr.shape[1]
    n_total = len(y_tr)
    for c in np.unique(y_tr):
        X_c = X_tr[y_tr == c]
        priors[c] = len(X_c) / n_total
        counts = X_c.sum(axis=0)
        cond_probs[c] = (counts + alpha) / (counts.sum() + alpha * V)
    return priors, cond_probs


def predict_multinomial_nb(X_ev, priors, cond_probs):
    classes = list(priors.keys())
    preds = []
    for row in X_ev:
        scores = {c: np.log(priors[c]) + np.sum(row * np.log(cond_probs[c])) for c in classes}
        preds.append(max(scores, key=scores.get))
    return np.array(preds)
```

#### Plain Java
```java
import java.util.*;

public final class MultinomialNB {
    public final Map<String, Double> logPriors = new LinkedHashMap<>();
    public final Map<String, double[]> logCondProbs = new LinkedHashMap<>();

    public void fit(double[][] X, String[] y, double alpha) {
        int vSize = X[0].length;
        Map<String, List<double[]>> groups = new LinkedHashMap<>();
        for (int i = 0; i < y.length; i++) groups.computeIfAbsent(y[i], _k -> new ArrayList<>()).add(X[i]);
        for (var e : groups.entrySet()) {
            List<double[]> rows = e.getValue();
            logPriors.put(e.getKey(), Math.log((double) rows.size() / y.length));
            double[] sums = new double[vSize];
            double total = 0.0;
            for (double[] r : rows) {
                for (int j = 0; j < vSize; j++) { sums[j] += r[j]; total += r[j]; }
            }
            double[] lp = new double[vSize];
            double denom = total + alpha * vSize;
            for (int j = 0; j < vSize; j++) lp[j] = Math.log((sums[j] + alpha) / denom);
            logCondProbs.put(e.getKey(), lp);
        }
    }

    public String predict(double[] x) {
        String bestClass = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (String c : logPriors.keySet()) {
            double score = logPriors.get(c);
            double[] lp = logCondProbs.get(c);
            for (int j = 0; j < x.length; j++) score += x[j] * lp[j];
            if (score > bestScore) { bestScore = score; bestClass = c; }
        }
        return bestClass;
    }
}
```

### Step 4: Library (`sklearn`) & Confusion Matrix Plot
```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB

mnb = MultinomialNB(alpha=1.0).fit(X_train, y_train)
y_pred = mnb.predict(X_test)
print(classification_report(y_test, y_pred))

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("Multinomial NB Confusion Matrix")
plt.show()
```
