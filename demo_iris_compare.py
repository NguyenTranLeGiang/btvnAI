from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Tải dữ liệu và chia train/test (70/30)
iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 2. Chuẩn hóa đặc trưng (chỉ fit trên tập train)
sc = StandardScaler().fit(X_tr)
X_tr_sc = sc.transform(X_tr)
X_te_sc = sc.transform(X_te)

# 3. Huấn luyện mô hình k-NN (k=5) và MLP (2 lớp ẩn: 16, 8)
knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr_sc, y_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0).fit(X_tr_sc, y_tr)

# 4. Đánh giá trên tập kiểm tra
pred_knn = knn.predict(X_te_sc)
pred_mlp = mlp.predict(X_te_sc)

print("=== KẾT QUẢ TRÊN TẬP KIỂM TRA (TEST) ===")
print(f"k-NN (k=5) accuracy : {accuracy_score(y_te, pred_knn):.3f}")
print(f"MLP (16, 8) accuracy: {accuracy_score(y_te, pred_mlp):.3f}")

print("\nMa trận nhầm lẫn MLP:")
print(confusion_matrix(y_te, pred_mlp))
print("\nBáo cáo phân loại MLP:")
print(classification_report(y_te, pred_mlp, target_names=iris.target_names))

# 5. So sánh thêm bằng kiểm tra chéo 5 phần (5-fold CV)
print("=== KIỂM TRA CHÉO 5 PHẦN (5-FOLD CV) ===")
models = {
    "Cây quyết định": DecisionTreeClassifier(max_depth=3, random_state=0),
    "k-NN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
}
for name, m in models.items():
    scores = cross_val_score(m, sc.transform(X), y, cv=5)
    print(f"{name:15s}: {scores.mean():.3f} ± {scores.std():.3f}")
```[cite: 28, 62, 79, 81]

---

## 2. Hướng dẫn Push nội dung lên GitHub

*(Lưu ý: Mình không có quyền truy cập trực tiếp vào tài khoản GitHub hay máy tính của bạn, bạn hãy chạy các lệnh sau trong Terminal tại thư mục bài tập).*

1. **Cấu trúc thư mục nên có:**
   * `code/` (14 file `.py` từ gói `Code and Data week 7.zip` + file `demo_iris_compare.py` bạn vừa tạo)[cite: 86]
   * `data/` (`iris.csv`, `diem_thi.csv`, `khach_hang.csv`)[cite: 86]
   * `gen_data.py`[cite: 86]
   * `REPORT.md` (chứa phần báo cáo ở mục 3 bên dưới)

2. **Các lệnh Git:**
   ```bash
   git init
   git add .
   git commit -m "Hoan thanh bai tap Buoi 8 - AI hoat dong nhu the nao"
   git branch -M main
   git remote add origin https://github.com/<USERNAME>/<TEN_REPO>.git
   git push -u origin main